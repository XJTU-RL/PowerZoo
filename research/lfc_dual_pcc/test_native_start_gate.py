"""Verify the optional native startup flock with real OS processes and the native gzip encoding."""
from contextlib import contextmanager
import fcntl
import gzip
import io
import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

if __package__:
    from .native_start_gate import install_start_gate
else:
    from native_start_gate import install_start_gate


def records(folder, pid):
    return [[json.loads(line) for line in p.read_text().splitlines()]
            for p in sorted(folder.glob(f"native-start-{pid}-*.jsonl"))]


def concurrent_worker(folder, name, flags):
    from research.lfc_dual_pcc import run_study
    entered, emitting, permit, tail = flags

    def native(model, cfg, method, event, reference, seed, greedy, emit):
        entered.set()
        emit(dict(phase="telemetry", slot=20))
        if emit(dict(phase="hold", slot=20, write_s=20., end_s=21.)) != "original return":
            raise AssertionError("original emitter return value changed")
        if name == "first" and not tail.wait(20):
            raise TimeoutError("late portion of first trajectory timed out")
        emit(dict(phase="hold", slot=21, write_s=21., end_s=22.))

    def emitter(row):
        if name == "first" and row["phase"] == "hold" and row["slot"] == 20:
            emitting.set()
            if not permit.wait(20):
                raise TimeoutError("first native write timed out")
        return "original return"

    with patch.object(run_study, "native_episode", native):
        install_start_gate(folder / "native.lock", folder)
        run_study.native_episode(None, {}, "test", {}, None, 17, False, emitter)


def abruptly_exiting_worker(folder):
    from research.lfc_dual_pcc import run_study
    with patch.object(run_study, "native_episode", lambda *args: os._exit(27)):
        install_start_gate(folder / "native.lock", folder)
        run_study.native_episode(None, {}, "test", {}, None, 17, False, print)


@contextmanager
def process(target, args, ctx):
    p = ctx.Process(target=target, args=args)
    p.start()
    try:
        yield p
    finally:
        if p.is_alive():
            p.terminate()
        p.join(15)
        p.close()


class NativeStartGateTests(unittest.TestCase):
    def test_second_process_waits_for_successful_first_hold_then_trajectories_overlap(self):
        ctx = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            one, two, emitting, permit, tail = [ctx.Event() for _ in range(5)]
            with process(concurrent_worker, (folder, "first", (one, emitting, permit, tail)), ctx) as first:
                self.assertTrue(emitting.wait(15))
                with process(concurrent_worker, (folder, "second", (two, emitting, permit, tail)), ctx) as second:
                    deadline = time.monotonic() + 15
                    while not any(records(folder, second.pid)) and time.monotonic() < deadline:
                        time.sleep(.02)
                    self.assertEqual([r["stage"] for r in records(folder, second.pid)[0]], ["waiting"])
                    self.assertFalse(two.is_set())
                    permit.set()
                    self.assertTrue(two.wait(15))
                    self.assertTrue(first.is_alive())
                    tail.set()
                    for p in (first, second):
                        p.join(15)
                        self.assertEqual(p.exitcode, 0)
                    a, b = records(folder, first.pid)[0], records(folder, second.pid)[0]
                    for trail in (a, b):
                        self.assertEqual([r["stage"] for r in trail], ["waiting", "acquired", "released"])
                        self.assertEqual((trail[-1]["cause"], trail[-1]["slot"]), ("first_hold", 20))
                    self.assertEqual(a[0]["lock_inode"], b[0]["lock_inode"])
                    self.assertLessEqual(b[0]["monotonic_ns"], a[-1]["before_unlock_ns"])
                    self.assertLessEqual(a[-1]["before_unlock_ns"], b[1]["monotonic_ns"])

    def test_native_arguments_return_and_archive_bytes_match_after_multiple_installations(self):
        from research.lfc_dual_pcc import run_study
        args = [object(), {"clock": {"first_hold_s": 20}}, "unified", {"kw": 32}, object(), 17, False]
        extras = dict(coordinator=object(), fleet=object())
        marker, result = object(), object()

        def native(model, cfg, method, event, reference, seed, greedy, emit, *, coordinator, fleet):
            for actual, expected in zip((model, cfg, method, event, reference, seed, greedy), args, strict=True):
                self.assertIs(actual, expected)
            self.assertIs(coordinator, extras["coordinator"])
            self.assertIs(fleet, extras["fleet"])
            for row in (dict(phase="graphs"), dict(phase="hold", slot=20, write_s=20., end_s=21.),
                        dict(phase="hold", slot=21, write_s=21., end_s=22.)):
                self.assertIs(emit(row), marker)
            return result

        def archive(fn, keyword):
            binary = io.BytesIO()
            with (gzip.GzipFile(filename="", fileobj=binary, mode="wb", compresslevel=2, mtime=0) as zipped,
                  io.TextIOWrapper(zipped, encoding="utf-8") as stream):
                def emit(row):
                    stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                    return marker
                got = fn(*args, emit=emit, **extras) if keyword else fn(*args, emit, **extras)
                self.assertIs(got, result)
            return binary.getvalue()

        with tempfile.TemporaryDirectory() as tmp, patch.object(run_study, "native_episode", native):
            root = Path(tmp)
            self.assertFalse(install_start_gate(None, root))
            self.assertIs(run_study.native_episode, native)
            with self.assertRaisesRegex(ValueError, "absolute"):
                install_start_gate("relative.lock", root)
            self.assertTrue(install_start_gate(root / "native.lock", root))
            first = run_study.native_episode
            self.assertTrue(install_start_gate(root / "native.lock", root / "next"))
            self.assertIs(first, run_study.native_episode)
            with self.assertRaisesRegex(ValueError, "different"):
                install_start_gate(root / "other.lock", root)
            for keyword in (False, True):
                self.assertEqual(archive(native, keyword), archive(first, keyword))
            self.assertEqual(len(records(root / "next", os.getpid())), 2)
            self.assertEqual(records(root, os.getpid()), [])

    def test_unwritten_hold_preserves_original_exception_and_releases_lock(self):
        from research.lfc_dual_pcc import run_study
        native_error = OSError("raw sink stopped")
        def bad_emit(row):
            raise native_error
        def native(*args):
            args[7](dict(phase="hold", slot=20))
        with tempfile.TemporaryDirectory() as tmp, patch.object(run_study, "native_episode", native):
            folder = Path(tmp)
            install_start_gate(folder / "native.lock", folder)
            with self.assertRaises(OSError) as ctx:
                run_study.native_episode(None, {}, "test", {}, None, 17, False, bad_emit)
            self.assertIs(ctx.exception, native_error)
            trail = records(folder, os.getpid())[0]
            self.assertEqual(trail[-1]["cause"], "exception_before_hold")
            self.assertNotIn("slot", trail[-1])
            with (folder / "native.lock").open("rb") as fp:
                fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_kernel_releases_flock_after_abrupt_process_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with process(abruptly_exiting_worker, (folder,), multiprocessing.get_context("spawn")) as p:
                p.join(15)
                self.assertEqual(p.exitcode, 27)
                self.assertEqual([r["stage"] for r in records(folder, p.pid)[0]], ["waiting", "acquired"])
                with (folder / "native.lock").open("rb") as fp:
                    fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)


if __name__ == "__main__":
    unittest.main()
