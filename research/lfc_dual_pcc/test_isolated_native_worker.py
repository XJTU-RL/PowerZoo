"""Crash attribution/worker isolation regression tests. No scientific simulation."""
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

if __package__:
    from . import isolated_native_worker as ops
else:
    import isolated_native_worker as ops


CODER = "builtins/codermapping_core/mwcodermapping_core_builtinimpl.so"
DIAGRAM = "builtins/shared_diagram_resolver/mwdiagram_resolver_builtinimpl.so"
SERVICES = "builtins/services/mwlibmwservices_builtinimpl.so"


def crash_text(engine, when, module=CODER):
    stamp = datetime.fromtimestamp(when, timezone.utc).strftime("%Y-%m-%d %H:%M:%S %z")
    return (f"MATLAB Log File: matlab_crash_dump.{engine['pid']}-1\n"
            f"Assertion detected at {stamp}\n  Process ID               : {engine['pid']}\n"
            f"{ops.ASSERTION}\nError finding IBuiltinModule service for "
            f"{Path(engine['executable']).parent / module}\n")


def marker(attempt, module=CODER):
    evidence = "assertion-77-1234-999.json"
    dump_sha = "3" * 64
    ops.write_record(attempt / evidence, dict(engine=dict(pid=1234, worker_pid=77, start_ticks=999, executable="/x/MATLAB"),
                                              dump=dict(sha256=dump_sha, assertion=ops.ASSERTION, path="/test/matlab_crash_dump.1234-1",
                                                        missing_module="Error finding IBuiltinModule service for /x/" + module, module=module)))
    hang = "hang-77-1234-999.json"
    waiter = dict(tid=1235, start_ticks=1000, state="S", wchan="do_wait", utime_ticks=1, stime_ticks=2,
                  children=[1240])
    reporter = dict(pid=1240, owner_tid=1235, owner_start_ticks=1000, dump_argv1="/test/matlab_crash_dump.1234-1")
    ops.write_record(attempt / hang, dict(reporter=reporter, native_pulse=dict(pos=123),
                                          confirmation="reporter-owner-do_wait", reporter_wait_before=waiter,
                                          reporter_wait_after=waiter))
    name = "retry-77-1234.json"
    ops.write_record(attempt / name, dict(evidence=evidence, hang=hang, worker_pid=77, engine_pid=1234, dump_sha256=dump_sha, module=module,
                                          action="sent SIGKILL to verified crashed engine"))
    return name


def racing_writer(destination, name, ready, release, results):
    def write(staged, body):
        with staged.open("x") as stream:
            stream.write(body[:1])
            stream.flush()
            ready.put(name)
            if not release.wait(15):
                raise TimeoutError("test release was not observed")
            stream.write(body[1:])
    try:
        ops.publish_exclusive(destination, name, write)
        results.put((name, "published"))
    except FileExistsError:
        results.put((name, "exists"))


class CompletionTests(unittest.TestCase):
    def test_byte_exact_complete_and_passthrough_for_other_dumps(self):
        from research.lfc_dual_pcc.driver import dump
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            body = dict(text="调频", nested=[None, True, -0.0, 1e-9])
            dump(root / "reference", body)
            calls = []
            token = object()
            def original(path, actual):
                calls.append(path)
                self.assertIs(actual, body)
                dump(path, actual)
                return token
            study = SimpleNamespace(dump=original)
            ops.install_completion_publisher(study)
            wrapper = study.dump
            ops.install_completion_publisher(study)
            self.assertIs(study.dump, wrapper)
            for name in ("complete.json", "receipt.json", "incomplete.json", "complete.jsonl"):
                path = root / name
                self.assertIs(study.dump(path, body), token)
                self.assertEqual(path.read_bytes(), (root / "reference").read_bytes())
                if name == "complete.json":
                    self.assertEqual(calls[-1].name, name)
                    self.assertNotEqual(calls[-1].parent, root)
                    self.assertFalse(calls[-1].parent.exists())
                else:
                    self.assertIs(calls[-1], path)

    def test_failed_write_or_file_sync_leaves_no_marker_and_preserves_existing_names(self):
        from research.lfc_dual_pcc.driver import dump
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            final = root / "complete.json"
            def broken(staged, data):
                self.assertEqual(staged.parent.stat().st_mode & 0o777, 0o700)
                self.assertEqual(staged.parent.stat().st_dev, root.stat().st_dev)
                staged.write_bytes(b'{"partial":')
                self.assertFalse(final.exists())
                raise IOError("writer interrupted")
            with self.assertRaisesRegex(IOError, "writer interrupted"):
                ops.publish_exclusive(final, {}, broken)
            with patch.object(ops.os, "fsync", side_effect=IOError("file sync failed")):
                with self.assertRaisesRegex(IOError, "file sync failed"):
                    ops.publish_exclusive(final, {}, dump)
            self.assertEqual(list(root.iterdir()), [])
            final.write_bytes(b"published")
            inode = final.stat().st_ino
            with self.assertRaises(FileExistsError):
                ops.publish_exclusive(final, object(), broken)
            self.assertEqual((final.read_bytes(), final.stat().st_ino), (b"published", inode))
            final.unlink()
            final.symlink_to(root / "missing")
            with self.assertRaises(FileExistsError):
                ops.publish_exclusive(final, {}, dump)
            self.assertTrue(final.is_symlink())
            self.assertFalse((root / "missing").exists())

    def test_two_processes_cannot_observe_or_replace_a_partial_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            final = Path(tmp) / "complete.json"
            context = multiprocessing.get_context("spawn")
            ready, release, results = context.Queue(), context.Event(), context.Queue()
            names = ["writer one", "writer two"]
            processes = [context.Process(target=racing_writer, args=(final, n, ready, release, results))
                         for n in names]
            try:
                for p in processes:
                    p.start()
                self.assertEqual({ready.get(timeout=15) for _ in processes}, set(names))
                self.assertFalse(final.exists())
                release.set()
                outcome = [results.get(timeout=15) for _ in processes]
                self.assertEqual(sorted(value for _, value in outcome), ["exists", "published"])
                self.assertEqual(final.read_text(), next(name for name, value in outcome if value == "published"))
            finally:
                release.set()
                for p in processes:
                    if p.pid is not None:
                        p.join(15)
                        if p.is_alive():
                            p.kill()
                            p.join(5)
            self.assertEqual([p.exitcode for p in processes], [0, 0])
            self.assertEqual(list(final.parent.iterdir()), [final])

    def test_normal_entry_binds_the_pinned_dump_and_witness_before_only_heldout_science(self):
        from research.lfc_dual_pcc import run_study
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sibling = ops._deployed_module("native_admission_witness")
            self.assertEqual(Path(sibling.__file__).parent, Path(ops.__file__).resolve().parent)
            for split in ("train", "primary", "replication"):
                calls = []
                def original(path, data):
                    calls.append(("dump", path))
                    ops.write_record(path, data)
                def check(*args):
                    calls.append(("witness", args))
                def study():
                    self.assertEqual(len(calls), int(split != "train"))
                    run_study.dump(root / split / "complete.json", {"split": split})
                    return split
                (root / split).mkdir()
                args = ["isolated_native_worker.py", "--out", str(root), split, "full", "17011"]
                with (patch.object(sys, "argv", args), patch.object(run_study, "dump", original),
                      patch.object(run_study, "main", study),
                      patch.object(run_study, "__file__", str(Path.cwd() / "research/lfc_dual_pcc/run_study.py")),
                      patch.object(ops.subprocess, "check_output", return_value=ops.SOURCE),
                      patch.object(ops, "_deployed_module", return_value=SimpleNamespace(enter=check)) as deployed,
                      patch.object(ops, "run_attempts", side_effect=lambda go, session, training: go())):
                    self.assertEqual(ops.main(), split)
                self.assertEqual(deployed.call_count, int(split != "train"))
                if split != "train":
                    self.assertEqual(calls[0], ("witness", (root, split, "full", 17011, ops.SOURCE,
                                                           ops.publish_exclusive)))
                self.assertNotEqual(calls[-1][1].parent, root / split)
                self.assertEqual(json.loads((root / split / "complete.json").read_bytes()), {"split": split})


class WorkerTests(unittest.TestCase):
    def test_real_spawn_workers_set_distinct_tempdir_and_parent_keeps_cwd(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            launcher = folder / "driver.py"
            launcher.write_text("""
import multiprocessing as mp, os, runpy, tempfile
from pathlib import Path

def read(output):
    output.put((os.getpid(), os.getcwd(), tempfile.gettempdir(), os.environ['TMPDIR']))

if __name__ == '__mp_main__':
    runpy.run_path(os.environ['WRAPPER_TEST_FILE'], run_name='__mp_main__')
elif __name__ == '__main__':
    context = mp.get_context('spawn')
    output = context.Queue()
    children = [context.Process(target=read, args=(output,)) for _ in range(2)]
    for child in children: child.start()
    rows = [output.get(timeout=15) for child in children]
    for child in children:
        child.join(15)
        assert child.exitcode == 0
    assert len({row[0] for row in rows}) == len({row[2] for row in rows}) == 2
    for pid, cwd, tmp, env in rows:
        assert Path(cwd).resolve() == Path(tmp).resolve() == Path(env).resolve()
        assert len(tmp) < 32 and Path(tmp).parent == Path('/tmp')
    assert os.getcwd() == os.environ['WRAPPER_TEST_PARENT_CWD']
""")
            env = dict(os.environ, WRAPPER_TEST_FILE=str(Path(ops.__file__).resolve()),
                       WRAPPER_TEST_PARENT_CWD=str(folder.resolve()), PYTHONDONTWRITEBYTECODE="1")
            env[ops.ATTEMPT_ENV] = str(folder)
            env.pop("LFC_NATIVE_START_LOCK", None)
            result = subprocess.run([sys.executable, str(launcher)], env=env, cwd=folder, capture_output=True,
                                    text=True, timeout=25)
            self.assertEqual(result.returncode, 0, result.stderr)
            records = [json.loads(p.read_bytes()) for p in folder.glob("worker-*.json")]
            self.assertEqual(len(records), 2)
            self.assertEqual({r["role"] for r in records}, {"spawn-worker"})
            self.assertEqual(len({r["tmpdir"] for r in records}), 2)

    def test_opt_in_loads_deployed_sibling_after_driver_and_spawn_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            deployed = root / "operations"
            deployed.mkdir()
            adapter = deployed / "isolated_native_worker.py"
            shutil.copy2(ops.__file__, adapter)
            launcher = root / "driver.py"
            launcher.write_text("""
import importlib.util, multiprocessing, os, runpy
from pathlib import Path

def finished():
    return

if __name__ == "__mp_main__":
    runpy.run_path(os.environ["TEST_DEPLOYED_ADAPTER"], run_name="__mp_main__")
elif __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("standalone_ops", os.environ["TEST_DEPLOYED_ADAPTER"])
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.isolate(Path(os.environ[worker.ATTEMPT_ENV]), child=False)
    child = multiprocessing.get_context("spawn").Process(target=finished)
    child.start()
    child.join(20)
    assert child.exitcode == 0
""")
            lock = root / "shared.start.lock"
            for enabled in (False, True):
                attempt = root / str(enabled)
                attempt.mkdir()
                env = dict(os.environ, TEST_DEPLOYED_ADAPTER=str(adapter), PYTHONDONTWRITEBYTECODE="1")
                env[ops.ATTEMPT_ENV] = str(attempt)
                env.pop("LFC_NATIVE_START_LOCK", None)
                if enabled:
                    env["LFC_NATIVE_START_LOCK"] = str(lock)
                    (deployed / "native_start_gate.py").write_text("""
import json, os, tempfile
from pathlib import Path

def install_start_gate(lock, attempt):
    assert isinstance(lock, Path) and isinstance(attempt, Path)
    (attempt / f"gate-{os.getpid()}.json").write_text(json.dumps(
        dict(lock=str(lock), tmpdir=tempfile.gettempdir(), cwd=os.getcwd(), source=__file__)))
""")
                done = subprocess.run([sys.executable, str(launcher)], cwd=root, env=env, capture_output=True,
                                      text=True, timeout=30)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertEqual(len(list(attempt.glob("worker-*.json"))), 2)
                gates = [json.loads(path.read_bytes()) for path in attempt.glob("gate-*.json")]
                self.assertEqual(len(gates), 2 if enabled else 0)
                if enabled:
                    self.assertEqual({entry["lock"] for entry in gates}, {str(lock)})
                    self.assertEqual({Path(entry["source"]) for entry in gates}, {deployed / "native_start_gate.py"})
                    self.assertEqual(len({entry["tmpdir"] for entry in gates}), 2)
                    self.assertEqual(sum(Path(e["cwd"]).resolve() == Path(e["tmpdir"]).resolve() for e in gates), 1)
                    self.assertIn(str(root), {entry["cwd"] for entry in gates})

    def test_exact_signature_and_pid_dump_time_and_nofollow(self):
        now = time.time()
        started = int((now - 5) * 10**9)
        engine = dict(pid=123, executable="/x/matlab_2025b/bin/glnxa64/MATLAB", proc_start_ns=started)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "matlab_crash_dump.123-1"
            valid = crash_text(engine, now)
            p.write_text(valid)
            self.assertEqual(ops.verified_dump(p, engine, started)["sha256"], hashlib.sha256(p.read_bytes()).hexdigest())
            for text in (valid.replace("Process ID               : 123", "Process ID               : 124"),
                         valid.replace("line 191:", "line 190:"), valid.replace("codermapping_core/", "other/"),
                         valid.replace("Assertion detected", "Warning detected"), crash_text(engine, now - 90),
                         crash_text(engine, now + 90)):
                p.write_text(text)
                self.assertIsNone(ops.verified_dump(p, engine, started))
            p.write_text(valid)
            os.utime(p, ns=(started - 100, started - 100))
            self.assertIsNone(ops.verified_dump(p, engine, started))
            original = p.with_name("unrelated")
            p.rename(original)
            p.symlink_to(original)
            self.assertIsNone(ops.verified_dump(p, engine, started))

    def test_observed_modules_require_their_exact_install_path_and_diagnostic(self):
        now = time.time()
        started = int((now - 10) * 10**9)
        directory = Path("/opt/R2025b/bin/glnxa64")
        with tempfile.TemporaryDirectory() as tmp:
            for pid, module in ((1685116, CODER), (1905718, DIAGRAM), (2219496, SERVICES)):
                engine = dict(pid=pid, executable=str(directory / "MATLAB"), proc_start_ns=started)
                p = Path(tmp) / f"matlab_crash_dump.{pid}-1"
                valid = crash_text(engine, now, module)
                p.write_text(valid)
                dump = ops.verified_dump(p, engine, started)
                self.assertEqual(dump["module"], module)
                message = f"Error finding IBuiltinModule service for {directory / module}"
                self.assertEqual(dump["missing_module"], message)
                messages = (message.replace("R2025b", "R2024b"),
                            message.replace(Path(module).name, Path(DIAGRAM if module == CODER else CODER).name),
                            message + ".old", message.replace("IBuiltinModule", "IOtherModule"))
                if module == SERVICES:
                    messages += (message.replace("mwlibmwservices_", "mwlibmwservice_"),
                                 message.replace("/services/", "/service/"))
                for other in messages:
                    with self.subTest(pid=pid, other=other):
                        # An allowed path elsewhere in the text is not the assertion's diagnostic.
                        p.write_text(valid.replace(message, other) + "frame listing:\n" + message + "\n")
                        self.assertIsNone(ops.verified_dump(p, engine, started))

    def test_restart_marker_preserves_the_reported_module(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, module in (("first", CODER), ("second", DIAGRAM), ("third", SERVICES)):
                attempt = root / name
                attempt.mkdir()
                path = attempt / marker(attempt, module)
                failure = RuntimeError(f"{ops.FATAL_MESSAGE} marker={path.name}")
                self.assertTrue(ops._known_failure(failure, attempt))
                data = json.loads(path.read_bytes())
                data["module"] = DIAGRAM if module == CODER else CODER
                path.write_text(json.dumps(data))
                self.assertFalse(ops._known_failure(failure, attempt))

    def test_proc_requires_live_matlab_pid_and_current_worker_ancestry(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            (proc / "stat").write_text("btime 100000\n")
            for pid, ppid in ((44, 33), (33, 22), (22, 1)):
                d = proc / str(pid)
                d.mkdir()
                fields = ["S", str(ppid)] + ["0"] * 17 + ["700"]
                (d / "stat").write_text(f"{pid} (name ) with spaces) " + " ".join(fields))
                (d / "exe").symlink_to("/x/bin/glnxa64/MATLAB" if pid == 44 else "/bin/python")
            self.assertEqual(ops.owned_engine(22, 44, proc)["lineage"], [44, 33, 22])
            self.assertIsNone(ops.owned_engine(98, 44, proc))
            self.assertIsNone(ops.owned_engine(22, 33, proc))
            self.assertIsNone(ops.owned_engine(22, 99, proc))

    def test_reporter_wait_belongs_to_the_thread_that_created_the_matching_reporter(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            pid, tid, reporter_pid = 1905718, 1907884, 1938461
            engine = dict(pid=pid, executable="/fixture/bin/glnxa64/MATLAB")
            dump = proc / f"matlab_crash_dump.{pid}-1"
            tasks = proc / str(pid) / "task"
            actual, other = tasks / str(tid), tasks / str(pid)
            for task in (actual, other):
                task.mkdir(parents=True)
            node = proc / str(reporter_pid)
            node.mkdir()
            (node / "exe").symlink_to("/fixture/bin/glnxa64/CrashReporter")
            (node / "cmdline").write_bytes(b"CrashReporter\0" + os.fsencode(dump) + b"\0-segvURL\0")

            def put(task, ppid, ticks, wchan, cpu):
                fields = ["S", str(ppid)] + ["0"] * 18
                fields[11:13] = map(str, cpu)
                fields[19] = str(ticks)
                (task / "stat").write_text(f"{task.name} (fixture task) " + " ".join(fields))
                (task / "wchan").write_text(wchan)

            put(node, pid, 377, "do_poll", (1, 0))
            put(actual, 77, 355, "futex_wait_queue", (11535, 225))
            put(other, 77, 300, "do_wait", (10, 7))
            (actual / "children").write_text(f"1934636 1935958 1935996 {reporter_pid}")
            (other / "children").write_text("1999000")
            reporter = ops.matching_reporter(engine, dump, proc)
            self.assertEqual((reporter["owner_tid"], reporter["owner_start_ticks"]), (tid, 355))
            self.assertIsNone(ops.reporter_wait(engine, reporter, proc))
            put(actual, 77, 355, "do_wait", (11535, 225))
            sample = ops.reporter_wait(engine, reporter, proc)
            self.assertEqual((sample["utime_ticks"], sample["stime_ticks"]), (11535, 225))
            put(actual, 77, 355, "do_wait", (11536, 225))
            self.assertNotEqual(ops.reporter_wait(engine, reporter, proc), sample)
            put(actual, 77, 401, "do_wait", (11535, 225))
            self.assertIsNone(ops.reporter_wait(engine, reporter, proc))
            put(actual, 77, 355, "do_wait", (11535, 225))
            (actual / "children").write_text("1934636 1935958 1935996")
            self.assertIsNone(ops.reporter_wait(engine, reporter, proc))
            self.assertIsNone(ops.matching_reporter(engine, dump, proc))

    def test_verified_dump_persisted_before_kernel_signal_and_pid_change_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            info = dict(pid=1234, worker_pid=77, start_ticks=999, proc_start_ns=time.time_ns() - 3 * 10**9,
                        lineage=[1234, 77], executable="/test/bin/glnxa64/MATLAB")
            p = d / "matlab_crash_dump.1234-1"
            p.write_text(crash_text(info, time.time()))
            reporter = dict(pid=1240, start_ticks=1002, owner_tid=1235, owner_start_ticks=1000, dump_argv1=str(p))
            waiter = dict(tid=1235, start_ticks=1000, state="S", wchan="do_wait", utime_ticks=2, stime_ticks=1,
                          children=[1240])
            pulse = dict(pos=123, mtime_ns=info["proc_start_ns"])
            def confirm():
                return ops.confirm_crash(p, d, 77, info["proc_start_ns"], backend="native")
            def signaled(fd, sig):
                saved = json.loads(next(d.glob("assertion-*.json")).read_bytes())
                witness = json.loads(next(d.glob("hang-*.json")).read_bytes())
                self.assertEqual(saved["dump"]["sha256"], hashlib.sha256(p.read_bytes()).hexdigest())
                self.assertEqual(saved["engine"], info)
                self.assertEqual(saved["dump"]["module"], CODER)
                self.assertEqual(witness["reporter"], reporter)
                self.assertEqual(sig, signal.SIGKILL)
            with (patch.object(ops.os, "pidfd_open", create=True, side_effect=lambda pid: os.dup(0)),
                  patch.object(ops.signal, "pidfd_send_signal", create=True, side_effect=signaled) as signal_fd,
                  patch.object(ops.time, "sleep"), patch.object(ops, "native_pulse", return_value=pulse),
                  patch.object(ops, "reporter_wait", return_value=waiter),
                  patch.object(ops, "_engine_activity", return_value=dict(cpu_ticks=24, state="S"))):
                with patch.object(ops, "owned_engine", side_effect=[info, dict(info, start_ticks=1001)]):
                    self.assertIsNone(confirm())
                with patch.object(ops, "owned_engine", side_effect=[info, info, None]):
                    self.assertIsNone(confirm())
                with patch.object(ops, "owned_engine", return_value=info):
                    with patch.object(ops, "matching_reporter", return_value=None):
                        self.assertIsNone(confirm())
                        self.assertTrue(list(d.glob("observed-*.json")))
                    with patch.object(ops, "matching_reporter", side_effect=[reporter, dict(reporter, start_ticks=1003)]):
                        self.assertIsNone(confirm())
                    with (patch.object(ops, "matching_reporter", return_value=reporter),
                          patch.object(ops, "reporter_wait", return_value=None)):
                        self.assertIsNone(confirm())
                    with (patch.object(ops, "matching_reporter", return_value=reporter),
                          patch.object(ops, "reporter_wait", side_effect=[waiter, dict(waiter, utime_ticks=3)])):
                        self.assertIsNone(confirm())
                    signal_fd.assert_not_called()
                    with patch.object(ops, "matching_reporter", return_value=reporter):
                        result = confirm()
                    self.assertTrue(ops._known_failure(RuntimeError(f"{ops.FATAL_MESSAGE} marker={result.name}"), d))
                    self.assertEqual(json.loads(result.read_bytes())["module"], CODER)
                    signal_fd.assert_called_once()

    def test_background_cpu_requires_stable_reporter_owner_wait_before_signaling(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            before = time.time_ns() - 3 * 10**9
            engine = dict(pid=445, worker_pid=33, start_ticks=22, proc_start_ns=before,
                          lineage=[445, 33], executable="/x/bin/glnxa64/MATLAB")
            p = d / "matlab_crash_dump.445-1"
            p.write_text(crash_text(engine, time.time(), DIAGRAM))
            reporter = dict(pid=447, owner_tid=446, owner_start_ticks=23, start_ticks=24, dump_argv1=str(p))
            waiter = dict(tid=446, start_ticks=23, state="S", wchan="do_wait", utime_ticks=11535, stime_ticks=225,
                          children=[447, 448])
            active = [dict(cpu_ticks=i, state="S") for i in (1000, 1015)]
            pulse = dict(pos=0, mtime_ns=before)
            with (patch.object(ops, "owned_engine", return_value=engine), patch.object(ops.time, "sleep"),
                  patch.object(ops.os, "pidfd_open", create=True, side_effect=lambda pid: os.dup(0)),
                  patch.object(ops.signal, "pidfd_send_signal", create=True) as send,
                  patch.object(ops, "matching_reporter", return_value=reporter),
                  patch.object(ops, "native_pulse", return_value=pulse)):
                for samples in ([None, None], [waiter, None], [waiter, dict(waiter, utime_ticks=11536)],
                                [waiter, dict(waiter, stime_ticks=226)], [waiter, dict(waiter, children=[447])],
                                [waiter, waiter, None]):
                    with (patch.object(ops, "_engine_activity", side_effect=active),
                          patch.object(ops, "reporter_wait", side_effect=samples)):
                        self.assertIsNone(ops.confirm_crash(p, d, 33, before, backend="native"))
                send.assert_not_called()
                with (patch.object(ops, "_engine_activity", side_effect=active),
                      patch.object(ops, "reporter_wait", return_value=waiter)):
                    ack = ops.confirm_crash(p, d, 33, before, backend="native")
                send.assert_called_once()
                hang_path = next(d.glob("hang-*.json"))
                hang = json.loads(hang_path.read_bytes())
                self.assertEqual(hang["confirmation"], "reporter-owner-do_wait")
                self.assertEqual(hang["reporter_wait_before"], hang["reporter_wait_after"])
                exc = RuntimeError(f"{ops.FATAL_MESSAGE} marker={ack.name}")
                self.assertTrue(ops._known_failure(exc, d))
                hang["reporter_wait_after"]["start_ticks"] += 1
                hang_path.write_text(json.dumps(hang))
                self.assertFalse(ops._known_failure(exc, d))

    def test_resumed_trace_suppresses_this_dump_even_if_reporter_remains(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            before = time.time_ns()-3*10**9
            e = dict(pid=543, worker_pid=72, start_ticks=888, proc_start_ns=before,
                     lineage=[543,72], executable="/x/bin/glnxa64/MATLAB")
            p = d/"matlab_crash_dump.543-1"
            p.write_text(crash_text(e,time.time()))
            one = dict(pos=10,mtime_ns=before)
            more = dict(pos=20,mtime_ns=before+10)
            with (patch.object(ops,"owned_engine",return_value=e), patch.object(ops.time,"sleep"),
                  patch.object(ops.os,"pidfd_open",create=True,side_effect=lambda pid:os.dup(0)),
                  patch.object(ops.signal,"pidfd_send_signal",create=True) as send,
                  patch.object(ops,"matching_reporter",return_value=dict(pid=549, dump_argv1=str(p))),
                  patch.object(ops, "reporter_wait", return_value=dict(tid=546, children=[549])),
                  patch.object(ops,"_engine_activity",return_value=dict(cpu_ticks=2,state="S"))):
                with patch.object(ops,"native_pulse",side_effect=[one,more]):
                    self.assertIsNone(ops.confirm_crash(p,d,72,before,backend="native"))
                self.assertTrue(list(d.glob("resumed-*.json")))
                with patch.object(ops,"native_pulse",return_value=more):
                    self.assertIsNone(ops.confirm_crash(p,d,72,before,backend="native"))
                send.assert_not_called()
                self.assertFalse(list(d.glob("retry-*.json")))

    def test_retry_honors_current_evidence_and_flows_through_pinned_entrypoint(self):
        cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ), patch.object(tempfile, "tempdir", None):
            root = Path(tmp)
            session = root / "success"
            session.mkdir()
            tries = []
            def known_then_success():
                current = Path(os.environ[ops.ATTEMPT_ENV])
                tries.append(current.name)
                self.assertEqual(Path.cwd(), cwd)
                if len(tries) == 1:
                    name = marker(current)
                    raise RuntimeError(f"{ops.FATAL_MESSAGE} marker={name}")
                return "receipt-readback"
            self.assertEqual(ops.run_attempts(known_then_success, session, training=True), "receipt-readback")
            self.assertEqual(tries, ["attempt-0", "attempt-1"])
            previous = session / "attempt-0"
            exc = RuntimeError(f"{ops.FATAL_MESSAGE} marker=retry-77-1234.json")
            self.assertFalse(ops._known_failure(exc, session / "attempt-1"))
            self.assertFalse(ops._known_failure(ValueError("native voltage contract failed"), previous))
            (previous / "assertion-77-1234-999.json").unlink()
            self.assertFalse(ops._known_failure(exc, previous))
            bad_session = root / "bad"
            bad_session.mkdir()
            def unrelated():
                raise RuntimeError("solver deadline")
            with self.assertRaisesRegex(RuntimeError, "solver deadline"):
                ops.run_attempts(unrelated, bad_session, training=True)
            self.assertFalse((bad_session / "attempt-1").exists())
            limited = root / "bounded"
            limited.mkdir()
            def always():
                name = marker(Path(os.environ[ops.ATTEMPT_ENV]))
                raise RuntimeError(f"{ops.FATAL_MESSAGE} marker={name}")
            with self.assertRaisesRegex(RuntimeError, ops.FATAL_MESSAGE):
                ops.run_attempts(always, limited, training=True)
            self.assertEqual(len(list(limited.glob("attempt-*"))), 3)

    @unittest.skipUnless(sys.platform == "linux", "real Linux /proc and pidfds required")
    def test_linux_pidfd_targets_only_a_private_synthetic_engine_with_the_matching_dump(self):
        # An isolated Python engine has a nonmain reporter-owning thread and
        # a separate CPU-active connector. Another thread waits on a different child.
        backend = ops.pidfd_backend()
        self.assertIn(backend, ("native", "system-python"))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ):
            d = Path(tmp).resolve()
            os.environ[ops.ATTEMPT_ENV] = str(d)
            exe = d / "bin/glnxa64/MATLAB"
            reporter = exe.with_name("CrashReporter")
            exe.parent.mkdir(parents=True)
            shutil.copy2(ops.SYSTEM_PYTHON if Path(ops.SYSTEM_PYTHON).is_file() else sys.executable, exe)
            shutil.copy2(shutil.which("tail"), reporter)
            started = time.time_ns()
            cmd = """
import os, pathlib, subprocess, sys, threading, time
root, reporter = pathlib.Path(sys.argv[1]), sys.argv[2]
dump = root / f"matlab_crash_dump.{os.getpid()}-1"
dump.touch()
def connector():
    while True:
        until = time.monotonic() + .008
        while time.monotonic() < until:
            pass
        time.sleep(.05)
def other_wait():
    subprocess.Popen([reporter, "/dev/null", "-f", f"--pid={os.getpid()}"]).wait()
def crash_report():
    child = subprocess.Popen([reporter, str(dump), "-f", f"--pid={os.getpid()}"])
    while not (root / "permit-child-wait").exists():
        time.sleep(.02)
    child.wait()
threading.Thread(target=connector, daemon=True).start()
threading.Thread(target=other_wait, daemon=True).start()
owner = threading.Thread(target=crash_report)
owner.start()
owner.join()
"""
            with ((d / "branch-a.jsonl.gz").open("wb") as pulse,
                  subprocess.Popen([str(exe), "-I", "-S", "-c", cmd, str(d), str(reporter)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as child):
                try:
                    engine = ops.owned_engine(os.getpid(), child.pid)
                    self.assertIsNotNone(engine)
                    dump = d / f"matlab_crash_dump.{child.pid}-1"
                    deadline = time.monotonic() + 3.
                    while not ops.matching_reporter(engine, dump) and time.monotonic() < deadline:
                        time.sleep(.02)
                    self.assertIsNotNone(ops.matching_reporter(engine, dump))
                    self.assertEqual(ops.native_pulse(os.getpid())["path"], str(d / "branch-a.jsonl.gz"))
                    sample = crash_text(engine, time.time(), DIAGRAM)
                    for unrelated in (sample.replace("line 191:", "line 192:"),
                                      sample.replace("shared_diagram_resolver/", "codermapping_core/")):
                        dump.write_text(unrelated)
                        ns = time.time_ns()
                        os.utime(dump, ns=(ns, ns))
                        self.assertIsNone(ops.confirm_crash(dump, d, os.getpid(), started))
                        self.assertIsNone(child.poll())
                    dump.write_text(crash_text(engine, time.time(), DIAGRAM))
                    ns = time.time_ns()
                    os.utime(dump, ns=(ns, ns))
                    self.assertIsNone(ops.confirm_crash(dump, d, 999999999, started))
                    self.assertIsNone(child.poll())
                    actual_reporter = ops.matching_reporter(engine, dump)
                    self.assertNotEqual(actual_reporter["owner_tid"], child.pid)
                    other_reporter = ops.matching_reporter(engine, Path("/dev/null"))
                    deadline = time.monotonic() + 3.
                    while ((not other_reporter or not ops.reporter_wait(engine, other_reporter))
                           and time.monotonic() < deadline):
                        time.sleep(.02)
                        other_reporter = ops.matching_reporter(engine, Path("/dev/null"))
                    self.assertIsNotNone(other_reporter)
                    self.assertIsNotNone(ops.reporter_wait(engine, other_reporter))
                    self.assertNotEqual(actual_reporter["owner_tid"], other_reporter["owner_tid"])
                    self.assertIsNone(ops.reporter_wait(engine, actual_reporter))
                    self.assertIsNone(ops.confirm_crash(dump, d, os.getpid(), started))
                    self.assertIsNone(child.poll())
                    self.assertFalse(list(d.glob("retry-*.json")))
                    (d / "permit-child-wait").touch()
                    deadline = time.monotonic() + 3.
                    while not ops.reporter_wait(engine, actual_reporter) and time.monotonic() < deadline:
                        time.sleep(.02)
                    self.assertIsNotNone(ops.reporter_wait(engine, actual_reporter))
                    ack = ops.confirm_crash(dump, d, os.getpid(), started)
                    self.assertIsNotNone(ack)
                    self.assertEqual(child.wait(timeout=3), -signal.SIGKILL)
                    self.assertEqual(json.loads(ack.read_bytes())["module"], DIAGRAM)
                    self.assertTrue(ops._known_failure(RuntimeError(f"{ops.FATAL_MESSAGE} marker={ack.name}"), d))
                    witness = json.loads(next(d.glob("hang-*.json")).read_bytes())
                    self.assertEqual(witness["confirmation"], "reporter-owner-do_wait")
                    self.assertEqual(witness["reporter_wait_before"], witness["reporter_wait_after"])
                    self.assertEqual(witness["reporter_wait_before"]["tid"], actual_reporter["owner_tid"])
                    self.assertGreater(witness["later_engine_activity"]["cpu_ticks"],
                                       witness["engine_activity"]["cpu_ticks"])
                    runtime = ops.SYSTEM_PYTHON if backend=="system-python" else sys.executable
                    self.assertTrue(os.path.samefile(witness["syscall_python"], runtime))
                    print(f"tested production pidfd backend={backend} caller={sys.executable} signaler={runtime}")
                finally:
                    if child.poll() is None:
                        child.terminate()
                        child.wait(timeout=3)


if __name__ == "__main__":
    unittest.main()
