"""Check the train-only adapter and exercise its system-pidfd fallback on a disposable private Linux process."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

if __package__:
    from . import stage_training_recovery as stage, isolated_native_worker as base, test_isolated_native_worker as original_tests
else:
    import stage_training_recovery as stage, isolated_native_worker as base, test_isolated_native_worker as original_tests


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        expected = stage.training_source(Path(base.__file__).read_bytes())
        deployed = os.environ.get("LFC_TEST_TRAINING_STAGE")
        if deployed:
            self.path = Path(deployed).resolve(strict=True) / "isolated_native_worker.py"
            self.assertEqual(self.path.read_bytes(), expected)
        else:
            self.path = self.root / "isolated_native_worker.py"
            self.path.write_bytes(expected)
        spec = importlib.util.spec_from_file_location("training_recovery_fixture", self.path)
        self.worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.worker)

    def test_default_unchanged_and_only_exact_diagnosis_is_new(self):
        w = self.worker
        self.assertEqual(tuple(w.MISSING_MODULES), (*base.MISSING_MODULES, stage.EXTRA_MODULE))
        engine = dict(pid=3370167, executable="/example/matlab_2025b/bin/glnxa64/MATLAB", proc_start_ns=time.time_ns()-10**10)
        dump = self.root / "matlab_crash_dump.3370167-1"
        text = original_tests.crash_text(engine, time.time(), stage.EXTRA_MODULE)
        dump.write_text(text)
        self.assertEqual(w.verified_dump(dump, engine, engine["proc_start_ns"])["module"], stage.EXTRA_MODULE)
        self.assertIsNone(base.verified_dump(dump, engine, engine["proc_start_ns"]))
        for wrong in (text.replace("builtins/slcg_mf/", "builtins/slcg/"),
                      text.replace("mwslcg_mf_builtinimpl.so", "mwslcg_mf2_builtinimpl.so"),
                      text.replace("line 191:", "line 190:"), text.replace("Process ID               : 3370167",
                                                                         "Process ID               : 3370176")):
            dump.write_text(wrong)
            self.assertIsNone(w.verified_dump(dump, engine, engine["proc_start_ns"]))
        with self.assertRaisesRegex(ValueError, "uncertified"):
            stage.training_source(Path(base.__file__).read_bytes() + b"\n")

    def test_direct_entry_rejects_every_other_stage_before_any_scientific_import(self):
        for arg in (["primary", "full", "28019"], ["replication", "full", "28019"], ["train", "ppo", "28019"],
                    ["train", "full", "17011"], ["--help"]):
            with patch.object(sys, "argv", [str(self.path), *arg]):
                with self.assertRaisesRegex(SystemExit, "only train/full/28019"):
                    self.worker.main()

    def test_shell_routes_training_await_and_both_panels(self):
        current = self.root / "recovery"
        qualified = self.root / stage.BASE_STAGE
        current.mkdir()
        qualified.mkdir()
        shell = current / stage.ENTRY
        shell.write_text(stage.SHELL)
        shell.chmod(0o755)
        previous = qualified / "nanyang_deferred_stage.sh"
        previous.write_text('#!/bin/sh\nprintf "%s\\n" qualified "$@"\n')
        previous.chmod(0o755)
        recorder = self.root / "recorder"
        recorder.write_text('#!/bin/sh\nprintf "%s\\n" "${LFC_NATIVE_START_LOCK:-}" "$@"\n')
        recorder.chmod(0o755)
        subprocess.run(["git", "init", "-q", str(self.root)], check=True)
        env = dict(os.environ, STUDY_REAL_PYTHON=str(recorder))
        def call(args):
            return subprocess.run([str(shell), *args], cwd=self.root, env=env, capture_output=True, text=True)
        head = ["-u", "-m", "research.lfc_dual_pcc.run_study"]
        args = ["train", "full", "28019", "--help"]
        self.assertEqual(call(head + args).stdout.splitlines(),
                         [str(self.root / "results/delivery-study/pair-units/native-initialization.lock"),
                          "-u", str(current / "isolated_native_worker.py"), *args])
        self.assertEqual(call(head + ["train", "full", "17011"]).returncode, 64)
        for args in (head+["primary", "full", "28019"], head+["replication", "full", "28019"],
                     ["-m", "research.lfc_dual_pcc.await_training", "archive"]):
            self.assertEqual(call(args).stdout.splitlines(), ["qualified", *args])

    @unittest.skipUnless(sys.platform == "linux", "real owned Linux subprocess and pidfd helper required")
    def test_private_linux_pidfd_confirmation_for_slcg(self):
        # Reuse the original real-/proc fixture with the new exact module. Its wrong-owner, resumed-writer,
        # active-connector and confirmed-reporter checks exercise the actual helper selected by this interpreter.
        with patch.object(original_tests, "ops", self.worker), patch.object(original_tests, "DIAGRAM", stage.EXTRA_MODULE):
            check = original_tests.WorkerTests("test_linux_pidfd_targets_only_a_private_synthetic_engine_with_the_matching_dump")
            check.test_linux_pidfd_targets_only_a_private_synthetic_engine_with_the_matching_dump()


if __name__ == "__main__":
    unittest.main()
