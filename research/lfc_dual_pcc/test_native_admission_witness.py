"""Offline, synthetic checksum fixtures for the deployed admission witness."""
import hashlib
import fcntl
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch
from uuid import UUID

if __package__:
    from . import isolated_native_worker as ops, native_admission_witness as witness
else:
    import isolated_native_worker as ops
    import native_admission_witness as witness

from research.lfc_dual_pcc import await_training as scientific


def file_with_digest(path, content):
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def make_training_fixtures(root):
    """Exercise real read_receipt with marked test bytes and zero simulated samples."""
    design = scientific.read_design()
    common = dict(source_git=ops.SOURCE, design_sha256=scientific.sha(scientific.DESIGN),
                  weights_sha256=design["joint_checkpoint_sha256"], reference_sha256=design["reference_sha256"],
                  ieee37_sha256="e" * 64)
    frozen = dict(battery="b" * 64, pv="a" * 64)
    for arm in design["learning_arms"]:
        for seed in design["seed_ids"]:
            run = root / "train" / arm / str(seed)
            run.mkdir(parents=True)
            initial = dict(**common, arm=arm, seed=seed)
            previous = common["weights_sha256"]
            for index in range(design["train_episodes"]):
                case = run / f"{index:04d}"
                case.mkdir()
                identity = dict(**initial, case=scientific.scenario(design, "train", index, seed),
                                parent_sha256=previous)
                raw = {name: file_with_digest(case / name, gzip.compress(f"checksum fixture only: {name}".encode(), mtime=0))
                       for name in ("branch-a.jsonl.gz", "branch-b.jsonl.gz")}
                update = file_with_digest(case / "update.json", b'{"fixture":true}')
                previous = file_with_digest(case / "policy.pt", f"checkpoint fixture {arm}/{seed}/{index}".encode())
                receipt = dict(identity=identity, raw_hashes=raw, checkpoint_sha256=previous, update_sha256=update,
                               frozen=frozen, metrics=[dict(constraint_coverage_complete=True, dispatch_verified=True)] * 2,
                               update=dict(optimizer_steps=4, slow_decisions=16, fast_samples=192,
                                           paired_credit_enabled=arm in ("full", "no_feedback"),
                                           pair=dict(realized_focus=None, focus_actions_differ=False)))
                (case / "receipt.json").write_text(json.dumps(receipt))
            (run / "complete.json").write_text(json.dumps(dict(**initial, split="train", episodes=128, frozen=frozen,
                                                                final_training_checkpoint=previous)))


def enter(root, panel="primary", arm="full", seed=17011, publish=ops.publish_exclusive):
    return witness.enter(root, panel, arm, seed, ops.SOURCE, publish)


def competing_entry(root, ready, release, results):
    ready.put(os.getpid())
    if not release.wait(25):
        raise TimeoutError("missing concurrent launch")
    path = enter(root)
    results.put((path.stat().st_ino, path.read_bytes()))


class AdmissionWitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.training.cleanup)
        cls.archive = Path(cls.training.name).resolve()
        make_training_fixtures(cls.archive)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "train").symlink_to(self.archive / "train", target_is_directory=True)
        self.state = self.root / ".native-workers" / "admission-witness"

    def test_real_uncached_1152_pairs_official_creation_and_read_only_reuse(self):
        observed = []
        original = scientific.admit
        def checked(path, design, revision):
            if path != self.root:
                self.assertEqual({p.name for p in path.iterdir()}, {"train"})
                self.assertTrue((path / "train").is_symlink())
                self.assertTrue((path / "train").samefile(self.archive / "train"))
                self.assertEqual(path.stat().st_dev, self.root.stat().st_dev)
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700)
            observed.append(path)
            return original(path, design, revision)
        with patch.object(scientific, "admit", checked):
            path = enter(self.root)
            global_path = self.state / "global.json"
            record = json.loads(global_path.read_bytes())
            first = json.loads(path.read_bytes())
            training = record["training"]
            self.assertEqual((training["training_pairs"], training["branches_per_pair"]), (1152, 2))
            self.assertEqual(training["admission"], json.loads((self.root / witness.ADMISSION).read_bytes()))
            self.assertEqual(training["uncached_sha256"], scientific.sha(self.root / witness.ADMISSION))
            self.assertEqual(training["official_sha256"], training["uncached_sha256"])
            expected_chain = hashlib.sha256()
            design = scientific.read_design()
            for arm in design["learning_arms"]:
                for seed in design["seed_ids"]:
                    for index in range(128):
                        rel = f"{arm}/{seed}/{index:04d}/receipt.json"
                        expected_chain.update((rel + " " + scientific.sha(self.root / "train" / rel) + "\n").encode())
            self.assertEqual(training["receipt_chain_sha256"], expected_chain.hexdigest())
            self.assertEqual(set(record["empty_panels"]), {"primary", "replication"})
            self.assertEqual(record["source_files"]["scientific"], witness.SCIENTIFIC_FILES)
            self.assertEqual(record["source_files"]["operations"]["native_admission_witness.py"],
                             scientific.sha(Path(witness.__file__)))
            self.assertEqual(len(training["training_ends"]), 9)
            for end in training["training_ends"]:
                run = self.root / "train" / end["arm"] / str(end["seed"])
                self.assertEqual(end["complete_sha256"], scientific.sha(run / "complete.json"))
                self.assertEqual(end["final_checkpoint_sha256"], scientific.sha(run / "0127" / "policy.pt"))
            self.assertEqual(first["entry"]["global_sha256"], scientific.sha(global_path))
            self.assertLessEqual(record["verified"]["unix_ns"], first["verified"]["unix_ns"])
            self.assertEqual(str(UUID(first["verified"]["boot_id"])), first["verified"]["boot_id"])
            self.assertTrue(all(stat.S_IMODE(p.stat().st_mode) == 0o444 for p in (global_path, path)))
            self.assertEqual(len(observed), 2)
            self.assertEqual(observed[-1], self.root)
            prior = [p.read_bytes() for p in (global_path, path)]
            case = self.root / "primary" / "full" / "17011" / ".0000-fixture"
            case.mkdir(parents=True)
            self.assertEqual(enter(self.root), path)
            self.assertEqual([p.read_bytes() for p in (global_path, path)], prior)
            self.assertEqual(len(observed), 3)
            self.assertEqual(len(set(observed)), 3)
            self.assertFalse(any(self.state.glob(".admit-*")))

    def test_changed_official_cache_is_rejected_and_unchanged_on_disk(self):
        self.assertTrue(scientific.admit(self.root, scientific.read_design(), ops.SOURCE))
        cache = self.root / witness.ADMISSION
        original = cache.read_bytes()
        changes = [(("frozen", "battery"), "9" * 64), (("histories", 3, "final_checkpoint_sha256"), "1" * 64),
                   (("identity", "source_git"), "f" * 40)]
        for keys, value in changes:
            with self.subTest(keys=keys):
                candidate = json.loads(original)
                part = candidate
                for key in keys[:-1]:
                    part = part[key]
                part[keys[-1]] = value
                corrupt = json.dumps(candidate).encode()
                cache.write_bytes(corrupt)
                with self.assertRaisesRegex(ValueError, "official admission differs"):
                    enter(self.root)
                self.assertEqual(cache.read_bytes(), corrupt)
                self.assertFalse(any(self.state.glob("*.json")))

    def test_relocated_originals_keep_their_witness_and_new_lanes_record_the_new_root(self):
        entry = enter(self.root)
        global_path = self.state / "global.json"
        old_global = global_path.read_bytes()
        old_entry = entry.read_bytes()
        with tempfile.TemporaryDirectory() as new_parent:
            moved = Path(new_parent).resolve() / "moved-native-study"
            self.root.rename(moved)
            self.assertEqual(enter(moved).read_bytes(), old_entry)
            new_entry = enter(moved, "replication")
            self.assertEqual((new_entry.parent / "global.json").read_bytes(), old_global)
            self.assertEqual(json.loads(old_global)["verified_root"], str(self.root))
            self.assertNotIn("root", json.loads(old_global)["training"])
            self.assertEqual(json.loads(new_entry.read_bytes())["verified_root"], str(moved))

    def test_disappearing_early_training_trace_cannot_hide_behind_either_cache(self):
        old = enter(self.root)
        global_bytes = (self.state / "global.json").read_bytes()
        raw = self.archive / "train" / "ppo" / "17011" / "0002" / "branch-a.jsonl.gz"
        hidden = raw.with_suffix(".test-away")
        raw.rename(hidden)
        try:
            for panel in ("primary", "replication"):
                with self.subTest(panel=panel), self.assertRaises(FileNotFoundError):
                    enter(self.root, panel)
        finally:
            hidden.rename(raw)
        self.assertTrue(old.is_file())
        self.assertFalse((self.state / "replication-full-17011.json").exists())
        self.assertEqual((self.state / "global.json").read_bytes(), global_bytes)
        self.assertTrue(enter(self.root, "replication").is_file())

    def test_consistent_replacement_of_raw_and_early_receipt_still_breaks_the_sealed_chain(self):
        issued = enter(self.root)
        official = (self.root / witness.ADMISSION).read_bytes()
        run = self.archive / "train" / "ppo" / "17011" / "0000"
        raw, receipt = run / "branch-b.jsonl.gz", run / "receipt.json"
        original_raw, original_receipt = raw.read_bytes(), receipt.read_bytes()
        revised = bytearray(original_raw)
        revised[4] ^= 1  # A different gzip timestamp, identical decompressed fixture.
        self.assertEqual(gzip.decompress(revised), gzip.decompress(original_raw))
        try:
            new_receipt = json.loads(original_receipt)
            new_receipt["raw_hashes"][raw.name] = file_with_digest(raw, revised)
            receipt.write_text(json.dumps(new_receipt))
            with self.assertRaisesRegex(ValueError, "differs from the retained global"):
                enter(self.root, "replication")
            self.assertEqual((self.root / witness.ADMISSION).read_bytes(), official)
            self.assertFalse((self.state / "replication-full-17011.json").exists())
        finally:
            raw.write_bytes(original_raw)
            receipt.write_bytes(original_receipt)
        self.assertEqual(enter(self.root), issued)

    def test_receipt_changed_during_the_uncached_scan_cannot_establish_the_first_witness(self):
        self.assertTrue(scientific.admit(self.root, scientific.read_design(), ops.SOURCE))
        path = self.archive / "train" / "ppo" / "17011" / "0000" / "receipt.json"
        before = path.read_bytes()
        original = scientific.admit
        def changed(*args):
            result = original(*args)
            path.write_bytes(before + b"\n")
            return result
        try:
            with patch.object(scientific, "admit", changed), self.assertRaisesRegex(ValueError, "during the uncached"):
                enter(self.root)
            self.assertFalse(any(self.state.glob("*.json")))
        finally:
            path.write_bytes(before)

    def test_global_empty_panels_and_later_only_own_unstarted_case_are_required(self):
        lane = self.root / "replication" / "ppo" / "28019"
        lane.mkdir(parents=True)
        (lane / "runner.lock").touch()
        waiting = lane / ".0000-started"
        waiting.mkdir()
        with self.assertRaisesRegex(ValueError, "precedes its witness"):
            enter(self.root)
        self.assertTrue(waiting.is_dir())
        self.assertFalse((self.state / "global.json").exists())
        waiting.rmdir()
        with (lane / "runner.lock").open("rb") as active:
            fcntl.flock(active, fcntl.LOCK_EX)
            with self.assertRaisesRegex(ValueError, "runner already active"):
                enter(self.root)
        full = enter(self.root)
        (self.root / "primary" / "full" / "17011" / "0000").mkdir(parents=True)
        evidence = lane / "native.jsonl.gz"
        evidence.write_bytes(b"test only; preserved")
        with self.assertRaisesRegex(ValueError, "precedes its witness"):
            enter(self.root, "replication", "ppo", 28019)
        self.assertEqual(evidence.read_bytes(), b"test only; preserved")
        self.assertFalse((self.state / "replication-ppo-28019.json").exists())
        self.assertTrue(enter(self.root, "primary", "rule", 39023).is_file())
        self.assertEqual(enter(self.root), full)

    def test_changed_source_or_prior_global_witness_blocks_the_next_entry(self):
        sha = scientific.sha
        def modified(path):
            return "0" * 64 if path.name == "await_training.py" else sha(path)
        with patch.object(scientific, "sha", modified), self.assertRaisesRegex(ValueError, "admission source differs"):
            enter(self.root)
        self.assertFalse(self.state.exists())
        issued = enter(self.root)
        original = issued.read_bytes()
        global_path = self.state / "global.json"
        prior = json.loads(global_path.read_bytes())
        prior["verified"]["unix_ns"] += 10
        global_path.chmod(0o600)
        global_path.write_text(json.dumps(prior))
        global_path.chmod(0o444)
        with self.assertRaisesRegex(ValueError, "different global admission"):
            enter(self.root, "replication")
        self.assertEqual(issued.read_bytes(), original)
        self.assertFalse((self.state / "replication-full-17011.json").exists())

    def test_interruption_between_global_and_entry_resumes_from_retained_evidence(self):
        def interrupted(path, body, writer, **opts):
            if path.name != "global.json":
                raise OSError("test power interruption before lane publication")
            return ops.publish_exclusive(path, body, writer, **opts)
        with self.assertRaisesRegex(OSError, "lane publication"):
            enter(self.root, publish=interrupted)
        global_path = self.state / "global.json"
        old = (global_path.read_bytes(), global_path.stat().st_ino)
        self.assertEqual(list(self.state.glob("*.json")), [global_path])
        saved = enter(self.root)
        self.assertEqual(old, (global_path.read_bytes(), global_path.stat().st_ino))
        self.assertTrue(saved.is_file())
        global_path.unlink()
        with self.assertRaisesRegex(ValueError, "without its global"):
            enter(self.root)
        self.assertTrue(saved.is_file())

    def test_two_real_launch_processes_share_one_persistent_entry(self):
        context = multiprocessing.get_context("spawn")
        ready, release, results = context.Queue(), context.Event(), context.Queue()
        contenders = [context.Process(target=competing_entry, args=(self.root, ready, release, results))
                      for _ in range(2)]
        try:
            for p in contenders:
                p.start()
            self.assertEqual(len({ready.get(timeout=30) for _ in contenders}), 2)
            release.set()
            self.assertEqual(results.get(timeout=45), results.get(timeout=45))
        finally:
            release.set()
            for p in contenders:
                if p.pid is not None:
                    p.join(15)
                    if p.is_alive():
                        p.kill()
                        p.join(5)
        self.assertEqual([p.exitcode for p in contenders], [0, 0])
        self.assertEqual({p.name for p in self.state.glob("*.json")}, {"global.json", "primary-full-17011.json"})


if __name__ == "__main__":
    unittest.main()
