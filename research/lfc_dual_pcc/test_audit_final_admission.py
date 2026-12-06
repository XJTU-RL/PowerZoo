"""Read-only terminal matching with temporary, explicitly synthetic checksum fixtures."""
from contextlib import contextmanager
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import audit_final_admission as final
from . import native_admission_witness as gate
from .heterogeneous_feeders import PINS37
from .isolated_native_worker import publish_exclusive
from .report_study import METRICS, PANELS, REFERENCES, decide_panel, digest_data, digest_file
from .study_design import read_design, scenario
from .study_policy import keyed_uniform
from .test_native_admission_witness import make_training_fixtures
from .test_report_study import example_pair, metrics


def save(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False))


def native_clock_fixture(root, entry, lane):
    p, arm, seed = lane
    a, b = entry["verification_started"], entry["verified"]
    folder = root / ".native-workers" / f"launch-fixture-{p}-{arm}-{seed}"
    attempt = folder / "attempt-0"
    attempt.mkdir(parents=True)
    pid = b["pid"]
    save(folder / "launch.json", dict(argv=[p, arm, str(seed), "--out", str(root)], driver_pid=pid,
                                     source=gate.SOURCE, wrapper_sha256=final.OPERATIONS["isolated_native_worker.py"]))
    save(attempt / f"worker-{pid}.json", dict(role="driver", worker_pid=pid, created_ns=a["unix_ns"] - 1))
    for i in range(18):
        base = dict(branch=0, worker_pid=pid, lock_path=str(root / "fixture.lock"))
        wall, mono = b["unix_ns"] + (i + 1) * 1000, b["monotonic_ns"] + (i + 1) * 1000
        stages = [dict(**base, stage="waiting", wall_ns=wall, monotonic_ns=mono, lock_inode=1, lock_device=1),
                  dict(**base, stage="acquired", wall_ns=wall + 1, monotonic_ns=mono + 1),
                  dict(**base, stage="released", cause="first_hold", slot=20, wall_ns=wall + 2, monotonic_ns=mono + 2)]
        log = attempt / f"native-start-{pid}-{i:032x}.jsonl"
        log.write_text("".join(json.dumps(v) + "\n" for v in stages))


def archive_fixture(root, output):
    d = read_design()
    make_training_fixtures(root)
    # Bind the receipt fixtures to the same registered circuit as the official reporter.
    for path in (root / "train").rglob("*.json"):
        if path.name in ("receipt.json", "complete.json"):
            doc = json.loads(path.read_bytes())
            doc.get("identity", doc)["ieee37_sha256"] = PINS37["ieee37.dss"]
            save(path, doc)
    lanes = [(p, a, s) for p in PANELS for a in d["evaluation_arms"] for s in d["seed_ids"]]
    for lane in lanes:
        path = gate.enter(root, *lane, gate.SOURCE, publish_exclusive)
        native_clock_fixture(root, json.loads(path.read_bytes()), lane)
    cert = json.loads((root / ".native-workers/admission-witness/global.json").read_bytes())["training"]
    admission, frozen = cert["admission"], cert["admission"]["frozen"]
    training = [dict(**x, updates=128, native_episodes=256, slow_decisions=2048, optimizer_steps=512)
                for x in admission["histories"]]
    heads = {(r["arm"], r["seed"]): r["final_checkpoint_sha256"] for r in training}
    observed = {}
    for p, arm, seed in lanes:
        folder = root / p / arm / str(seed)
        folder.mkdir(parents=True)
        common = dict(**admission["identity"], arm=arm, seed=seed, ieee37_sha256=PINS37["ieee37.dss"])
        head = heads.get((arm, seed))
        save(folder / "complete.json", dict(**common, split=p, episodes=18, frozen=frozen, final_training_checkpoint=head))
        for i in range(18):
            case = scenario(d, p, i, seed)
            unit = folder / f"{i:04d}"
            unit.mkdir()
            raw = unit / "native.jsonl.gz"
            m = metrics()
            m["per_feeder"] = {s: m["per_feeder"]["a"] for s in d["sites"]}
            m.update(constraint_coverage_complete=True, dispatch_verified=True,
                     event_write_s=case["event"]["start"] + .03, event_release_s=case["event"]["stop"] + .03)
            if arm == "full":
                m["unserved_wh"] -= .4
                m["net_droop_shortfall_wh"] -= .3
            identity = dict(**common, case=case, parent_sha256=head or d["joint_checkpoint_sha256"])
            model = digest_data(["test-only model", arm, seed])
            trace = [dict(phase="manifest", synthetic_fixture=True, identity=identity, branch=0, frozen=frozen, model_before=model),
                     dict(phase="complete", synthetic_fixture=True, metrics=m, model_after=model)]
            raw.write_bytes(gzip.compress("".join(json.dumps(v) + "\n" for v in trace).encode(), mtime=0))
            rec = dict(identity=identity, raw_hashes={raw.name: digest_file(raw)}, checkpoint_sha256=None,
                       frozen=frozen, metrics=m, model_before=model, model_after=model)
            observed[p, arm, seed, i] = rec
            save(unit / "receipt.json", rec)
    pairs = []
    template = example_pair()
    for p in PANELS:
        for seed in d["seed_ids"]:
            for i in range(18):
                case = scenario(d, p, i, seed)
                for ref in REFERENCES:
                    row = {k: v for k, v in template.items() if not k.startswith("a_")}
                    for s in d["sites"]:
                        row.update({s + k[1:]: v for k, v in template.items() if k.startswith("a_")})
                    draws = [[n, s, role, keyed_uniform(case["episode_seed"], n, s, role)]
                             for n in range(23, 39) for s in ("IEEE13", "IEEE34", "IEEE37") for role in ("battery", "pv")]
                    row.update(panel=p, reference_arm=ref, seed=seed, case_index=i, load_kw=case["event"]["kw"],
                               draw_digest=digest_data(draws))
                    row.update({k: case[k] for k in ("disturbance_site", "limited_site", "limit_start", "limit_stop")})
                    for side, arm in (("full", "full"), ("reference", ref)):
                        rec = observed[p, arm, seed, i]
                        row[side + "_raw_sha256"] = rec["raw_hashes"]["native.jsonl.gz"]
                        row.update({side + "_" + k: rec["metrics"][k] for k in METRICS})
                        row.update({k: rec["metrics"][k] for k in ("event_write_s", "event_release_s")})
                    row.update({"delta_" + k: row["full_" + k] - row["reference_" + k] for k in METRICS})
                    pairs.append(row)
    output.mkdir()
    with (output / "pairs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    index = hashlib.sha256()
    for seed in d["seed_ids"]:
        for arm in d["evaluation_arms"]:
            for p in (("train", *PANELS) if arm != "rule" else PANELS):
                for path in sorted((root / p / arm / str(seed)).glob("[0-9][0-9][0-9][0-9]/receipt.json")):
                    r = json.loads(path.read_bytes())
                    index.update(digest_data([r["identity"], r["raw_hashes"], r["checkpoint_sha256"]]).encode())
    panels = {p: decide_panel(pairs, d, p) for p in PANELS}
    passed = {ref: all(panels[p][ref]["passed"] for p in PANELS) for ref in REFERENCES}
    report = dict(schema=1, status="supported", execution_git=gate.SOURCE, design_sha256=gate.DESIGN_SHA256, issues=[],
                  inventory=dict(expected_units=1584, expected_native_trajectories=2736, present_file_sets=1584, gaps={}),
                  joint_checkpoint_sha256=d["joint_checkpoint_sha256"], frozen_heads=frozen, training=training,
                  audited_episode_index_sha256=index.hexdigest(), panels=panels, benchmark_passed=passed,
                  quiet_sha256=final.QUIET_SHA256, sensor_calibration=dict(sites=d["sites"], pulse_sha256=final.PULSE_SHA256,
                                                                          raw_pulse_sha256=final.PULSE_RAW_SHA256),
                  holdout_sensor_residuals={s: {} for s in d["sites"]},
                  ablations=dict(without_counterfactual=dict(data_arm="ppo", passed=passed["ppo"]),
                                 without_delivery_feedback=dict(data_arm="no_feedback", passed=passed["no_feedback"])))
    save(output / "report.json", report)


@contextmanager
def replace_bytes(path, data):
    original, mode = path.read_bytes(), path.stat().st_mode & 0o777
    path.chmod(0o600)
    path.write_bytes(data)
    path.chmod(mode)
    try:
        yield
    finally:
        path.chmod(0o600)
        path.write_bytes(original)
        path.chmod(mode)


class FinalAdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name).resolve() / "study"
        cls.out = cls.root.parent / "terminal-report"
        archive_fixture(cls.root, cls.out)

    def check_gap(self, pattern):
        result = final.audit(self.root, self.out)
        self.assertEqual(set(result), {"status", "issues"})
        self.assertEqual(result["status"], "incomplete")
        self.assertRegex(result["issues"][0], pattern)

    def test_bound_full_terminal_and_distinct_energy_names(self):
        result = final.audit(self.root, self.out)
        self.assertEqual(result["status"], "supported", result)
        self.assertEqual((len(result["training_ends"]), len(result["admission_entries"]), result["heldout_trajectories"],
                          result["paired_rows"]), (9, 24, 432, 324))
        self.assertEqual(result["report_sha256"], digest_file(self.out / "report.json"))
        self.assertEqual(len(result["first_native_start_clocks"]), 24)
        self.assertTrue(all(c["native_recorded_boot_id"] is None for c in result["first_native_start_clocks"]))
        self.assertTrue(all(c["clock_basis"] == "matching_driver_attempt_no_native_boot_id" for c in result["first_native_start_clocks"]))
        self.assertIn("已分配", result["metric_labels"]["net_unserved_wh"])
        self.assertIn("下垂", result["metric_labels"]["net_droop_shortfall_wh"])
        scope = result["paired_column_verification"]
        self.assertIn("delta_net_droop_shortfall_wh", scope["checked_against_design_receipts_or_native_final_frame"])
        self.assertIn("IEEE34_peak_delivery_difference_kw", scope["checked_against_published_aggregates_only"])
        for key in ("IEEE34_peak_sensor_difference_kw", "earliest_possible_grid_effect_s"):
            self.assertIn(key, scope["original_scientific_audit_only"])
        self.assertEqual(result["native_clock_warnings"]["matching_driver_attempt_no_native_boot_id"], 24)

    def test_incomplete_or_absent_audit_short_circuits_before_native_access(self):
        with replace_bytes(self.out / "report.json", b'{"status":"incomplete","issues":[]}'):
            with patch.object(final, "verify_witnesses", side_effect=AssertionError("unexpected native access")):
                self.check_gap("尚未")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(final.audit(self.root, Path(tmp))["status"], "incomplete")
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_complete_negative_result_remains_a_scientific_non_support(self):
        design = read_design()
        report = json.loads((self.out / "report.json").read_bytes())
        cert, _, _ = final.verify_witnesses(self.root, design, report)
        episodes = final.verify_units(self.root, design, report, cert)
        for (p, arm, _, _), r in episodes.items():
            if (p, arm) == ("primary", "full"):
                r["metrics"]["nadir_hz"] -= .001
        with (self.out / "pairs.csv").open(newline="") as stream:
            rows = [{k: final.csv_value(k, v) for k, v in item.items()} for item in csv.DictReader(stream)]
        for row in rows:
            if row["panel"] == "primary":
                row["full_nadir_hz"] -= .001
                row["delta_nadir_hz"] = row["full_nadir_hz"] - row["reference_nadir_hz"]
        report["panels"] = {p: decide_panel(rows, design, p) for p in PANELS}
        self.assertTrue(all(not report["panels"]["primary"][r]["passed"] for r in REFERENCES))
        report["benchmark_passed"] = dict.fromkeys(REFERENCES, False)
        report["status"] = "not_supported"
        for ablation in report["ablations"].values():
            ablation["passed"] = False
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        self.assertEqual(final.verify_pairs(output.getvalue().encode(), design, report, episodes)[0], 324)

    def test_missing_entry_wrong_final_head_or_bad_global_fingerprint_only_report_incomplete(self):
        entry = self.root / ".native-workers/admission-witness/replication-ppo-28019.json"
        missing = entry.with_suffix(".removed")
        entry.rename(missing)
        try:
            self.check_gap("replication-ppo-28019")
        finally:
            missing.rename(entry)
        data = json.loads(entry.read_bytes())
        data["entry"]["global_sha256"] = "c" * 64
        with replace_bytes(entry, json.dumps(data).encode()):
            self.check_gap("全局指纹")
        ckpt = self.root / "train/ppo/17011/0127/policy.pt"
        with replace_bytes(ckpt, b"changed checkpoint bytes"):
            self.check_gap("checkpoint")

    def test_report_pair_table_and_raw_must_still_belong_to_one_collection(self):
        report = self.out / "report.json"
        data = json.loads(report.read_bytes())
        data["audited_episode_index_sha256"] = "f" * 64
        with replace_bytes(report, json.dumps(data).encode()):
            self.check_gap("回合索引")
        raw = self.root / "primary/full/17011/0000/native.jsonl.gz"
        with replace_bytes(raw, raw.read_bytes() + b"fixture change"):
            self.check_gap("trace checksum")
        receipt = raw.with_name("receipt.json")
        doc = json.loads(receipt.read_bytes())
        doc["metrics"]["net_droop_shortfall_wh"] += .1
        with replace_bytes(receipt, json.dumps(doc).encode()):
            self.check_gap("原生末帧计分")
        pairs = self.out / "pairs.csv"
        lines = pairs.read_text().splitlines()
        with replace_bytes(pairs, ("\n".join([*lines[:-1], lines[-2]]) + "\n").encode()):
            self.check_gap("324行")
        sample_digest = next(csv.DictReader(lines))["draw_digest"].encode()
        with replace_bytes(pairs, pairs.read_bytes().replace(sample_digest, b"0" * 64)):
            self.check_gap("配对快层抽样索引")
        data = json.loads(report.read_bytes())
        data["status"] = "not_supported"
        with replace_bytes(report, json.dumps(data).encode()):
            self.check_gap("两个面板")

    def test_first_waiting_before_entry_rejected_and_restart_never_invents_a_boot_id(self):
        lane = ("primary", "full", 17011)
        state = self.root / ".native-workers"
        entry, _ = gate.read_witness(state / "admission-witness/primary-full-17011.json")
        log = sorted((state / "launch-fixture-primary-full-17011/attempt-0").glob("native-start-*.jsonl"))[0]
        records = [json.loads(line) for line in log.read_text().splitlines()]
        records[0]["wall_ns"] = entry["verified"]["unix_ns"] - 1
        with replace_bytes(log, "".join(json.dumps(r) + "\n" for r in records).encode()):
            self.check_gap("早于该组准入")
        records = [json.loads(line) for line in log.read_text().splitlines()]
        records[0]["monotonic_ns"] = entry["verified"]["monotonic_ns"] - 1
        with replace_bytes(log, "".join(json.dumps(r) + "\n" for r in records).encode()):
            self.check_gap("单调时钟早于准入")
        cert, _, entries = final.verify_witnesses(self.root, read_design(), json.loads((self.out / "report.json").read_bytes()))
        self.assertEqual(cert["training_pairs"], 1152)
        entries[lane]["verified"]["pid"] += 1
        checks = final.verify_start_clocks(self.root, entries)
        row = next(c for c in checks if (c["panel"], c["arm"], c["seed"]) == lane)
        self.assertIsNone(row["native_recorded_boot_id"])
        self.assertEqual(row["clock_basis"], "unverified_boot_after_restart_wall_clock_only")


if __name__ == "__main__":
    unittest.main()
