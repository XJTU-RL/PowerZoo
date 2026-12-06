"""Regression checks for paired accounting, physical timing and incomplete evidence."""
from copy import deepcopy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .report_study import (Episode, EvidenceError, METRICS, REFERENCES, compare_sensors, confirm_checkpoint,
                           decide_panel, digest_file, inventory, pair_result, replay_fast_decision, sensor_means,
                           study_report, write_report)
from .study_design import read_design


def metrics():
    values = {k: 0.0 for k in METRICS}
    values.update(unserved_wh=4.0, net_droop_shortfall_wh=3.0, net_unserved_wh=2.9,
                  nadir_hz=59.9677, restricted_recovery_s=6.0, iae_hz_s=0.002,
                  recovery_status="recovered", recovery_s=6.0, under_delivery_observed=True,
                  event_write_s=22.03, event_release_s=32.03, horizon_s=44., nadir_time_s=23.6,
                  per_feeder={"a": dict(requested_wh=5., delivered_wh=4., unserved_wh=1., peak_shortfall_kw=.1,
                                        voltage_min_pu=.96, voltage_max_pu=1.03, voltage_violation_s=0.,
                                        peak_loading_pu=.75, thermal_violation_s=0.)})
    return values


def episode(changed=False):
    frames = []
    for slot in range(20, 44):
        request = 5. if changed and slot == 25 else 4.
        delivered = 1.1 if changed and slot == 25 else 1.
        frames.append(dict(slot=slot, used_slot=slot - 2 if slot >= 22 else None,
                           write_s=slot + .03, end_s=slot + 1.03,
                           request={"a": request}, delivered={"a": delivered}))
    hz = [[i / 5, 60. + (1e-5 if changed and i / 5 > 27.03 else 0.)] for i in range(221)]
    means = {"a": [[v["delivered"]["a"], 0.] for v in frames]}
    residuals = {"a": dict(onset_measured_kw=22.9, onset_command_kw=23., onset_measured_kvar=.05, onset_command_kvar=0.,
                           max_p_error_kw=.3, max_q_error_kvar=.2, p_above_commission_tolerance=0, q_above_commission_tolerance=0)}
    return Episode(metrics(), frames, hz, means, "draws", "initial", residuals, "raw", "policy", "policy")


def example_pair():
    return pair_result(episode(True), episode(), "primary", 17011, 1, "rule",
                       dict(event={"kw": 23.}, disturbance_site="a", limited_site="a", limit_start=24, limit_stop=30))


def rows_for_panel(design):
    result = []
    row = example_pair()
    for ref in REFERENCES:
        for seed in design["seed_ids"]:
            for i in range(18):
                r = dict(row, reference_arm=ref, seed=seed, case_index=i)
                for k, gain in (("unserved_wh", .4), ("net_droop_shortfall_wh", .3)):
                    r["full_" + k] = r["reference_" + k] - gain
                    r["delta_" + k] = -gain
                result.append(r)
    return result


class ReportStudyTests(unittest.TestCase):
    def test_missing_native_pair_never_produces_an_effect_table(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root / "train" / "ppo" / "17011" / "0000"
            d.mkdir(parents=True)
            for name in ("receipt.json", "policy.pt", "update.json", "native.jsonl.gz", "branch-a.jsonl.gz"):
                (d / name).touch()
            initial = inventory(root, read_design())
            self.assertEqual(initial["expected_native_trajectories"], 2736)
            self.assertEqual(initial["present_file_sets"], 0)
            (d / "branch-b.jsonl.gz").touch()
            report, pairs = study_report(root, root / "weights.pt", root / "quiet.json")
            self.assertEqual(report["status"], "incomplete")
            self.assertEqual(report["inventory"]["present_file_sets"], 1)
            self.assertEqual(pairs, [])
            out = root / "export"
            write_report(out, report, pairs)
            self.assertTrue((out / "report.md").exists())
            self.assertFalse((out / "pairs.csv").exists())

    def test_physical_clock_and_uniform_pairing(self):
        row = example_pair()
        self.assertEqual(row["first_changed_local_request_slot"], 25)
        self.assertAlmostEqual(row["earliest_possible_grid_effect_s"], 27.03)
        self.assertTrue(row["full_nadir_precedes_effect"])
        self.assertTrue(row["pcc_changed_above_0_005kw"])
        self.assertAlmostEqual(row["a_peak_delivery_difference_kw"], 0.1)
        self.assertAlmostEqual(row["frequency_max_abs_difference_hz"], 1e-5)
        changed, base = episode(True), episode()
        changed.draw_digest = "other"
        case = dict(event={"kw": 23.}, disturbance_site="a", limited_site="a", limit_start=24, limit_stop=30)
        with self.assertRaisesRegex(EvidenceError, "random stream"):
            pair_result(changed, base, "primary", 17011, 1, "rule", case)
        changed.draw_digest = "draws"
        changed.frequency[120][1] += 0.0001
        with self.assertRaisesRegex(EvidenceError, "precedes"):
            pair_result(changed, base, "primary", 17011, 1, "rule", case)

    def test_reallocation_with_unchanged_physical_response(self):
        full, base = episode(), episode()
        full.compact_holds[5]["request"]["a"] += 0.1
        case = dict(event={"kw": 23.}, disturbance_site="a", limited_site="a", limit_start=24, limit_stop=30)
        row = pair_result(full, base, "primary", 17011, 1, "rule", case)
        self.assertTrue(row["allocations_changed"])
        self.assertFalse(row["pcc_changed_above_0_005kw"])
        self.assertFalse(row["frequency_trace_changed"])

    def test_two_distinct_energy_endpoints_and_three_seed_directions(self):
        design = read_design()
        rows = rows_for_panel(design)
        results = decide_panel(rows, design, "primary")
        self.assertTrue(all(r["passed"] for r in results.values()))
        self.assertAlmostEqual(results["rule"]["overall"]["relative_gain"], .1)
        for r in rows:
            if r["reference_arm"] == "rule":
                # Same local contracted service gain, zero net improvement.
                r["full_net_droop_shortfall_wh"] = r["reference_net_droop_shortfall_wh"]
                r["delta_net_droop_shortfall_wh"] = 0.
            if r["reference_arm"] == "ppo" and r["seed"] == design["seed_ids"][0]:
                r["full_unserved_wh"] = r["reference_unserved_wh"] + .01
                r["delta_unserved_wh"] = .01
        results = decide_panel(rows, design, "primary")
        self.assertTrue(results["rule"]["feeder_shortage_passed"])
        self.assertFalse(results["rule"]["net_droop_passed"])
        self.assertFalse(results["rule"]["passed"])
        self.assertGreater(results["ppo"]["overall"]["gain_wh"], 0.05)
        self.assertFalse(results["ppo"]["gates"]["all_seed_directions"])

    def test_new_violating_pair_cannot_be_offset_by_other_cases(self):
        design = read_design()
        rows = rows_for_panel(design)
        rows[0].update(full_thermal_violation_s=1., delta_thermal_violation_s=1.)
        rows[1].update(reference_thermal_violation_s=3., delta_thermal_violation_s=-3.)
        result = decide_panel(rows, design, "primary")["rule"]
        self.assertFalse(result["gates"]["thermal"])
        self.assertTrue(result["gates"]["voltage"])
        self.assertEqual(result["overall"]["safety"]["thermal"]["newly_violating_pairs"], 1)
        self.assertAlmostEqual(result["overall"]["safety"]["thermal"]["delta_total_s"], -2.)

    def test_absence_of_sustained_underdelivery_preserves_measured_results(self):
        design = read_design()
        rows = rows_for_panel(design)
        for row in rows:
            row.update(full_under_delivery_observed=False, reference_under_delivery_observed=False)
        panel = decide_panel(rows, design, "primary")["rule"]
        self.assertFalse(panel["gates"]["sustained_underdelivery"])
        self.assertFalse(panel["passed"])
        self.assertTrue(panel["feeder_shortage_passed"])
        self.assertTrue(panel["net_droop_passed"])
        self.assertEqual(panel["overall"]["n_pairs"], 54)
        self.assertEqual(panel["overall"]["per_feeder"]["a"]["changed_pairs"], 54)

    def test_closed_panel_writes_standalone_gates_and_physical_feeder_rows(self):
        design = read_design()
        rows = rows_for_panel(design)
        rows += [dict(r, panel="replication") for r in rows]
        for r in rows:
            if r["panel"] == "replication" and r["reference_arm"] == "rule":
                r.update(full_unserved_wh=r["reference_unserved_wh"], delta_unserved_wh=0.)
        panels = {p: decide_panel(rows, design, p) for p in ("primary", "replication")}
        report = dict(status="not_supported", execution_git="fixture", inventory={"expected_native_trajectories": 2736},
                      panels=panels, training=[], ablations={}, holdout_sensor_residuals={})
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "fixture"
            write_report(folder, report, rows)
            contents = (folder / "report.md").read_text()
            self.assertIn("逐站绝对改善", contents)
            self.assertIn("## 馈线实交", contents)
            self.assertEqual(json.loads((folder / "report.json").read_bytes())["status"], "not_supported")
            with (folder / "pairs.csv").open() as fp:
                records = list(csv.DictReader(fp))
            self.assertEqual(len(records), 324)
            self.assertIn("a_full_peak_loading_pu", records[0])
            self.assertIn("a_full_onset_measured_kw", records[0])
            self.assertIn("earliest_possible_grid_effect_s", records[0])

    def test_mismatched_case_count_rejected(self):
        design = read_design()
        rows = rows_for_panel(design)
        rows[0]["case_index"] = rows[1]["case_index"]
        with self.assertRaisesRegex(EvidenceError, "incomplete paired panel"):
            decide_panel(rows, design, "primary")

    def test_checkpoint_replay_counts_real_adam_steps_and_frozen_tensor_values(self):
        import torch
        from .driver import state_digest
        from .paired_policy import PairedPolicy, make_paired_optimizer
        from .unified_marl import UnifiedPolicy

        design = read_design()
        model = PairedPolicy(UnifiedPolicy(), 17011)
        before = state_digest(model)
        actor_before = {name: p.detach().clone() for name, p in model.heads["master"].actor.named_parameters()}
        optimizer = make_paired_optimizer(model, design["lr"])
        for _ in range(4):
            optimizer.zero_grad(set_to_none=True)
            sum(p.square().mean() for p in model.heads["master"].parameters()).backward()
            optimizer.step()
        heads = {r: state_digest(model.heads[r]) for r in ("battery", "pv")}
        identity = {"case": {"index": 0}, "arm": "full"}
        actor_delta = sum(float((p.detach() - actor_before[name]).double().square().sum())
                          for name, p in model.heads["master"].actor.named_parameters()) ** .5
        u = dict(optimizer_steps=4, epoch_losses=[1.] * 4, slow_decisions=16, fast_samples=192,
                 fast_by_role={f"{r}/{s}": 32 for r in heads for s in design["sites"]},
                 paired_credit_enabled=True, actor_delta_l2=actor_delta)
        doc = dict(weights=deepcopy(model.state_dict()), optimizer=deepcopy(optimizer.state_dict()), identity=identity,
                   frozen=heads, model_before=before, model_digest=state_digest(model))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pt = folder / "policy.pt"
            torch.save(doc, pt)
            receipt = dict(checkpoint_sha256=digest_file(pt), model_before=before, model_after=state_digest(model), update=u)
            confirm_checkpoint(folder, model, optimizer, receipt, identity, design, heads, actor_before)
            for field in ("step", "weights"):
                bad = deepcopy(doc)
                if field == "step":
                    next(iter(bad["optimizer"]["state"].values()))["step"].fill_(3)
                else:
                    name = next(k for k in bad["weights"] if k.startswith("heads.battery.actor."))
                    bad["weights"][name] += .05
                torch.save(bad, pt)
                receipt["checkpoint_sha256"] = digest_file(pt)
                with self.subTest(field=field), self.assertRaises(EvidenceError):
                    confirm_checkpoint(folder, model, optimizer, receipt, identity, design, heads, actor_before)
            torch.save(doc, pt)
            receipt.update(checkpoint_sha256=digest_file(pt), update=dict(u, actor_delta_l2=actor_delta + .001))
            with self.assertRaisesRegex(EvidenceError, "native actor path"):
                confirm_checkpoint(folder, model, optimizer, receipt, identity, design, heads, actor_before)

    def test_sensor_tail_recomputed_from_raw_and_clock_enforced(self):
        signal = [[i / 60, 3.0] for i in range(121)]
        groups = {"physical_native": [dict(port="a", p_kw=signal, q_kvar=signal)],
                  "sensor_means": [dict(port="a", means=[[3.0, 3.0]])]}
        holds = [dict(slot=1, write_s=1.0, end_s=2.0)]
        self.assertEqual(sensor_means(groups, holds, ["a"]), {"a": [[3.0, 3.0]]})
        wrong = deepcopy(groups)
        wrong["sensor_means"][0]["means"][0][0] = 2.
        with self.assertRaisesRegex(EvidenceError, "tail mean"):
            sensor_means(wrong, holds, ["a"])
        groups["physical_native"][0]["p_kw"].pop(48)
        with self.assertRaisesRegex(EvidenceError, "sensor clock"):
            sensor_means(groups, holds, ["a"])

    def test_frozen_graph_weights_reproduce_forced_and_stochastic_device_probabilities(self):
        import torch
        from .paired_policy import PairedCoordinator, PairedPolicy
        from .three_ports import configuration
        from .unified_marl import UnifiedPolicy

        torch.manual_seed(17011)
        ctrl = PairedCoordinator(PairedPolicy(UnifiedPolicy(), 17011), configuration(), "ppo", 915)
        emitted = []
        ctrl.emit = emitted.append
        args = (torch.randn(4, 18), torch.stack([torch.eye(4)] * 3), [0, 1], torch.zeros(6))
        for mask in ([True, False], [True, True]):
            ctrl.decide("pv", args, mask, 23, 22, "IEEE13")
            original = emitted[-1]
            replay_fast_decision(ctrl, original, args, 2, emitted)
            for forged in (dict(original, log_prob=7.), dict(original, log_prob=-.13),
                           dict(original, action=1 - original["action"])):
                with self.subTest(mask=mask, forged=forged), self.assertRaisesRegex(EvidenceError, "frozen fast"):
                    replay_fast_decision(ctrl, forged, args, 2, emitted)

    def test_commissioned_meters_reject_wrong_port_and_dropouts_allowing_physical_cross_response(self):
        import numpy as np

        sites = ["a", "b", "c"]
        neutral = [dict(slot=i, write_s=float(i), end_s=i+1., target={s: [0., 0.] for s in sites}) for i in (22, 23, 24)]
        quiet = dict(holds=neutral, sensors={s: [[0., 0.]] * 3 for s in sites})
        active = deepcopy(neutral)
        active[1]["target"]["a"] = [26., 0.]
        active[2]["target"]["b"] = [8., 3.]
        response = np.eye(6)
        response[0, 3] = -.06
        calibration = dict(sites=sites, matrix=response)
        case = dict(event={"kw": 26., "start": 23}, disturbance_site="a")
        correct = {s: [list(f["target"][s]) for f in active] for s in sites}
        correct["b"][1][1] = -1.56
        r = compare_sensors(active, correct, quiet, case, 1.5, calibration)["b"]
        self.assertGreater(r["max_q_error_kvar"], 1.5)
        self.assertAlmostEqual(r["calibrated_max_q_error_kvar"], 0.)
        reversed_port = deepcopy(correct)
        reversed_port["b"][1][0] = 26.
        silent_after_onset = deepcopy(correct)
        silent_after_onset["b"][2] = [0., 0.]
        for damaged in (reversed_port, silent_after_onset):
            with self.assertRaisesRegex(EvidenceError, "commissioned physical meter mismatch"):
                compare_sensors(active, damaged, quiet, case, 1.5, calibration)


if __name__ == "__main__":
    unittest.main()
