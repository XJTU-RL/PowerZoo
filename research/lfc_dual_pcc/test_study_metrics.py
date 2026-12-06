"""Analytic checks for the pre-registered raw meter scoring rules."""
from copy import deepcopy
import unittest

from .study_metrics import _absolute_frequency_integral, score_episode


def episode(*, extra_dip=None, pulse=True, delivery_pattern=None):
    # Intentionally simple fixture with known physical intervals and cross-feeder cancellation.
    sites = ("a", "b", "c")
    first, end, lag = 2, 16, 1 / 30
    schedule = [4, 6, 8, 10]
    cfg = dict(sites=sites, window_slots=schedule, slow_s=2, max_request_kw=8,
               droop_kw_hz=1e5, disturbance_site="c", expected_voltage_channels=dict.fromkeys(sites, 2),
               clock=dict(first_hold_s=first, stop_s=end, max_pause_lag_s=lag,
                          exchange_s=1, native_frequency_period_s=0.2, report_latency_s=0.1))
    event = dict(start=4, stop=10, kw=35.0)
    samples = []
    for index in range(5 * end + 1):
        t = index / 5
        outside = pulse and 4.2 <= t <= 10.0
        outside = outside or extra_dip is not None and t == extra_dip
        samples.append((t, 59.9998 if outside else 60.0))
    meters, dispatches = [], []
    limits = {slot: (8.0 if samples[5 * slot][1] < 60 else 0.0) for slot in schedule}
    shares = {slot: dict(zip(sites, (3.0, 3.0, 1.0) if load else (0.0,) * 3))
              for slot, load in limits.items()}
    for slot in range(first, end):
        now = slot + lag
        src = meters[-2] if len(meters) >= 2 else None
        issue = next((s for s in schedule if s < slot <= s + 2), None)
        requests = deepcopy(shares[issue]) if issue is not None else dict.fromkeys(sites, 0.0)
        delivery = dict.fromkeys(sites, 0.0)
        if any(requests.values()):
            if delivery_pattern:
                delivery = delivery_pattern(slot, requests)
            else:
                delivery.update(a=1.0, b=5.0, c=1.0)
        event_kw = 35.0 if 4 <= slot < 10 else 0.0
        actual, targets = {}, {}
        for index, site in enumerate(sites):
            action = int(delivery[site] != 0.0)
            pcc = [100.0 * (index + 1) - delivery[site], 1.0]
            local = [0.96, 1.05]
            if site == "a" and slot == 7:
                local[0] = 0.94
            if site == "b" and slot in (7, 8):
                local[1] = 1.06
            overloaded = slot == 8 and site in ("a", "c") or slot == 15 and site == "b"
            loading = 1.02 if overloaded else 0.8
            inventory = dict(complete=True, missing={}, line_count=1, winding_count=1,
                             loading_pu={"line.l": loading, "transformer.t:1": 0.4})
            actual[site] = dict(veto=[], pcc=pcc, delivered_kw=delivery[site], action=action,
                                end_local_s=slot - first + 1, voltage=dict(zip(("1.1", "1.2"), local)),
                                max_loading=loading, thermal_coverage=inventory)
            old_delivery = src["delivered"][site] if src is not None else 0.0
            targets[site] = [20.0 - old_delivery + (event_kw if site == "c" else 0.0), 2.0]
        h = dict(slot=slot, write_s=now, end_s=now + 1, arrival_s=now + 1.1,
                 used_slot=src["slot"] if src else None, received_s=src["arrival_s"] if src else None,
                 frequency=samples[5 * slot], event_kw=event_kw, request=requests,
                 actual=actual, target=targets, delivered=delivery,
                 actions={s: actual[s]["action"] for s in sites}, pcc={s: actual[s]["pcc"] for s in sites})
        meters.append(h)
        if slot in schedule:
            dispatches.append(dict(sequence=slot, sampled=now, arrival=now + 0.1,
                                   effective=slot + 1, expiry=slot + 3,
                                   frequency_sample_s=float(slot), report=slot - 2,
                                   demand_kw=limits[slot], ids=list(sites), caps_kw=[3.0, 3.0, 1.0], data=deepcopy(shares[slot])))
    return (meters, samples, 60.0, event, cfg), dispatches


class StudyMetricTests(unittest.TestCase):
    def test_signed_pcc_energy_positive_parts_and_unallocated_droop(self):
        args, commands = episode()
        out = score_episode(*args, dispatches=commands)
        self.assertAlmostEqual(out["scored_duration_s"], 12 - 1 / 30)
        self.assertAlmostEqual(out["requested_wh"], 7.0 * 6 / 3.6)
        self.assertAlmostEqual(out["unserved_wh"], 2.0 * 6 / 3.6)
        self.assertAlmostEqual(out["net_unserved_wh"], 0.0)
        self.assertAlmostEqual(out["unallocated_wh"], 6 / 3.6)
        self.assertAlmostEqual(out["net_droop_shortfall_wh"], 6 / 3.6)
        self.assertEqual(out["per_feeder"]["a"]["first_two_shortfall_slots"], [7, 8])
        self.assertEqual(out["per_feeder"]["a"]["longest_shortfall_holds"], 6)
        self.assertTrue(out["under_delivery_observed"])
        self.assertTrue(out["dispatch_verified"])
        self.assertFalse(score_episode(*args)["dispatch_verified"])

    def test_one_step_or_alternating_feeder_is_not_sustained(self):
        def alternate(slot, request):
            served = request.copy()
            served["a" if slot % 2 else "b"] -= 0.1
            return served
        args, commands = episode(delivery_pattern=alternate)
        out = score_episode(*args, dispatches=commands)
        self.assertFalse(out["under_delivery_observed"])
        self.assertAlmostEqual(out["per_feeder"]["a"]["peak_shortfall_kw"], 0.1)
        self.assertEqual(out["per_feeder"]["b"]["longest_shortfall_holds"], 1)

    def test_observed_nadir_and_final_dwell_from_both_clocks(self):
        args, commands = episode()
        out = score_episode(*args, dispatches=commands)
        self.assertEqual(out["recovery_status"], "recovered")
        self.assertEqual(out["nadir_hz"], 59.9998)
        self.assertAlmostEqual(out["nadir_time_s"], 4.2)
        self.assertAlmostEqual(out["recovery_s"], 10.2 - (4 + 1 / 30))
        self.assertAlmostEqual(out["recovery_after_release_s"], 0.2 - 1 / 30)
        self.assertEqual(out["restricted_recovery_s"], out["recovery_s"])
        self.assertGreater(out["iae_hz_s"], 0.0)

    def test_late_rebound_invalidates_an_earlier_recovery(self):
        args, commands = episode(extra_dip=14.2)
        out = score_episode(*args, dispatches=commands)
        self.assertEqual(out["recovery_status"], "right_censored")
        self.assertIsNone(out["recovery_s"])
        self.assertIsNone(out["recovery_after_release_s"])
        self.assertAlmostEqual(out["restricted_recovery_s"], 12 - 1 / 30)
        self.assertAlmostEqual(out["restricted_recovery_after_release_s"], 6 - 1 / 30)

    def test_never_left_band_is_separate_from_observed_recovery(self):
        args, commands = episode(pulse=False)
        out = score_episode(*args, dispatches=commands)
        self.assertEqual(out["recovery_status"], "never_left_band")
        self.assertIsNone(out["recovery_s"])
        self.assertEqual(out["restricted_recovery_s"], 0.0)
        self.assertEqual(out["iae_hz_s"], 0.0)

    def test_integral_splits_sign_changes_and_clips_partial_intervals(self):
        # Integral of |t-1| on [0.5, 2] = 0.125 + 0.5.
        self.assertAlmostEqual(_absolute_frequency_integral([(0, 59), (2, 61)], 60, 0.5, 2), 0.625)

    def test_constraint_durations_are_unions_and_final_hold_is_clipped(self):
        args, commands = episode()
        out = score_episode(*args, dispatches=commands)
        self.assertTrue(out["constraint_coverage_complete"])
        self.assertAlmostEqual(out["voltage_violation_s"], 2.0)
        self.assertAlmostEqual(out["per_feeder"]["a"]["voltage_violation_s"], 1.0)
        self.assertAlmostEqual(out["per_feeder"]["b"]["voltage_violation_s"], 2.0)
        self.assertAlmostEqual(out["thermal_violation_s"], 2 - 1 / 30)
        self.assertEqual(out["per_feeder"]["a"]["peak_loading_pu"], 1.02)

    def test_historical_peaks_without_inventory_and_missing_thermal_data(self):
        args, commands = episode()
        for h in args[0]:
            del h["actual"]["a"]["thermal_coverage"]
        out = score_episode(*args, dispatches=commands)
        self.assertFalse(out["constraint_coverage_complete"])
        self.assertIsNone(out["thermal_violation_s"])
        self.assertEqual(out["per_feeder"]["a"]["peak_loading_pu"], 1.02)
        self.assertFalse(out["per_feeder"]["a"]["thermal_inventory_verified"])
        del args[0][6]["actual"]["a"]["max_loading"]
        out = score_episode(*args, dispatches=commands)
        self.assertIsNone(out["per_feeder"]["a"]["peak_loading_pu"])
        self.assertIsNone(out["per_feeder"]["a"]["thermal_violation_s"])

    def test_deadband_preserves_zero_and_rejects_premature_support(self):
        args, commands = episode()
        cfg = args[4]
        cfg["minimum_request_kw"] = 0.05
        # This measurement is inside the reference window: update the measured reference too.
        trace = args[1]
        trace[20] = (4.0, 60 - 1e-7)
        args[0][2]["frequency"] = trace[20]
        reference = sum(f for t, f in trace if 2 + 1 / 30 < t < 4 + 1 / 30) / 10
        args = (*args[:2], reference, *args[3:])
        out = score_episode(*args, dispatches=commands)
        self.assertAlmostEqual(out["unallocated_wh"], 6 / 3.6)
        h = args[0][2]
        h["actions"]["b"] = h["actual"]["b"]["action"] = 2
        with self.assertRaisesRegex(ValueError, "pre-event support"):
            score_episode(*args, dispatches=commands)
        h["actions"]["b"] = h["actual"]["b"]["action"] = 0
        cfg.pop("minimum_request_kw")
        with self.assertRaisesRegex(ValueError, "allocated cluster capacity"):
            score_episode(*args, dispatches=commands)

    def test_raw_trace_integrity_and_consumed_command_joins(self):
        def corrupt(kind, args, commands):
            frames, trace, *_ = args
            h = frames[5]
            if kind == "dispatch":
                commands[1]["data"]["a"] += 0.1
            elif kind == "transport":
                h["target"]["a"][0] -= 0.2
            elif kind == "meter":
                h["delivered"]["a"] -= 1.0
            elif kind == "event":
                h["event_kw"] = 0.0
            elif kind == "gap":
                del frames[5]
            elif kind == "cadence":
                del trace[9]
            elif kind == "horizon":
                trace.pop()
            elif kind == "reference":
                trace[15] = (trace[15][0], 60.01)
            elif kind == "phase":
                h["actual"]["a"]["voltage"].pop("1.2")
            elif kind == "thermometry":
                h["actual"]["a"]["thermal_coverage"]["loading_pu"]["line.l"] = 0.5
        for kind in ("dispatch", "transport", "meter", "event", "gap", "cadence", "horizon",
                     "reference", "phase", "thermometry"):
            with self.subTest(kind=kind):
                args, commands = episode()
                corrupt(kind, args, commands)
                with self.assertRaises(ValueError):
                    score_episode(*args, dispatches=commands)


if __name__ == "__main__":
    unittest.main()
