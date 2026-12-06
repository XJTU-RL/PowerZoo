"""Boundary and integrity checks for the archived-trajectory nadir timing diagnostic."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import inspect_nadir_timing as timing
from .report_study import EvidenceError
from .unified_marl import allocation_choices


class NadirTimingTests(unittest.TestCase):
    # The lower value at the event write and the final value beyond H are outside the score.
    samples = [(1.0, 58.), (1.2, 59.), (1.4, 60.), (1.6, 59.), (1.8, 58.)]

    def test_tied_minimum_in_prefix_is_one_sided_and_forced_is_equal(self):
        row = timing.nadir_bound(self.samples, 1., 1.6, 1.433)
        self.assertEqual((row["classification"], row["alternative_nadir_relation"]),
                         ("observed_nadir_in_common_prefix", "at_most"))
        self.assertEqual((row["observed_nadir_time_s"], row["alternative_nadir_bound_hz"],
                          row["first_possibly_affected_frequency_sample_s"]), (1.2, 59., 1.6))
        forced = timing.nadir_bound(self.samples, 1., 1.6, None)
        self.assertEqual((forced["alternative_nadir_relation"], forced["common_event_samples"]), ("equal", 3))
        self.assertIsNone(forced["first_possibly_affected_frequency_sample_s"])

    def test_equal_or_nearly_equal_grid_sample_has_no_fixed_nadir_certificate(self):
        for write in (1.16, 1.2, 1.2 + timing.TIME_EPS / 2):
            with self.subTest(write=write):
                row = timing.nadir_bound(self.samples, 1., 1.6, write)
                self.assertEqual(row["classification"], "timing_allows_nadir_effect")
                self.assertEqual(row["first_possibly_affected_frequency_sample_s"], 1.2)
                self.assertIsNone(row["alternative_nadir_bound_hz"])

    def test_exact_native_vectors_mask_and_issued_action(self):
        ids, caps, demand = ["A", "B", "C"], [4., 2., 0.], 3.
        choices, mask = allocation_choices(caps, demand)
        data = dict(ids=ids, caps_kw=caps, demand_kw=demand, favored="A", data=dict(zip(ids, choices[0])))
        policy = dict(action=0, mask=mask)
        legal, n = timing.legal_vectors(ids, caps, demand, policy, data)
        self.assertEqual(set(legal), {0, 1})
        self.assertEqual(n, 2)
        with self.assertRaisesRegex(EvidenceError, "mask"):
            timing.legal_vectors(ids, caps, demand, dict(policy, mask=[True]*4), data)
        with self.assertRaisesRegex(EvidenceError, "issued allocation"):
            timing.legal_vectors(ids, caps, demand, policy, dict(data, data=dict(zip(ids, choices[1]))))
        for forced_demand in (0., 6., 9.):
            choices, mask = allocation_choices(caps, forced_demand)
            record = dict(data, demand_kw=forced_demand, favored=None, data=dict(zip(ids, choices[-1])))
            self.assertEqual(timing.legal_vectors(ids, caps, forced_demand, dict(action=3, mask=mask), record)[1], 1)

    def test_transport_uses_the_return_source_and_its_native_arrival(self):
        local = dict(slot=23, write_s=23.033, end_s=24.033, used_slot=None, request={"A": 1.}, pcc={"A": [6., 3.]},
                     delivered={"A": 1.})
        middle = dict(slot=24, write_s=24.033, used_slot=None)
        grid = dict(slot=25, write_s=25.033, used_slot=23, received_s=24.133, target={"A": [5., 3.]})
        args = ({23: local, 24: middle, 25: grid}, {23: 22, 24: 22, 25: 24},
                {23: SimpleNamespace(sampled=24.033, arrival=24.133)}, [(25., 60.), (25.2, 59.99)],
                {"A": [[6., 3.], [6., 3.], [5., 3.]]}, 44)
        row = timing.causal_path(22, *args)
        self.assertEqual((row["first_local_slot"], row["first_grid_slot"], row["first_frequency_sample_at_or_after_write_s"]),
                         (23, 25, 25.2))
        grid["received_s"] = 24.033
        with self.assertRaisesRegex(EvidenceError, "received return"):
            timing.causal_path(22, *args)
        grid["used_slot"] = 24
        with self.assertRaisesRegex(EvidenceError, "first grid write"):
            timing.causal_path(22, *args)

    def test_closed_gate_cannot_open_heldout_data(self):
        with TemporaryDirectory() as tmp, patch.object(timing, "inventory") as files:
            with self.assertRaisesRegex(EvidenceError, "admission is absent"):
                timing.closed_evaluations(Path(tmp), {}, {}, {})
            files.assert_not_called()


if __name__ == "__main__":
    unittest.main()
