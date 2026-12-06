"""Controlled mechanism checks for physical-branch credit, not performance evidence."""
from copy import deepcopy
import json
import unittest

import torch

from .driver import state_digest
from .paired_policy import (PairedCoordinator, PairedPolicy, _clipped_term, _remaining_returns,
                            make_paired_optimizer, pack_branch, unpack_branch, update_paired)
from .study_policy import DISCOUNT_PER_SECOND, POWER_SCALE_KW, SHORTFALL_WEIGHT, _distribution
from .test_unified_marl import SITES, fixture, meter
from .unified_marl import UnifiedPolicy


def branch(model, arm, seed, index, *, earliest=24, single=False):
    template, plants, events = fixture(model, SITES[:3])
    cfg = template.cfg
    cfg["clock"]["stop_s"] = 34.
    ctrl = PairedCoordinator(model, cfg, arm, seed, branch=index, focus_slot=earliest)
    ctrl.emit, ctrl.graphs = events.append, template.graphs
    frames, trace = [], []
    error = .000067
    for slot in range(20, 34):
        # An early forced window at 24 followed by two discretionary windows.
        requested_error = 0. if single or slot < 26 else error
        req, actions = ctrl.dispatch(slot, float(slot), slot - .2, requested_error, plants)
        row = meter(slot, req, actions, plants)
        row["event_kw"] = 25. if 23 <= slot < 30 else 0.
        ctrl.receive(row, plants)
        frames.append(row)
        delivered = sum(frames[-3]["delivered"].values()) if len(frames) >= 3 else 0.
        error = (7.5 - .2 * delivered) / cfg["droop_kw_hz"]
        trace.append((slot + .5, 60. - error))
    trace.append((34., 60. - error))
    return ctrl, frames, trace, 60., events


def args(pair):
    return (*pair[0][:4], *pair[1][:4])


def find_seed(model, different):
    for seed in range(1, 41):
        sample = [branch(model, "full", seed, k) for k in (0, 1)]
        records = [next(r for r in c.slow_records if r.slot == c.realized_focus) for c, *_ in sample]
        if (records[0].action != records[1].action) == different:
            return seed, sample
    raise AssertionError("fixture did not sample the requested physical cases")


class PairedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(137)
        self.base = UnifiedPolicy()
        self.model = PairedPolicy(self.base, 123)

    def test_causal_focus_independent_draw_only_at_focus_and_native_gradient(self):
        seed, pair = find_seed(self.model, True)
        a, b = pair[0][0], pair[1][0]
        self.assertEqual((a.realized_focus, b.realized_focus), (26, 26))
        events = [{(e["slot"], e["site"], e["role"]): e for e in item[-1] if e["phase"] == "policy"}
                  for item in pair]
        self.assertEqual(set(events[0]), set(events[1]))
        for key, ea in events[0].items():
            eb = events[1][key]
            self.assertEqual(ea["uniform"] == eb["uniform"], key != (26, None, "master"))
            if ea["slot"] < 26:
                self.assertEqual(ea["action"], eb["action"])
        self.assertTrue(all("delivery." not in key for key in self.model.state_dict()))
        fast = [state_digest(self.model.heads[k]) for k in ("battery", "pv")]
        idx = a.cfg["window_slots"].index(26)
        ga, _ = _remaining_returns(*pair[0][:4])
        gb, _ = _remaining_returns(*pair[1][:4])
        diff = ga[idx] - gb[idx]
        self.assertGreater(abs(diff), 1e-4)
        head = self.model.heads["master"]
        ra, rb = (c.slow_records[idx] for c in (a, b))
        za = _distribution(head.actor(ra.rows, ra.active), ra.mask)[ra.action]
        zb = _distribution(head.actor(rb.rows, rb.active), rb.mask)[rb.action]
        analytic = torch.autograd.grad(-.5 * diff * (za - zb), list(head.actor.parameters()))
        exact = sum(g.double().square().sum().item() for g in analytic) ** .5
        focal_loss = (_clipped_term(head, ra, diff) + _clipped_term(head, rb, -diff)) * .5
        clipped = torch.autograd.grad(focal_loss, list(head.actor.parameters()))
        for expected, actual in zip(analytic, clipped, strict=True):
            torch.testing.assert_close(expected, actual, rtol=1e-6, atol=1e-7)
        result = update_paired(*args(pair), make_paired_optimizer(self.model, .001), epochs=3)
        self.assertEqual((result["optimizer_steps"], result["slow_decisions"], result["fast_samples"]), (3, 8, 96))
        self.assertAlmostEqual(result["pair"]["paired_score_gradient_l2"], exact, places=7)
        self.assertEqual(result["pair"]["focus_return_to_go"], [ga[idx], gb[idx]])
        self.assertEqual(result["pair"]["focus_return_difference"], diff)
        self.assertEqual(result["pair"]["prefix_holds"], 7)
        self.assertTrue(result["pair"]["focus_actions_differ"])
        self.assertNotEqual(*result["pair"]["focus_requests_kw"])
        self.assertGreater(result["actor_gradient_l2"], 0.)
        self.assertEqual(fast, [state_digest(self.model.heads[k]) for k in ("battery", "pv")])
        self.assertEqual(a.episode_seed, seed)

    def test_two_actual_branches_can_choose_identically(self):
        _, pair = find_seed(self.model, False)
        opt = make_paired_optimizer(self.model, .002)
        a, b = pair
        bad = list(b[2])
        bad[-1] = (bad[-1][0], bad[-1][1] - .00001)
        with self.assertRaisesRegex(ValueError, "same-action outcome"):
            update_paired(*a[:4], b[0], b[1], bad, b[3], opt)
        result = update_paired(*args(pair), opt)
        info = result["pair"]
        self.assertFalse(info["focus_actions_differ"])
        self.assertTrue(info["same_outcome_verified"])
        self.assertEqual(info["paired_score_gradient_l2"], 0.)
        self.assertEqual(info["focus_return_difference"], 0.)
        self.assertEqual(info["realized_focus"], 26)

    def test_no_choice_reports_zero_gradient_even_when_adam_momentum_moves_weights(self):
        _, pair = find_seed(self.model, True)
        opt = make_paired_optimizer(self.model, .001)
        update_paired(*args(pair), opt)
        forced = [branch(self.model, "full", 19, k, single=True) for k in (0, 1)]
        result = update_paired(*args(forced), opt, epochs=1)
        self.assertIsNone(result["pair"]["realized_focus"])
        self.assertEqual(result["nonforced_slow_decisions"], 0)
        self.assertEqual(result["pair"]["paired_score_gradient_l2"], 0.)
        self.assertEqual(result["actor_gradient_l2"], 0.)
        self.assertGreater(result["actor_delta_l2"], 0.)
        self.assertTrue(result["pair"]["same_outcome_verified"])

    def test_matched_ppo_and_no_cf_alias_and_loss_isolation(self):
        seed, _ = find_seed(self.model, True)
        trained = {}
        for arm in ("ppo", "no_cf", "full", "no_feedback"):
            model = deepcopy(self.model)
            pair = [branch(model, arm, seed, k) for k in (0, 1)]
            result = update_paired(*args(pair), make_paired_optimizer(model, .002), epochs=3)
            trained[arm] = (state_digest(model), state_digest(model.heads["master"].critic), result)
        self.assertEqual(trained["ppo"], trained["no_cf"])
        self.assertEqual(trained["ppo"][1], trained["full"][1])
        self.assertNotEqual(trained["ppo"][0], trained["full"][0])
        for arm, (_, _, result) in trained.items():
            self.assertEqual(result["optimizer_steps"], 3)
            self.assertEqual(result["slow_decisions"], 8)
            self.assertEqual(result["paired_credit_enabled"], arm in ("full", "no_feedback"))

    def test_json_branch_tape_round_trip_checks_actions_and_config(self):
        seed, pair = find_seed(self.model, True)
        restored = []
        for ctrl, frames, trace, ref, _ in pair:
            # A worker's closures, graph or circuit handles cannot be serialized here.
            tape = json.loads(json.dumps(pack_branch(ctrl), allow_nan=False))
            clone = unpack_branch(self.model, ctrl.cfg, tape)
            self.assertEqual(tape, pack_branch(clone))
            restored.extend([clone, frames, trace, ref])
            corrupt = deepcopy(tape)
            corrupt["records"][0]["issued_kw"][1] += .1
            attempt = unpack_branch(self.model, ctrl.cfg, corrupt)
            if ctrl.branch == 1:
                with self.assertRaisesRegex(ValueError, "issued physical"):
                    update_paired(*restored[:4], attempt, frames, trace, ref, make_paired_optimizer(self.model, .001))
            with self.assertRaisesRegex(ValueError, "configuration"):
                unpack_branch(self.model, dict(ctrl.cfg, max_request_kw=20.), tape)
        output = update_paired(*restored, make_paired_optimizer(self.model, .001), epochs=1)
        self.assertEqual(output["pair"]["realized_focus"], 26)
        self.assertGreater(output["pair"]["paired_score_gradient_l2"], 0.)
        self.assertEqual(restored[0].episode_seed, seed)

    def test_release_tail_includes_horizon_sample_clips_hold_and_rejects_truncation(self):
        ctrl, frames, trace, ref, _ = branch(self.model, "full", 1, 0)
        # Final PCC observation extends 1/30 s beyond the protocol horizon.
        last = deepcopy(frames[-1])
        last["end_s"] += 1./30
        last["delivered"][SITES[0]] = -2.
        frames = [*frames[:-1], last]
        trace = [(t, ref if t < 34. else ref - .0002) for t, _ in trace]
        _, audit = _remaining_returns(ctrl, frames, trace, ref)
        tail = audit["post_service"]
        local, grid = audit["windows"][-1]["local_and_grid_slots"][-1]
        holds = {f["slot"]: f for f in frames}
        duration = 34. - last["write_s"]
        expected_f = (DISCOUNT_PER_SECOND ** (last["write_s"] - holds[grid]["end_s"])
                      * duration * mean_abs_frequency(ref, trace[-2:]) / ctrl.cfg["frequency_scale_hz"])
        expected_m = (DISCOUNT_PER_SECOND ** (last["write_s"] - holds[local]["end_s"])
                      * duration * 2. / POWER_SCALE_KW)
        self.assertAlmostEqual(tail["frequency_cost"], expected_f)
        self.assertAlmostEqual(tail["scaled_positive_shortfall"], expected_m)
        self.assertAlmostEqual(tail["reward"], -expected_f - SHORTFALL_WEIGHT * expected_m)
        with self.assertRaisesRegex(ValueError, "truncated"):
            _remaining_returns(ctrl, frames, trace[:-1], ref)


def mean_abs_frequency(ref, samples):
    return sum(abs(ref - hz) for _, hz in samples) / len(samples)


if __name__ == "__main__":
    unittest.main()
