"""Regression tests for arm identity, causal delivery credit and common random numbers."""
from copy import deepcopy
import unittest

import torch

from .clock_graph import tensor
from .driver import state_digest
from .study_policy import (COUNTERFACTUAL_WEIGHT, StudyCoordinator, StudyPolicy, _actor_terms,
                           _distribution, _outcomes, _rule, keyed_uniform, make_optimizer,
                           update_slow, without_delivery)
from .test_unified_marl import SITES, fixture, meter
from .unified_marl import UnifiedPolicy, allocation_choices, slow_state


def rollout(model, arm, seed=411, *, greedy=False):
    # Local deterministic mechanism test, including the two-slot physical return path.
    reference, plants, events = fixture(model, SITES[:3])
    ctrl = StudyCoordinator(model, reference.cfg, arm, seed, greedy_master=greedy)
    ctrl.emit, ctrl.graphs = events.append, reference.graphs
    frames, trace = [], []
    feedback = .00007
    for slot in range(20, 34):
        req, actions = ctrl.dispatch(slot, float(slot), slot - .2, feedback, plants)
        frame = meter(slot, req, actions, plants)
        ctrl.receive(frame, plants)
        frames.append(frame)
        delivered = sum(frames[-3]["delivered"].values()) if len(frames) >= 3 else 0.
        feedback = (7.5 - .15 * delivered) / ctrl.cfg["droop_kw_hz"]
        trace.append((slot + .5, 60. - feedback))
    return ctrl, frames, trace, events


def frozen(model):
    return tuple(state_digest(model.heads[role]) for role in ("battery", "pv"))


class StudyTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(201)
        self.base = UnifiedPolicy()
        self.model = StudyPolicy(self.base, 819)

    def test_freeze_parent_alias_and_executed_outcomes(self):
        base_digest = state_digest(self.base)
        fast_digest = frozen(self.model)
        first = {}
        for arm in ("ppo", "no_cf", "full", "no_feedback"):
            model = deepcopy(self.model)
            opt = make_optimizer(model, .002)
            ctrl, frames, trace, events = rollout(model, arm)
            if arm != "no_feedback":
                self.assertEqual([r.predicted.var(0).sum().item() for r in ctrl.slow_records], [0.] * 4)
            result = update_slow(ctrl, frames, trace, 60., opt, epochs=3)
            self.assertEqual((result["optimizer_steps"], result["slow_decisions"], result["fast_samples"]), (3, 4, 48))
            self.assertEqual(result["contrast_range_max"], 0.)
            self.assertGreater(result["actor_delta_l2"], 0.)
            self.assertEqual(frozen(model), fast_digest)
            self.assertNotEqual(state_digest(model.delivery), state_digest(self.model.delivery))
            self.assertEqual({int(v["step"]) for v in opt.state.values()}, {3})
            self.assertTrue(all(p.grad is None for role in ("battery", "pv") for p in model.heads[role].parameters()))
            with self.assertRaisesRegex(ValueError, "fresh"):
                update_slow(ctrl, frames, trace, 60., opt)

            outcomes = [e for e in events if e["phase"] == "slow_outcome"]
            self.assertEqual(len(outcomes), 4)
            for item, decision in zip(outcomes, ctrl.slow_records, strict=True):
                self.assertEqual(item["chosen_priority"], decision.action)
                self.assertEqual(item["local_and_grid_slots"],
                                 [[decision.slot + 1, decision.slot + 3], [decision.slot + 2, decision.slot + 4]])
                windows = [frames[s - 20] for s, _ in item["local_and_grid_slots"]]
                expected = [-sum(max(0., f["request"][s] - f["delivered"][s]) for f in windows) / 2.
                            for s in decision.ids]
                torch.testing.assert_close(tensor(item["measured_negative_shortfall_kw"]), tensor(expected))
            # A forced share has no alternative true PCC observation.
            estimates = [e for e in events if e["phase"] == "counterfactual_estimate"]
            self.assertEqual(len(estimates), len(outcomes))
            first[arm] = (state_digest(model), frames, ctrl)
        self.assertEqual(first["no_cf"][:2], first["ppo"][:2])
        self.assertEqual(first["full"][:2], first["ppo"][:2])
        self.assertEqual(state_digest(self.base), base_digest)

    def test_lagged_counterfactual_changes_actor_not_value_or_budget(self):
        opt = make_optimizer(self.model, .005)
        # Train the conditional auxiliary head from observed outcomes in earlier rollouts.
        for seed in (111, 222):
            ctrl, frames, trace, _ = rollout(self.model, "ppo", seed)
            update_slow(ctrl, frames, trace, 60., opt, epochs=4)
        full, baseline = deepcopy(self.model), deepcopy(self.model)
        receipts = []
        trajectories = []
        for arm, model in (("full", full), ("no_cf", baseline)):
            optimizer = make_optimizer(model, .005)
            optimizer.load_state_dict(deepcopy(opt.state_dict()))
            ctrl, frames, trace, events = rollout(model, arm, 333)
            receipts.append(update_slow(ctrl, frames, trace, 60., optimizer, epochs=4))
            trajectories.append(frames)
            for record in (e for e in events if e["phase"] == "counterfactual_estimate"):
                contrasts = tensor(record["centered_advantages"])
                weights = tensor(record["behavior_probabilities"])
                self.assertAlmostEqual(float(weights @ contrasts), 0., places=5)
                self.assertIn(record["measured_priority"], record["feasible_priorities"])
        self.assertGreater(receipts[0]["contrast_range_max"], 0.)
        self.assertEqual(receipts[0]["optimizer_steps"], receipts[1]["optimizer_steps"])
        self.assertEqual(receipts[0]["metered_choices"], receipts[1]["metered_choices"])
        self.assertEqual(trajectories[0], trajectories[1])
        self.assertNotEqual(state_digest(full.heads["master"].actor), state_digest(baseline.heads["master"].actor))
        self.assertEqual(state_digest(full.heads["master"].critic), state_digest(baseline.heads["master"].critic))
        self.assertEqual(state_digest(full.delivery), state_digest(baseline.delivery))
        self.assertEqual(frozen(full), frozen(baseline))

    def test_counterfactual_score_gradient_matches_enumeration_and_ignores_vetoed(self):
        ctrl, _, _, _ = rollout(self.model, "full")
        r = next(row for row in ctrl.slow_records if int(row.mask.sum()) >= 2)
        head = self.model.heads["master"]
        # Only feasible candidates vary in the expected score calculation.
        r.predicted = torch.zeros_like(r.predicted)
        r.predicted[~r.mask] = 10000.
        r.predicted[r.mask, 0] = torch.arange(int(r.mask.sum())).float() - int(r.mask.sum())
        weight = head.actor.score.layers[0].weight
        grad, = torch.autograd.grad(_actor_terms(r, head, r.old_value, True), weight)
        logp = _distribution(head.actor(r.rows, r.active), r.mask)
        exact = -COUNTERFACTUAL_WEIGHT * (logp[r.mask].exp() @ r.predicted[r.mask].sum(-1))
        expected, = torch.autograd.grad(exact, weight)
        torch.testing.assert_close(grad, expected, atol=1e-6, rtol=1e-5)
        self.assertGreater(float(grad.norm()), .001)
        without, = torch.autograd.grad(_actor_terms(r, head, r.old_value, False), weight)
        self.assertEqual(float(without.norm()), 0.)

    def test_information_ablation_keeps_capacity_and_removes_meter_proxies(self):
        full, _, _, full_events = rollout(self.model, "full")
        partial, _, _, partial_events = rollout(self.model, "no_feedback")
        rule, _, _, rule_events = rollout(self.model, "rule")
        def dispatched(events):
            return [row for row in events if row["phase"] == "dispatch"]
        self.assertEqual(dispatched(rule_events)[0]["inputs"], dispatched(full_events)[0]["inputs"])
        self.assertEqual(dispatched(partial_events)[0]["caps_kw"], dispatched(full_events)[0]["caps_kw"])
        r = full.slow_records[-1]
        clean = without_delivery(r.rows, r.ids, full.reports, 20)
        meter_columns = [0, 1, 2, 10, 11, 12, 14, 15]
        poisoned = r.rows.clone()
        poisoned[:, meter_columns] += 700.
        torch.testing.assert_close(clean, without_delivery(poisoned, r.ids, full.reports, 20), atol=0, rtol=0)
        keep = [i for i in range(23) if i not in meter_columns]
        torch.testing.assert_close(clean[:, keep], r.rows[:, keep], atol=0, rtol=0)
        initial = {s: full.reports[0].data[s] for s in r.ids}
        for i, s in enumerate(r.ids):
            self.assertAlmostEqual(float(clean[i, 0]), initial[s]["p_kw"] / 2000., places=6)
        self.assertTrue(rule.fast_counts)
        self.assertEqual(len(partial.slow_records), len(full.slow_records))

    def test_droop_deadband_does_not_unlock_device_steps_or_subtract_from_demand(self):
        ctrl, _, _, _ = rollout(self.model, "ppo")
        ids = ctrl.slow_records[0].ids
        # Unit slope makes the exact-threshold case unambiguous in binary arithmetic.
        cfg = dict(ctrl.cfg, droop_kw_hz=1., minimum_request_kw=.05)
        def read(demand, settings):
            rows, caps, admitted, _, _ = slow_state(ids, ctrl.reports, 22, 22., demand, settings)
            return admitted, rows[:, 21].tolist(), allocation_choices(caps, admitted)
        for request in (.000318, .05):
            value, feature, (options, mask) = read(request, cfg)
            self.assertEqual(value, 0.)
            self.assertEqual(feature, [0.] * len(ids))
            self.assertEqual(mask, [False] * len(ids) + [True])
            self.assertTrue(all(sum(option) == 0. for option in options))
        value, _, (_, mask) = read(.051, cfg)
        self.assertEqual(value, .051)
        self.assertGreater(sum(mask), 1)
        legacy = dict(ctrl.cfg, droop_kw_hz=1.)
        self.assertEqual(read(.000318, legacy)[0], .000318)

    def test_rule_prefers_firm_delivery_and_fast_rng_is_decision_keyed(self):
        rows = torch.zeros(2, 23)
        caps = [6., 6.]
        choices, mask = allocation_choices(caps, 5.)
        rows[:, 9] = .3
        rows[:, 13] = 1.
        rows[:, 14] = tensor([0., .3])
        rows[:, 15] = tensor([.3, 0.])
        self.assertEqual(_rule(rows, caps, choices, mask)[0], 1)
        self.assertEqual(_rule(rows.flip(0), caps, choices, mask)[0], 0)
        rule, _, _, rule_events = rollout(self.model, "rule")
        learned, _, _, learned_events = rollout(self.model, "ppo", greedy=True)
        def draws(events):
            return {(e["slot"], e["site"], e["role"]): e["uniform"]
                    for e in events if e["phase"] == "policy" and e["role"] != "master"}
        self.assertEqual(draws(rule_events), draws(learned_events))
        self.assertEqual(rule.fast_counts, learned.fast_counts)
        u = keyed_uniform(47, 23, "A", "pv")
        for key in ((48, 23, "A", "pv"), (47, 24, "A", "pv"), (47, 23, "B", "pv"), (47, 23, "A", "battery")):
            self.assertNotEqual(u, keyed_uniform(*key))

    def test_outcome_rejects_misaligned_command_and_stale_policy(self):
        ctrl, frames, trace, _ = rollout(self.model, "ppo")
        corrupt = deepcopy(frames)
        corrupt[3]["request"][SITES[0]] += 1
        with self.assertRaisesRegex(ValueError, "unmatched"):
            _outcomes(ctrl, corrupt, trace, 60.)
        corrupt = deepcopy(frames)
        corrupt[4]["delivered"][SITES[0]] += 1
        with self.assertRaisesRegex(ValueError, "not matched"):
            _outcomes(ctrl, corrupt, trace, 60.)
        with torch.no_grad():
            next(self.model.heads["master"].actor.parameters()).add_(.1)
        with self.assertRaisesRegex(ValueError, "behavior"):
            update_slow(ctrl, frames, trace, 60., make_optimizer(self.model, .001))


if __name__ == "__main__":
    unittest.main()
