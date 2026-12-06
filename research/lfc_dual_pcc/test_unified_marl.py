"""Small deterministic mechanism tests. The plant below is a metered surrogate."""
import json
from pathlib import Path
import unittest

import torch
from torch.distributions import Categorical

from .clock_graph import Message, tensor, update
from .unified_marl import UnifiedCoordinator, UnifiedPolicy, allocation_choices, slow_state


class MeteredPlant:
    def __init__(self, site, number, cfg):
        self.site, self.number, self.cfg = site, number, cfg
        self.base = [110. + 31 * number, 4. + number]
        self.storage = dict(reserve=.1, kwh=1., eta=1.)
        self.level = .8 - number / 10
        self.last = self.execute(0)

    def soc(self):
        return [self.level]

    def delivery(self, action):
        b, v = self.cfg["actions_battery_pv_kw"][action]
        return (.95 - .08 * self.number) * (b + v)

    def candidates(self):
        table = self.cfg["actions_battery_pv_kw"]
        return [dict(pcc=[self.base[0] - self.delivery(i), self.base[1]],
                     veto=["ramp"] if self.number % 2 and sum(pair) > 8 else [])
                for i, pair in enumerate(table)]

    def execute(self, action):
        row = self.candidates()[action]
        assert not row["veto"]
        b, v = self.cfg["actions_battery_pv_kw"][action]
        self.level -= b / 3600
        self.last = dict(**row, battery_kw=[b], pv_kw=v + 4., action=action,
                         soc_after=self.soc(), delivered_kw=self.base[0] - row["pcc"][0])
        return self.last


class SurrogateGraph:
    def __init__(self, plant):
        n = 3 + plant.number
        self.adj = torch.stack([torch.eye(n).roll(i, 0) for i in (1, 2, -1)])
        self.pools = [[0], [n - 1]]

    def features(self, plant, target):
        n = self.adj.shape[-1]
        x = torch.arange(n * 18, dtype=torch.float32).reshape(n, 18) / (n * 18)
        x[:, 10] = plant.last["pcc"][0] / 200
        x[0, 13] = plant.level
        x[:, -1] = target / 10
        return x


SITES = ("tx-54", "island-7", "east-19", "spur-2")


def fixture(model, ids, greedy=False):
    cfg = json.loads(Path(__file__).with_name("case_a.json").read_bytes())
    cfg.update(window_slots=[22, 24, 26, 28], ramp_up={s: 10 for s in ids},
               feeder_enabled={s: s != "east-19" for s in ids})
    plants = {s: MeteredPlant(s, SITES.index(s), cfg) for s in ids}
    ctrl = UnifiedCoordinator(model, cfg, greedy)
    ctrl.graphs = {s: SurrogateGraph(p) for s, p in plants.items()}
    events = []
    ctrl.emit = events.append
    return ctrl, plants, events


def meter(slot, request, actions, plants):
    actual = {s: p.execute(actions[s]) for s, p in plants.items()}
    return dict(slot=slot, write_s=float(slot), end_s=slot + 1., arrival_s=slot + 1.1,
                request=request, actions=actions, actual=actual, used_slot=slot - 2 if slot >= 22 else None,
                pcc={s: row["pcc"] for s, row in actual.items()},
                delivered={s: row["delivered_kw"] for s, row in actual.items()})


def rollout(model, ids):
    torch.manual_seed(106)
    ctrl, plants, events = fixture(model, ids)
    frames, trace = [], []
    error = .00007
    for slot in range(20, 34):
        req, actions = ctrl.dispatch(slot, float(slot), slot - .2, error, plants)
        frame = meter(slot, req, actions, plants)
        ctrl.receive(frame, plants)
        frames.append(frame)
        # A completed PCC hold drives a later grid interval.
        delivery = sum(frames[-3]["delivered"].values()) if len(frames) >= 3 else 0.
        error = (7.5 - .15 * delivery) / ctrl.cfg["droop_kw_hz"]
        trace.append((slot + .5, 60. - error))
    return ctrl, frames, trace, events


class UnifiedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(976)
        self.model = UnifiedPolicy()

    def test_one_weight_set_and_physical_permutations(self):
        ctrl, frames, trace, _ = rollout(self.model, SITES[:2])
        update(self.model, ctrl.returns(frames, trace, 60.), .003)
        for n in (2, 3, 4):
            ids = SITES[:n]
            a, frames, _, _ = rollout(self.model, ids)
            b, permuted, _, _ = rollout(self.model, ids[1:] + ids[:1])
            for left, right in zip(frames, permuted, strict=True):
                for site in ids:
                    for field in ("request", "actions", "actual", "delivered", "pcc"):
                        self.assertEqual(left[field][site], right[field][site])
            for x, y in zip(a.reports, b.reports, strict=True):
                self.assertEqual(x, y)
            # Bypass canonical RNG ordering and also permute input tensors themselves.
            rev = ids[::-1]
            def decisions(order, history):
                rows, caps, demand, _, past = slow_state(order, history, 28, 28., .00006, a.cfg)
                self.assertEqual(past, [25, 26])
                active = tensor(caps) > 0
                head = self.model.heads["master"]
                logits = head.actor(rows, active)
                choices, mask = allocation_choices(caps, demand)
                probs = Categorical(logits=logits.masked_fill(~torch.tensor(mask), -torch.inf)).probs
                return dict(zip(order, probs[:-1].tolist())), head.critic(rows, active), {
                    s: dict(zip(order, choices[i])) for i, s in enumerate(order)}
            one = decisions(ids, a.reports)
            two = decisions(rev, list(reversed(b.reports)))
            torch.testing.assert_close(one[1], two[1])
            for site in ids:
                self.assertAlmostEqual(one[0][site], two[0][site], places=6)
                for other in ids:
                    self.assertAlmostEqual(one[2][site][other], two[2][site][other])
            if n >= 3:
                self.assertEqual(one[0]["east-19"], 0.)
                self.assertTrue(all(f["request"]["east-19"] == 0 for f in frames))

    def test_action_probability_and_physical_learning_signal(self):
        caps = [2., 8., 0., 5.]
        choices, mask = allocation_choices(caps, 7.)
        self.assertEqual(mask, [True, True, False, True, False])
        for c in choices:
            self.assertAlmostEqual(sum(c), 7.)
            self.assertTrue(all(0 <= v <= cap for v, cap in zip(c, caps)))
        # Enumerate the actual executable outcomes. Common offsets cancel in the
        # softmax, but a relative change shifts expected physical delivery at site 0.
        z = tensor([.2, -.3, 0., .4, 0.]).requires_grad_()
        def expected(logits):
            dist = Categorical(logits=logits.masked_fill(~torch.tensor(mask), -torch.inf))
            return (dist.probs * tensor([c[0] for c in choices])).sum()
        grad, = torch.autograd.grad(expected(z), z)
        self.assertGreater(float(grad[0]), .05)
        self.assertAlmostEqual(float(grad.sum()), 0., places=6)
        self.assertAlmostEqual(float((expected(z) - expected(z + 3.)).detach()), 0., places=6)
        eps = tensor([.001, 0., 0., 0., 0.])
        self.assertAlmostEqual(float(((expected(z + eps) - expected(z - eps)) / .002).detach()),
                               float(grad[0]), places=3)
        for caps, demand in (([0., 0.], 8.), ([1., 2.], 9.), ([5., 0.], 3.), ([2., 3.], 0.)):
            choices, mask = allocation_choices(caps, demand)
            self.assertEqual(mask, [False, False, True])
            self.assertAlmostEqual(sum(choices[-1]), min(sum(caps), demand))

    def test_arrival_and_completed_history(self):
        ctrl, _, _, _ = rollout(self.model, SITES[:3])
        args = (28, 28., .00006, ctrl.cfg)
        arrived = [m for m in ctrl.reports if m.arrival < 28]
        clean = slow_state(SITES[:3], arrived, *args)
        self.assertEqual(clean[-2:], (26, [25, 26]))
        # Corrupt every byte of a coincident-arrival report. It cannot be read.
        poison = Message(27, 27.9, 28., 27.9, 32., {"unknown": {}})
        guarded = slow_state(SITES[:3], [poison, *ctrl.reports], *args)
        torch.testing.assert_close(clean[0], guarded[0], atol=0, rtol=0)
        self.assertEqual(clean[1:], guarded[1:])

    def set_target_sensitive_fast_heads(self):
        # Set a controlled target-sensitive graph head for this wiring negative control.
        with torch.no_grad():
            for role in ("battery", "pv"):
                for p in self.model.heads[role].parameters():
                    p.zero_()
            head = self.model.heads["battery"].actor.out.layers
            head[0].weight[0, 32] = 1.
            head[2].weight[2, 0] = 1.
            head[2].bias[0] = .35

    def test_priority_and_metered_reward_share_the_same_score_gradient(self):
        self.set_target_sensitive_fast_heads()
        ids = SITES[:2]
        base, _, _, _ = rollout(self.model, ids)
        rows, caps, demand, _, _ = slow_state(ids, base.reports, 22, 22., 6. / 110000., base.cfg)
        self.assertTrue(all(c > demand for c in caps))
        choices, mask = allocation_choices(caps, demand)
        head = self.model.heads["master"].actor
        logits = head(rows, tensor(caps) > 0)
        dist = Categorical(logits=logits.masked_fill(~torch.tensor(mask), -torch.inf))
        rewards = []
        for i, site in enumerate(ids):
            ctrl, plants, _ = fixture(self.model, ids, greedy=True)
            targets = dict(zip(ids, choices[i]))
            ctrl.commands.append(Message(22, 22., 22.1, 23., 25., targets))
            req, act = ctrl.dispatch(23, 23., 22.8, .00006, plants)
            frame = meter(23, req, act, plants)
            ctrl.receive(frame, plants)
            self.assertGreater(frame["delivered"][site], 6.)
            rewards.append(sum(frame["delivered"].values()))
        self.assertGreater(abs(rewards[0] - rewards[1]), .5)
        # Enumerate both executable actions. At the behavior weights the PPO
        # ratio is one. Pairing each action independently with the same reward
        # distribution makes its expected score gradient vanish.
        probs = dist.probs[:len(ids)]
        observed = tensor(rewards)
        weight = head.score.layers[0].weight
        exact, = torch.autograd.grad(probs @ observed, weight, retain_graph=True)
        ratio = (dist.logits[:len(ids)] - dist.logits[:len(ids)].detach()).exp()
        ppo, = torch.autograd.grad(probs.detach() @ (ratio * observed), weight, retain_graph=True)
        independent, = torch.autograd.grad(probs.detach() @ (ratio * (probs.detach() @ observed)), weight)
        torch.testing.assert_close(ppo, exact, atol=1.e-6, rtol=1.e-4)
        self.assertGreater(exact.norm().item(), .001)
        self.assertLess(independent.norm().item(), 1.e-5)

    def test_swapped_commands_change_device_actions_and_are_detected(self):
        self.set_target_sensitive_fast_heads()
        ids = SITES[:2]
        def run(targets):
            ctrl, plants, _ = fixture(self.model, ids, greedy=True)
            ctrl.commands.append(Message(22, 22., 22.1, 23., 25., dict(zip(ids, targets))))
            req, act = ctrl.dispatch(23, 23., 22.8, .00006, plants)
            return ctrl, plants, meter(23, req, act, plants)
        correct, _, a = run([1., 8.])
        wrong, plants, b = run([8., 1.])
        self.assertEqual(sum(a["request"].values()), sum(b["request"].values()))
        for site in ids:
            self.assertNotEqual(a["actions"][site], b["actions"][site])
            self.assertGreater(abs(a["delivered"][site] - b["delivered"][site]), 6.)
        wrong.commands = correct.commands
        with self.assertRaisesRegex(ValueError, "effective command mismatch"):
            wrong.receive(b, plants)

    def test_joint_on_policy_update(self):
        ctrl, frames, trace, _ = rollout(self.model, SITES)
        groups = ctrl.returns(frames, trace, 60.)
        self.assertEqual(len(groups["master"]), 4)
        self.assertTrue(all(len(v) == 8 for k, v in groups.items() if k != "master"))
        for samples in groups.values():
            for _, _, _, r in samples:
                logits = self.model.heads[r["head"]].actor(*r["args"])
                dist = Categorical(logits=logits.masked_fill(~r["mask"], -torch.inf))
                torch.testing.assert_close(dist.log_prob(r["action"]), r["old_logp"])
        result = update(self.model, groups, .003)
        for key in ("master.actor.score.layers.0.weight", "battery.actor.message.weight", "pv.actor.message.weight"):
            name = "heads." + key
            self.assertGreater(result["gradients"][name], 0.)
            self.assertGreater(result["deltas"][name], 1e-6)


if __name__ == "__main__":
    unittest.main()
