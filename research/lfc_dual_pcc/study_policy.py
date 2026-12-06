"""Frozen fast MARL and matched on-policy slow allocation experiments.

The auxiliary critic predicts the immediate negative PCC shortfall of each
feeder, conditional on the allocation priority. Only the executed priority
has a metered target. Alternatives used by the actor are model estimates.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from statistics import mean

import torch
from torch import nn
from torch.nn import functional as F

from .clock_graph import MLP, tensor
from .driver import state_digest
from .unified_marl import UnifiedCoordinator, UnifiedPolicy


ARM_NAMES = ("rule", "ppo", "full", "no_cf", "no_feedback")
DISCOUNT_PER_SECOND = .95
SHORTFALL_WEIGHT = .25
PPO_CLIP = .2
COUNTERFACTUAL_WEIGHT = .5
POWER_SCALE_KW = 10.


def keyed_uniform(seed, slot, site, role):
    """One draw per physical decision, independent of control flow and arm."""
    key = json.dumps([int(seed), int(slot), site, role], separators=(",", ":")).encode()
    bits = int.from_bytes(sha256(key).digest()[:8], "big") >> 11
    return bits / 2**53


def _distribution(logits, mask):
    if not bool(mask.any()) or not bool(logits.isfinite().all()):
        raise ValueError("invalid logits or empty physical action mask")
    return logits.masked_fill(~mask, -torch.inf).log_softmax(dim=0)


def _sample(log_probs, mask, draw):
    # Sum over admissible indices only, including when a conditional PV action
    # is forced. A rounded final cumulative probability cannot select a veto.
    allowed = mask.nonzero().flatten().tolist()
    probabilities = log_probs.exp().tolist()
    cumulative = 0.
    for index in allowed[:-1]:
        cumulative += probabilities[index]
        if draw < cumulative:
            return index
    return allowed[-1]


class DeliveryCritic(nn.Module):
    """For every candidate priority, predict each site's signed delivery utility."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(23, 16), nn.Tanh())
        self.out = MLP(49, 1)
        # Equal finite predictions for all alternative allocations before learning.
        nn.init.zeros_(self.out.layers[-1].weight)
        nn.init.constant_(self.out.layers[-1].bias, -2.)

    def forward(self, rows):
        site = self.encoder(rows)
        n = len(site)
        nominated = torch.cat((site, site.new_zeros(1, site.shape[1])))
        priority = torch.cat((torch.eye(n, device=site.device, dtype=site.dtype), site.new_zeros(1, n)))
        # The final row is the forced proportional allocation without a nominee.
        x = torch.cat((site.expand(n + 1, -1, -1), nominated[:, None].expand(-1, n, -1),
                       site.mean(0).expand(n + 1, n, -1), priority[:, :, None]), dim=2)
        return -F.softplus(self.out(x).squeeze(-1))


class StudyPolicy(nn.Module):
    """Copy a loaded UnifiedPolicy. The supplied checkpoint model is never mutated."""

    def __init__(self, base: UnifiedPolicy, seed: int):
        super().__init__()
        self.heads = deepcopy(base.heads)
        for role in ("battery", "pv"):
            self.heads[role].requires_grad_(False)
        self.heads["master"].requires_grad_(True)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.delivery = DeliveryCritic()


def make_optimizer(model, lr):
    return torch.optim.Adam(
        [*model.heads["master"].parameters(), *model.delivery.parameters()], lr=lr)


def without_delivery(rows, ids, reports, first_slot):
    """Retain timely availability/limits, the issued request, clock and frequency."""
    first = next(m for m in reports if m.sequence == first_slot)
    clean = rows.clone()
    for i, site in enumerate(ids):
        d = first.data[site]
        if d["consumed_command"] is not None or d["consumed_request_kw"] != 0:
            raise ValueError("commissioning reference already under dispatch")
        clean[i, 0] = d["p_kw"] / 2000
        clean[i, 1] = d["q_kvar"] / 500
    # Current delivered, request minus delivered, executed battery and PV power,
    # completed-window mean delivery and positive shortfall.
    clean[:, [2, 10, 11, 12, 14, 15]] = 0.
    return clean


def _rule(rows, caps, choices, mask):
    """Minimize predicted positive shortfall with a one-kW full-delivery prior."""
    performance = []
    for r, cap in zip(rows.tolist(), caps, strict=True):
        requested = max(0., r[9] * POWER_SCALE_KW)
        if requested == 0:
            performance.append((0., cap))
            continue
        delivered = (r[14] if r[13] else r[2]) * POWER_SCALE_KW
        gap = r[15] * POWER_SCALE_KW if r[13] else max(0., requested - delivered)
        missed_fraction = min(requested, max(0., gap)) / (requested + 1.)
        firm = (requested * max(0., delivered) + cap) / (requested + 1.)
        performance.append((missed_fraction, min(cap, firm)))
    scores = []
    for option, admissible in zip(choices, mask, strict=True):
        if not admissible:
            scores.append(None)
            continue
        cost = sum(.5 * (kw * fraction + max(0., kw - firm))
                   for kw, (fraction, firm) in zip(option, performance, strict=True))
        # When delivery is equal, distribute utilization relative to usable headroom.
        loading = sum(kw**2 / cap for kw, cap in zip(option, caps, strict=True) if cap > 0)
        scores.append((cost, loading))
    index = min((i for i, score in enumerate(scores) if score is not None), key=scores.__getitem__)
    return index, scores


@dataclass
class SlowDecision:
    slot: int
    ids: tuple
    rows: torch.Tensor
    active: torch.Tensor
    mask: torch.Tensor
    action: int
    old_logp: torch.Tensor
    old_value: torch.Tensor
    predicted: torch.Tensor


class StudyCoordinator(UnifiedCoordinator):
    """Keep directional DSS protection, graph inputs and command transport common."""

    def __init__(self, model, cfg, arm, episode_seed, *, greedy_master=False):
        if arm not in ARM_NAMES:
            raise ValueError(f"unknown arm {arm!r}")
        super().__init__(model, cfg, greedy=False)
        self.arm, self.episode_seed, self.greedy_master = arm, episode_seed, greedy_master
        self.slow_records = []
        self.fast_counts = Counter()
        self.behavior_digest = state_digest(model)
        self.updated = False

    @torch.no_grad()
    def decide(self, head, args, mask, slot, command, site=None):
        if head not in ("battery", "pv") or site is None:
            raise ValueError("expected a local device decision")
        allowed = torch.as_tensor(mask, dtype=torch.bool)
        logp = _distribution(self.model.heads[head].actor(*args), allowed)
        draw = keyed_uniform(self.episode_seed, slot, site, head)
        action = _sample(logp, allowed, draw)
        self.fast_counts[f"{head}/{site}"] += 1
        self.emit(dict(phase="policy", role=head, site=site, slot=slot, command=command,
                       mask=mask, action=action, log_prob=float(logp[action]), uniform=draw))
        return action

    @torch.no_grad()
    def choose_master(self, ids, rows, caps, choices, mask, slot):
        if self.arm == "no_feedback":
            rows = without_delivery(rows, ids, self.reports, self.cfg["clock"]["first_hold_s"])
        active, allowed = tensor(caps) > 0, torch.as_tensor(mask, dtype=torch.bool)
        if len(choices) != len(mask) or len(ids) + 1 != len(choices):
            raise ValueError("allocation catalog does not match site priorities")
        head = self.model.heads["master"]
        logp = _distribution(head.actor(rows, active), allowed)
        value = head.critic(rows, active).squeeze()
        predicted = self.model.delivery(rows)
        draw = keyed_uniform(self.episode_seed, slot, None, "master")
        detail = {}
        if self.arm == "rule":
            action, detail["rule_scores"] = _rule(rows, caps, choices, mask)
        elif self.greedy_master:
            action = int(logp.argmax())
        else:
            action = _sample(logp, allowed, draw)
        self.slow_records.append(SlowDecision(slot, tuple(ids), rows, active, allowed, action,
                                              logp, value, predicted))
        self.emit(dict(phase="policy", role="master", site=None, slot=slot, command=slot, mask=mask,
                       action=action, log_prob=None if self.arm == "rule" else float(logp[action]),
                       uniform=draw, **detail))
        return action, rows


def _outcomes(ctrl, frames, trace, ref_hz):
    """Join each command to both local PCC holds and their later grid consumers."""
    source = {f["slot"]: f for f in frames}
    consumers = [f for f in frames if f["used_slot"] is not None]
    received = {f["used_slot"]: f for f in consumers}
    reports = {m.sequence: m for m in ctrl.reports}
    commands = {m.sequence: m for m in ctrl.commands}
    if (len(source) != len(frames) or len(received) != len(consumers)
            or [r.slot for r in ctrl.slow_records] != list(ctrl.cfg["window_slots"])):
        raise ValueError("ambiguous physical hold or incomplete slow trajectory")
    outcomes = []
    for r in ctrl.slow_records:
        elapsed, reward = 0., 0.
        local_shortfall = [0.] * len(r.ids)
        cmd = commands[r.slot]
        joined = []
        for k in range(r.slot + 1, r.slot + 1 + ctrl.cfg["slow_s"]):
            f, grid, report = source[k], received[k], reports[k]
            if not (cmd.valid(f["write_s"]) and cmd.data == f["request"]
                    and f["arrival_s"] < grid["write_s"]):
                raise ValueError("unmatched commanded PCC/receiving grid interval")
            dt = f["end_s"] - f["write_s"]
            grid_dt = grid["end_s"] - grid["write_s"]
            errors = [abs(hz - ref_hz) for t, hz in trace if grid["write_s"] < t < grid["end_s"]]
            if dt <= 0 or grid_dt <= 0 or not errors:
                raise ValueError("incomplete command duration or frequency measurement")
            loss = 0.
            for i, site in enumerate(r.ids):
                data = report.data[site]
                kw = f["delivered"][site]
                if (data["consumed_command"] != r.slot or data["consumed_request_kw"] != cmd.data[site]
                        or abs(data["delivered_kw"] - kw) > 1.e-7 or not math.isfinite(kw)):
                    raise ValueError("delivery target not matched to consumed command")
                short = max(0., cmd.data[site] - kw) * dt / POWER_SCALE_KW
                local_shortfall[i] += short
                loss += short
            frequency_cost = mean(errors) * grid_dt / ctrl.cfg["frequency_scale_hz"]
            reward -= DISCOUNT_PER_SECOND**elapsed * (frequency_cost + SHORTFALL_WEIGHT * loss)
            elapsed += dt
            joined.append([k, grid["slot"]])
        if not math.isfinite(reward):
            raise ValueError("nonfinite native window outcome")
        measured = -tensor(local_shortfall) / elapsed
        outcomes.append((elapsed, reward, measured))
        ctrl.emit(dict(phase="slow_outcome", command=r.slot, chosen_priority=r.action, site_ids=r.ids,
                       local_and_grid_slots=joined, elapsed_s=elapsed, reward=reward,
                       measured_negative_shortfall_kw=(measured * POWER_SCALE_KW).tolist()))
    return outcomes


def _relative_delivery(q, probabilities):
    # Subtracting a common reference first gives an exact zero when the initial
    # critic predicts identical deliveries, even with floating-point softmax.
    relative = q - q[0]
    return relative - probabilities @ relative


def _actor_terms(record, head, target, with_counterfactual):
    valid = record.mask
    logp = _distribution(head.actor(record.rows, record.active), valid)
    ratio = (logp[record.action] - record.old_logp[record.action]).exp()
    clipped = ratio.clamp(1 - PPO_CLIP, 1 + PPO_CLIP)
    advantage = target - record.old_value
    actor = -torch.minimum(ratio * advantage, clipped * advantage)
    if with_counterfactual:
        behavior = record.old_logp[valid].exp()
        q = record.predicted[valid].sum(-1)
        # Both Q and behavior probabilities were frozen before the metered result.
        centered = _relative_delivery(q, behavior)
        ratios = (logp[valid] - record.old_logp[valid]).exp()
        clipped = ratios.clamp(1 - PPO_CLIP, 1 + PPO_CLIP)
        gain = torch.minimum(ratios * centered, clipped * centered)
        actor = actor - COUNTERFACTUAL_WEIGHT * (behavior @ gain)
    return actor


def update_slow(ctrl, frames, trace, ref_hz, optimizer, *, epochs=4):
    """One rollout, full-batch PPO epochs. Keep this optimizer across rollouts."""
    model = ctrl.model
    if ctrl.arm == "rule" or ctrl.greedy_master or ctrl.updated or epochs < 1:
        raise ValueError("expected a fresh stochastic learning rollout and positive epoch budget")
    if ctrl.behavior_digest != state_digest(model):
        raise ValueError("behavior checkpoint changed since collection")
    head = model.heads["master"]
    trained = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if trained != {id(p) for p in [*head.parameters(), *model.delivery.parameters()]}:
        raise ValueError("optimizer groups must contain only slow actor, value, and delivery critic")
    outcomes = _outcomes(ctrl, frames, trace, ref_hz)
    returns = [0.] * len(outcomes)
    future = 0.
    for i in reversed(range(len(outcomes))):
        elapsed, reward, _ = outcomes[i]
        future = reward + DISCOUNT_PER_SECOND**elapsed * future
        returns[i] = future
    counterfactual = ctrl.arm in ("full", "no_feedback")
    spreads = []
    for r in ctrl.slow_records:
        valid = r.mask
        q = r.predicted[valid].sum(-1)
        probs = r.old_logp[valid].exp()
        contrasts = _relative_delivery(q, probs)
        spreads.append(float(q.max() - q.min()))
        ctrl.emit(dict(phase="counterfactual_estimate", command=r.slot, enabled=counterfactual,
                       feasible_priorities=valid.nonzero().flatten().tolist(), measured_priority=r.action,
                       predicted_negative_shortfall_kw=(q * POWER_SCALE_KW).tolist(),
                       centered_advantages=contrasts.tolist(), behavior_probabilities=probs.tolist()))
    before = [p.detach().clone() for p in head.actor.parameters()]
    epoch_losses = []
    for _ in range(epochs):
        losses = []
        for r, target, (_, _, measured) in zip(ctrl.slow_records, returns, outcomes, strict=True):
            actor = _actor_terms(r, head, target, counterfactual)
            value = head.critic(r.rows, r.active).squeeze()
            chosen_q = model.delivery(r.rows)[r.action]
            losses.append(actor + .5 * (value - target).square() + F.mse_loss(chosen_q, measured))
        loss = torch.stack(losses).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for module in (head.actor, head.critic, model.delivery):
            nn.utils.clip_grad_norm_(module.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        epoch_losses.append(float(loss.detach()))
    ctrl.updated = True
    delta = math.sqrt(sum(float((p.detach() - old).square().sum())
                          for p, old in zip(head.actor.parameters(), before, strict=True)))
    return dict(optimizer_steps=epochs, slow_decisions=len(returns), fast_samples=sum(ctrl.fast_counts.values()),
                fast_by_role=dict(ctrl.fast_counts), actor_delta_l2=delta, counterfactual=counterfactual,
                nonforced_slow_decisions=sum(int(r.mask.sum()) > 1 for r in ctrl.slow_records),
                contrast_range_max=max(spreads), metered_choices=len(outcomes), epoch_losses=epoch_losses)
