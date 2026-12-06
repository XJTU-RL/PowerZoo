"""Slow PPO with one independently sampled action in a pair of native rollouts.

Both branches advance separate physical engines. Only the realized focal
decision uses the symmetric remaining-return contrast. No action-value model
or additional labels for unexecuted priorities enter the update.
"""
from collections import Counter
from copy import copy, deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from statistics import mean

import torch
from torch import nn

from .clock_graph import Message, tensor
from .driver import state_digest
from .study_policy import (DISCOUNT_PER_SECOND, POWER_SCALE_KW, PPO_CLIP, SHORTFALL_WEIGHT,
                           StudyCoordinator, _distribution, _outcomes, _rule, _sample,
                           keyed_uniform, without_delivery)


class PairedPolicy(nn.Module):
    """Copy the joint checkpoint unchanged. Training seeds control the episode draws."""

    def __init__(self, base, seed):
        super().__init__()
        self.heads = deepcopy(base.heads)
        for role in ("battery", "pv"):
            self.heads[role].requires_grad_(False)
        self.heads["master"].requires_grad_(True)


def make_paired_optimizer(model, lr):
    return torch.optim.Adam(model.heads["master"].parameters(), lr=lr)


@dataclass
class BranchDecision:
    slot: int
    ids: tuple
    rows: torch.Tensor
    active: torch.Tensor
    mask: torch.Tensor
    action: int
    old_logp: torch.Tensor
    old_value: torch.Tensor
    uniform: float
    issued_kw: tuple


class PairedCoordinator(StudyCoordinator):
    """focus_slot is a prechosen earliest time, not a retrospective window index."""

    def __init__(self, model, cfg, arm, episode_seed, *, greedy_master=False, focus_slot=None, branch=0):
        super().__init__(model, cfg, arm, episode_seed, greedy_master=greedy_master)
        if branch not in (0, 1) or (focus_slot is not None and focus_slot not in cfg["window_slots"]):
            raise ValueError("invalid physical branch or earliest slow focus")
        if focus_slot is not None and (greedy_master or arm == "rule"):
            raise ValueError("focal intervention requires stochastic slow behavior")
        self.branch, self.focus_slot, self.realized_focus = branch, focus_slot, None
        self.config_digest = sha256(json.dumps(cfg, allow_nan=False, sort_keys=True).encode()).hexdigest()

    @torch.no_grad()
    def choose_master(self, ids, rows, caps, choices, mask, slot):
        if self.arm == "no_feedback":
            rows = without_delivery(rows, ids, self.reports, self.cfg["clock"]["first_hold_s"])
        active, allowed = tensor(caps) > 0, torch.as_tensor(mask, dtype=torch.bool)
        if len(choices) != len(mask) or len(ids) + 1 != len(choices):
            raise ValueError("allocation catalog and mask disagree")
        head = self.model.heads["master"]
        logp = _distribution(head.actor(rows, active), allowed)
        value = head.critic(rows, active).squeeze()
        # A stopping time using only the pre-action offer set and current droop
        # demand. A forced action or two equal draws is never selectively retried.
        demand_kw = float(rows[0, -2]) * POWER_SCALE_KW
        if (self.realized_focus is None and self.focus_slot is not None and slot >= self.focus_slot
                and sum(mask) >= 2 and demand_kw >= 1.):
            self.realized_focus = slot
        independent = self.branch == 1 and self.realized_focus == slot
        stream = "master-independent" if independent else "master"
        draw = keyed_uniform(self.episode_seed, slot, None, stream)
        extra = {}
        if self.arm == "rule":
            action, extra["rule_scores"] = _rule(rows, caps, choices, mask)
        elif self.greedy_master:
            action = int(logp.argmax())
        else:
            action = _sample(logp, allowed, draw)
        self.slow_records.append(BranchDecision(slot, tuple(ids), rows, active, allowed,
                                                action, logp, value, draw, tuple(choices[action])))
        self.emit(dict(phase="policy", role="master", site=None, slot=slot, command=slot, mask=mask,
                       action=action, log_prob=None if self.arm == "rule" else float(logp[action]),
                       uniform=draw, independent_focal_draw=independent, **extra))
        return action, rows


def pack_branch(ctrl):
    """Pure Python values for exchange between independent simulator processes."""
    if ctrl.updated:
        raise ValueError("cannot serialize an already consumed behavior pair")
    records = [dict(slot=r.slot, ids=list(r.ids), rows=r.rows.tolist(), active=r.active.tolist(),
                    mask=r.mask.tolist(), action=r.action, uniform=r.uniform, issued_kw=list(r.issued_kw),
                    legal_logp=r.old_logp[r.mask].tolist(), old_value=float(r.old_value))
               for r in ctrl.slow_records]
    return dict(version=1, arm=ctrl.arm, seed=ctrl.episode_seed, branch=ctrl.branch,
                greedy_master=ctrl.greedy_master, earliest_focus=ctrl.focus_slot,
                realized_focus=ctrl.realized_focus, behavior=ctrl.behavior_digest, config=ctrl.config_digest,
                case=deepcopy(getattr(ctrl, "case", None)), records=records, fast_counts=dict(ctrl.fast_counts),
                commands=[asdict(m) for m in ctrl.commands], reports=[asdict(m) for m in ctrl.reports])


def unpack_branch(model, cfg, tape):
    """Restore the behavior inputs and meters onto the same parent optimizer model."""
    if tape["version"] != 1:
        raise ValueError("unknown native branch tape")
    ctrl = PairedCoordinator(model, cfg, tape["arm"], tape["seed"], branch=tape["branch"],
                             greedy_master=tape["greedy_master"], focus_slot=tape["earliest_focus"])
    if ctrl.behavior_digest != tape["behavior"] or ctrl.config_digest != tape["config"]:
        raise ValueError("branch checkpoint or case configuration mismatch")
    ctrl.case = deepcopy(tape["case"])
    ctrl.realized_focus = tape["realized_focus"]
    ctrl.fast_counts = Counter(tape["fast_counts"])
    ctrl.commands = [Message(**row) for row in tape["commands"]]
    ctrl.reports = [Message(**row) for row in tape["reports"]]
    for r in tape["records"]:
        mask = torch.as_tensor(r["mask"], dtype=torch.bool)
        logp = torch.full(mask.shape, -torch.inf)
        logp[mask] = tensor(r["legal_logp"])
        ctrl.slow_records.append(BranchDecision(r["slot"], tuple(r["ids"]), tensor(r["rows"]),
                                                torch.as_tensor(r["active"], dtype=torch.bool), mask,
                                                r["action"], logp, tensor(r["old_value"]), r["uniform"],
                                                tuple(r["issued_kw"])))
    return ctrl


def _remaining_returns(ctrl, frames, trace, ref):
    # The two worker-owned raw streams may already be closed. Preserve learning
    # targets and their actual source/receiving slots in the parent pair receipt.
    records = []
    reader = copy(ctrl)
    reader.emit = records.append
    outcomes = _outcomes(reader, frames, trace, ref)
    last_local, last_grid = records[-1]["local_and_grid_slots"][-1]
    by_slot = {f["slot"]: f for f in frames}
    tail_frequency, tail_shortfall = 0., 0.
    horizon = float(ctrl.cfg["clock"]["stop_s"])
    eps = ctrl.cfg["clock"]["timestamp_epsilon_s"]
    if not trace or trace[-1][0] < horizon - eps or frames[-1]["end_s"] < horizon - eps:
        raise ValueError("truncated native release horizon")
    for f in frames:
        right = min(f["end_s"], horizon)
        dt = right - f["write_s"]
        if dt <= 0:
            continue
        if f["slot"] > last_grid:
            errors = [abs(hz - ref) for t, hz in trace
                      if f["write_s"] < t and (t < right or (right == horizon and abs(t - right) <= eps))]
            if not errors:
                raise ValueError("missing native release frequency")
            delay = f["write_s"] - by_slot[last_grid]["end_s"]
            tail_frequency += DISCOUNT_PER_SECOND**delay * dt * mean(errors) / ctrl.cfg["frequency_scale_hz"]
        if f["slot"] > last_local:
            delay = f["write_s"] - by_slot[last_local]["end_s"]
            missed = sum(max(0., kw - f["delivered"][s]) for s, kw in f["request"].items())
            tail_shortfall += DISCOUNT_PER_SECOND**delay * dt * missed / POWER_SCALE_KW
    future = -tail_frequency - SHORTFALL_WEIGHT * tail_shortfall
    tail = dict(frequency_cost=tail_frequency, scaled_positive_shortfall=tail_shortfall, reward=future)
    if not math.isfinite(future):
        raise ValueError("nonfinite post-service native return")
    returns = [0.] * len(outcomes)
    for i in reversed(range(len(outcomes))):
        elapsed, reward, _ = outcomes[i]
        future = reward + DISCOUNT_PER_SECOND**elapsed * future
        returns[i] = future
        records[i]["return_to_go"] = future
    return returns, dict(windows=records, post_service=tail)


def _validate_decisions(ctrl):
    expected = ctrl.cfg["window_slots"]
    commands = {m.sequence: m for m in ctrl.commands}
    if ([r.slot for r in ctrl.slow_records] != list(expected) or len(ctrl.commands) != len(expected)
            or set(commands) != set(expected)):
        raise ValueError("incomplete slow branch")
    stopped = None
    head = ctrl.model.heads["master"]
    with torch.no_grad():
        for r in ctrl.slow_records:
            if (stopped is None and ctrl.focus_slot is not None and r.slot >= ctrl.focus_slot
                    and int(r.mask.sum()) >= 2 and float(r.rows[0, -2]) * POWER_SCALE_KW >= 1.):
                stopped = r.slot
            key = "master-independent" if stopped == r.slot and ctrl.branch == 1 else "master"
            uniform = keyed_uniform(ctrl.episode_seed, r.slot, None, key)
            logp = _distribution(head.actor(r.rows, r.active), r.mask)
            if commands[r.slot].data != dict(zip(r.ids, r.issued_kw, strict=True)):
                raise ValueError("sampled action does not match the issued physical allocations")
            if (uniform != r.uniform or r.action != _sample(logp, r.mask, uniform)
                    or not torch.allclose(logp, r.old_logp, rtol=1e-6, atol=1e-6)
                    or not torch.allclose(head.critic(r.rows, r.active).squeeze(), r.old_value,
                                          rtol=1e-6, atol=1e-6)):
                raise ValueError("stored action or likelihood differs from frozen behavior")
    if stopped != ctrl.realized_focus:
        raise ValueError("branch did not use the preregistered causal focus")


def _validate_pair(a, fa, ta, ra, b, fb, tb, rb):
    if (a.model is not b.model or a.arm != b.arm or a.arm == "rule" or a.branch != 0 or b.branch != 1
            or a.greedy_master or b.greedy_master or a.updated or b.updated or a.episode_seed != b.episode_seed
            or a.behavior_digest != b.behavior_digest or a.behavior_digest != state_digest(a.model)
            or a.focus_slot != b.focus_slot or a.realized_focus != b.realized_focus
            or a.config_digest != b.config_digest or getattr(a, "case", None) != getattr(b, "case", None)):
        raise ValueError("incompatible paired behavior, case or branch")
    for ctrl in (a, b):
        _validate_decisions(ctrl)
    if ra != rb or [p[0] for p in ta] != [p[0] for p in tb]:
        raise ValueError("different native reference or frequency sample clock")
    clocks = ("slot", "write_s", "end_s", "arrival_s", "used_slot", "received_s", "event_kw")
    if (len(fa) != len(fb) or any(any(x.get(k) != y.get(k) for k in clocks)
                                 for x, y in zip(fa, fb, strict=True))):
        raise ValueError("mismatched exogenous event or exchange clock")
    focus = a.realized_focus
    index = next((i for i, r in enumerate(a.slow_records) if r.slot == focus), None)
    focused = [ctrl.slow_records[index] for ctrl in (a, b)] if index is not None else []
    actions = [r.action for r in focused]
    different = bool(actions and actions[0] != actions[1])
    # Both fast controllers still consume the previous command at the focal
    # slow tick. Changed requests can first affect a local hold at focus + 1.
    prefix = [n for n, f in enumerate(fa) if not different or f["slot"] <= focus]
    if not prefix or any(fa[n] != fb[n] for n in prefix):
        raise ValueError("physical prefix or same-action native trajectory differs")
    end = fa[prefix[-1]]["end_s"]
    if any(x[1] != y[1] for x, y in zip(ta, tb, strict=True) if not different or x[0] <= end):
        raise ValueError("native frequency prefix or same-action outcome differs")
    for x, y in zip(a.slow_records, b.slow_records, strict=True):
        if different and x.slot > focus:
            break
        if (x.ids != y.ids or not torch.equal(x.rows, y.rows) or not torch.equal(x.mask, y.mask)
                or not torch.equal(x.active, y.active) or not torch.equal(x.old_logp, y.old_logp)
                or not torch.equal(x.old_value, y.old_value) or (x.slot != focus and x.action != y.action)):
            raise ValueError("different slow observation, support, distribution or pre-focus action")
    if a.fast_counts != b.fast_counts:
        raise ValueError("different numbers of device/feeder decisions")
    return index, dict(earliest_focus=a.focus_slot, realized_focus=focus, focus_actions=actions,
                       focus_actions_differ=different, prefix_holds=len(prefix),
                       focus_requests_kw=[dict(zip(r.ids, r.issued_kw, strict=True)) for r in focused],
                       same_outcome_verified=not different)


def _clipped_term(head, r, advantage):
    current = _distribution(head.actor(r.rows, r.active), r.mask)
    ratio = (current[r.action] - r.old_logp[r.action]).exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(1 - PPO_CLIP, 1 + PPO_CLIP) * advantage)


def _norm(tensors):
    return math.sqrt(sum(float(t.detach().double().square().sum()) for t in tensors))


def update_paired(ctrl_a, frames_a, trace_a, ref_a, ctrl_b, frames_b, trace_b, ref_b, optimizer, *, epochs=4):
    """Average both branches and all slow decisions at a single behavior snapshot."""
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("positive integer paired PPO epoch budget required")
    a, b = ctrl_a, ctrl_b
    index, pair = _validate_pair(a, frames_a, trace_a, ref_a, b, frames_b, trace_b, ref_b)
    head = a.model.heads["master"]
    trained = {id(p) for group in optimizer.param_groups for p in group["params"]}
    if trained != {id(p) for p in head.parameters()}:
        raise ValueError("paired optimizer must contain exactly the slow actor and value")
    ga, ma = _remaining_returns(a, frames_a, trace_a, ref_a)
    gb, mb = _remaining_returns(b, frames_b, trace_b, ref_b)
    enabled = a.arm in ("full", "no_feedback")
    difference = ga[index] - gb[index] if index is not None else 0.
    pair["focus_return_to_go"] = [ga[index], gb[index]] if index is not None else []
    pair["focus_return_difference"] = difference
    pair["branch_outcomes"] = [ma, mb]
    pair["paired_score_gradient_l2"] = 0.
    if pair["same_outcome_verified"] and ga != gb:
        raise ValueError("equal sampled priority produced unequal remaining return")
    gradients = list(head.actor.parameters())
    if index is not None:
        # Exact focal contribution at the behavior parameters, before clipping,
        # shared optimizer state or other decision-time gradients can obscure it.
        loss = (_clipped_term(head, a.slow_records[index], difference)
                + _clipped_term(head, b.slow_records[index], -difference)) / 2
        pair["paired_score_gradient_l2"] = _norm(torch.autograd.grad(loss, gradients))
    before = [p.detach().clone() for p in gradients]
    gradient_norms, losses = [], []
    for _ in range(epochs):
        terms = []
        for ctrl, returns, focal_advantage in ((a, ga, difference), (b, gb, -difference)):
            for i, (r, target) in enumerate(zip(ctrl.slow_records, returns, strict=True)):
                adv = focal_advantage if enabled and i == index else target - r.old_value
                actor = _clipped_term(head, r, adv)
                value = head.critic(r.rows, r.active).squeeze()
                terms.append(actor + .5 * (value - target).square())
        loss = torch.stack(terms).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(gradients, 5., error_if_nonfinite=True)
        nn.utils.clip_grad_norm_(head.critic.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        gradient_norms.append(float(grad))
        losses.append(float(loss.detach()))
    a.updated = b.updated = True
    delta = _norm([p.detach() - p0 for p, p0 in zip(gradients, before, strict=True)])
    counts = a.fast_counts + b.fast_counts
    all_records = a.slow_records + b.slow_records
    return dict(optimizer_steps=epochs, slow_decisions=len(all_records), fast_samples=sum(counts.values()),
                fast_by_role=dict(counts), nonforced_slow_decisions=sum(int(r.mask.sum()) > 1 for r in all_records),
                actor_delta_l2=delta, actor_gradient_l2=gradient_norms[0], epoch_actor_gradient_l2=gradient_norms,
                epoch_losses=losses, paired_credit_enabled=enabled, pair=pair)
