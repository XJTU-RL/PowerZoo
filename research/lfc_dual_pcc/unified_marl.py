"""Variable-cardinality slow dispatch and shared, masked battery/PV graph PPO."""
from dataclasses import asdict
import math
from statistics import mean

import torch
from torch import nn

from .clock_graph import (Coordinator, GraphReadout, Message, MLP, PolicyValue,
                          latest, offer, report_features, tensor, timing)


def completed_window(reports, now, holds):
    """Latest complete command window whose individual meters have arrived."""
    windows = {}
    for msg in reports:
        if not msg.sampled <= msg.arrival < now:
            continue
        commands = {row["consumed_command"] for row in msg.data.values()}
        if len(commands) != 1:
            raise ValueError("inconsistent command in telemetry")
        command = commands.pop()
        if command is not None:
            windows.setdefault(command, {})[msg.sequence] = msg
    for command in sorted(windows, reverse=True):
        slots = range(command + 1, command + holds + 1)
        if all(k in windows[command] for k in slots):
            return [windows[command][k] for k in slots]
    return []


def slow_state(ids, reports, slot, now, error, cfg):
    msg = latest(reports, now)
    if msg is None or msg.sequence != slot - 2 or set(msg.data) != set(ids):
        raise ValueError("missing causal feeder telemetry")
    history = completed_window(reports, now, cfg["slow_s"])
    demand = min(cfg["max_request_kw"], max(0., cfg["droop_kw_hz"] * error))
    minimum = cfg.get("minimum_request_kw", 0.)
    if not math.isfinite(minimum) or minimum < 0:
        raise ValueError("minimum_request_kw must be finite and nonnegative")
    if demand <= minimum:
        demand = 0.
    rows, caps = [], []
    for site in ids:
        d = msg.data[site]
        samples = [m.data[site] for m in history]
        kw = mean(s["delivered_kw"] for s in samples) if samples else 0.
        short = mean(max(0., s["consumed_request_kw"] - s["delivered_kw"])
                     for s in samples) if samples else 0.
        cap = min(d["available_kw"], max(0., d["delivered_kw"]) + d["ramp_kw_s"] * cfg["fast_s"])
        if not math.isfinite(cap) or cap < 0:
            raise ValueError("invalid reported upward capability")
        caps.append(cap if d["enabled"] else 0.)
        rows.append([*report_features(d), d["consumed_request_kw"] / 10,
                     (d["consumed_request_kw"] - d["delivered_kw"]) / 10,
                     sum(d["battery_kw"]) / 10, d["pv_kw"] / 10,
                     bool(samples), kw / 10, short / 10, now - history[-1].sampled if samples else 0.,
                     *timing(msg, now), demand / 10, error / cfg["frequency_scale_hz"]])
    return tensor(rows), caps, demand, msg.sequence, [m.sequence for m in history]


def allocation_choices(caps, demand):
    """One executable allocation per favored feeder, plus a forced-action sentinel.

    Start at proportional headroom and move halfway toward filling the selected
    site's feasible maximum. Withdraw that increment pro rata from other sites.
    With slack and >=2 positive caps each choice has a unique selected-site gain.
    """
    if not all(math.isfinite(c) and c >= 0 for c in [demand, *caps]):
        raise ValueError("nonnegative finite demand and capability required")
    capacity = sum(caps)
    total = min(demand, capacity)
    base = [c * (total / capacity) if capacity else 0. for c in caps]
    active = [c > 0 for c in caps]
    flexible = 0 < total < capacity and sum(active) >= 2
    mask = [flexible and a for a in active] + [not flexible]
    choices = []
    for i, c in enumerate(caps):
        if not mask[i]:
            choices.append(base)
            continue
        gain = .5 * (min(total, c) - base[i])
        others = sum(base[j] for j in range(len(caps)) if j != i)
        choices.append([v + gain if j == i else v * (1. - gain / others)
                        for j, v in enumerate(base)])
    return choices + [base], mask


class FeederScores(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = MLP(23, 1)

    def forward(self, rows, active):
        scores = self.score(rows).squeeze(-1)
        return torch.cat((scores, scores.new_zeros(1)))


class FleetValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = MLP(23, 16)
        self.value = MLP(17, 1)

    def forward(self, rows, active):
        count = active.sum()
        pooled = (self.embed(rows) * active[:, None]).sum(0) / count.clamp_min(1)
        return self.value(torch.cat((pooled, count.log1p().reshape(1))))


class UnifiedPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleDict({
            "master": PolicyValue(FeederScores(), FleetValue()),
            "battery": PolicyValue(GraphReadout(3), GraphReadout(1)),
            "pv": PolicyValue(GraphReadout(2), GraphReadout(1)),
        })


class UnifiedCoordinator(Coordinator):
    """Native runtime adapter. IDs route commands, measurements and PPO streams."""
    def decide(self, head, args, mask, slot, command, site=None):
        idx, record = self.model.heads[head].decision(args, mask, self.greedy)
        record["head"] = head
        self.records.append(dict(role=head, site=site, slot=slot, command=command,
                                 trajectory=head if site is None else f"{head}/{site}", outputs=record))
        self.emit(dict(phase="policy", role=head, site=site, slot=slot, command=command,
                       mask=mask, action=idx, log_prob=float(record["old_logp"])))
        return idx

    def choose_master(self, ids, rows, caps, choices, mask, slot):
        """Return the chosen priority and the slow observations actually used."""
        idx = self.decide("master", (rows, tensor(caps) > 0), mask, slot, slot)
        return idx, rows

    def dispatch(self, slot, now, freq_time, error, plants):
        if not freq_time < now:
            raise ValueError("frequency sample must precede decision")
        ids = sorted(plants)  # Stable mapping of random draws and ties to physical IDs.
        slots = self.cfg["window_slots"]
        if slot in slots:
            rows, caps, demand, report, history = slow_state(ids, self.reports, slot, now, error, self.cfg)
            choices, mask = allocation_choices(caps, demand)
            idx, rows = self.choose_master(ids, rows, caps, choices, mask, slot)
            cmd = Message(slot, now, now + self.cfg["clock"]["report_latency_s"],
                          slot + 1., slot + 1. + self.cfg["slow_s"], dict(zip(ids, choices[idx])))
            self.commands.append(cmd)
            self.emit(dict(phase="dispatch", **asdict(cmd), ids=ids, caps_kw=caps, demand_kw=demand,
                           favored=ids[idx] if idx < len(ids) else None, report=report,
                           completed_slots=history, frequency_sample_s=freq_time, inputs=rows.tolist()))
        cmd = latest(self.commands, now)
        if slots[0] < slot <= slots[-1] + self.cfg["slow_s"]:
            expected = max(k for k in slots if k < slot)
            if cmd is None or cmd.sequence != expected:
                raise ValueError("missing effective command")
        if cmd is None:
            return dict.fromkeys(ids, 0.), dict.fromkeys(ids, 0)

        table = self.cfg["actions_battery_pv_kw"]
        actions = {}
        for site in ids:
            p, graph, target = plants[site], self.graphs[site], cmd.data[site]
            x = graph.features(p, target)
            ctx = tensor([target / 10., error / self.cfg["frequency_scale_hz"], *timing(cmd, now)])
            feasible = {tuple(pair) for pair, result in zip(table, p.candidates(), strict=True)
                        if not result["veto"] and (target > 0 or sum(pair) == 0)}
            feasible = {(b, v) for b, v in feasible
                        if (graph.pools[0] or b == 0) and (graph.pools[1] or v == 0)}
            if not feasible:
                raise ValueError(f"{site} at slot {slot}: no physically admissible action for live devices")
            battery = (0, 4, 8)
            mask = [any(b == kw for b, _ in feasible) for kw in battery]
            b = battery[self.decide("battery", (x, graph.adj, graph.pools[0], ctx), mask,
                                    slot, cmd.sequence, site)]
            pv = (0, 2)
            mask = [(b, kw) in feasible for kw in pv]
            v = pv[self.decide("pv", (x, graph.adj, graph.pools[1], ctx), mask, slot, cmd.sequence, site)]
            actions[site] = table.index([b, v])
        return cmd.data.copy(), actions

    def receive(self, frame, plants):
        used = latest(self.commands, frame["write_s"])
        data = {}
        for site, p in plants.items():
            actual = frame["actual"][site]
            target = used.data[site] if used else 0.
            if (target != frame["request"][site] or actual["action"] != frame["actions"][site]
                    or actual["pcc"] != frame["pcc"][site] or actual["veto"]):
                raise ValueError("meter, action or effective command mismatch")
            data[site] = dict(**offer(p, self.cfg["fast_s"]), consumed_request_kw=target,
                              consumed_command=used.sequence if used else None,
                              enabled=self.cfg.get("feeder_enabled", {}).get(site, True),
                              action=actual["action"], battery_kw=list(actual["battery_kw"]),
                              pv_kw=actual["pv_kw"], soc=list(actual["soc_after"]))
        now = frame["end_s"]
        msg = Message(frame["slot"], now, frame["arrival_s"], now, now + 3., data)
        self.reports.append(msg)
        self.emit(dict(phase="telemetry", **asdict(msg)))
