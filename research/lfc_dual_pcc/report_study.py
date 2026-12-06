"""Audit the registered native study and write its paired results or an evidence-gap report."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from statistics import fmean
import tempfile
from types import SimpleNamespace

from .study_design import DESIGN, read_design, scenario
from .study_metrics import score_episode


SOURCE_GIT = "8147cd9d3dcb67069e27a5f04a999141ff140535"
DESIGN_SHA256 = "bdf2a1939d8abb8cdd4f73e8181176d2d6567d32c4a8b929f8fa30d0e8a14815"
QUIET_SHA256 = "2cdf4cd79d045dccefe0f997892f82aa5ca5d170798120851c817d802b008b5a"
QUIET_RAW_SHA256 = "6ea6192da1e834ea98cfaed268e360a50b965169501562eecb767161ecbda8ce"
PULSE_SHA256 = "925b1e2da7610d1dac20cb77c841d34a7fe5b652751b30a11c8ea0367e52087b"
PULSE_RAW_SHA256 = "5b221cab220ea09473447af5d1cfe68f62cce280871769a1f5d83903baad50de"
PANELS = ("primary", "replication")
REFERENCES = ("rule", "ppo", "no_feedback")
METRICS = ("unserved_wh", "net_unserved_wh", "unallocated_wh", "requested_wh", "droop_demand_wh", "net_droop_shortfall_wh",
           "reference_hz", "nadir_hz", "nadir_drop_hz", "restricted_recovery_s", "restricted_recovery_after_release_s",
           "iae_hz_s", "voltage_violation_s", "thermal_violation_s", "under_delivery_observed")
EPS = 1e-7


class EvidenceError(ValueError):
    """The available artifacts fail an evidence check."""


def require(test, message):
    if not test:
        raise EvidenceError(message)


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for buf in iter(lambda: fp.read(1048576), b""):
            h.update(buf)
    return h.hexdigest()


def digest_data(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def one(groups, key):
    rows = groups.get(key, [])
    require(len(rows) == 1, f"{key} record count {len(rows)}")
    return rows[0]


def phase_groups(path):
    opener = gzip.open if path.suffix == ".gz" else open
    grouped = defaultdict(list)
    with opener(path, "rt", encoding="utf-8") as stream:
        last = None
        for n, line in enumerate(stream):
            row = json.loads(line)
            last = row["phase"]
            if n == 0:
                require(last == "manifest", "manifest must be first")
            grouped[last].append(row)
        require(last == "complete" and "failed" not in grouped, "raw episode did not complete")
    one(grouped, "manifest")
    one(grouped, "complete")
    return grouped


def sensor_means(groups, frames, sites):
    """Recompute the acquisition code's interior terminal 0.2 s sample means."""
    sensors = {r["port"]: r for r in groups["physical_native"]}
    stored = {r["port"]: r["means"] for r in groups["sensor_means"]}
    require(len(sensors) == len(groups["physical_native"]) == len(groups["sensor_means"])
            and set(sensors) == set(stored) == set(sites), "native meter census")
    result = {}
    for site in sites:
        axes = []
        for key in ("p_kw", "q_kvar"):
            samples = sensors[site][key]
            times = [t for t, _ in samples]
            require(bool(samples) and all(math.isfinite(x) for pair in samples for x in pair)
                    and all(abs(t - i / 60) <= EPS for i, t in enumerate(times)),
                    f"invalid 60 Hz native {site}/{key} sensor clock")
            series = []
            for h in frames:
                end = h["end_s"]
                # Match _tail: exclude hold boundaries and allow one 60-Hz sample before the nominal tail.
                i = bisect_left(times, end - .2 - (1 / 60 + EPS))
                j = bisect_left(times, end - EPS)
                require(j - i >= 2 and times[i] > h["write_s"] + EPS
                        and end - times[j - 1] <= 1 / 60 + EPS,
                        f"short native sensor window {site}/{key}/{h['slot']}")
                series.append(math.fsum(x[1] for x in samples[i:j]) / (j - i))
            axes.append(series)
        result[site] = list(map(list, zip(*axes)))
        require(result[site] == stored[site], f"tail mean differs from saved meter at {site}")
    return result


def quiet_reference(path, design):
    raw = path.with_suffix(".jsonl")
    require(digest_file(path) == QUIET_SHA256 and digest_file(raw) == QUIET_RAW_SHA256,
            "pinned neutral meter file SHA-256 differs")
    report = json.loads(path.read_bytes())
    groups = phase_groups(raw)
    require(report["mode"] == "quiet" and report["raw_sha256"] == QUIET_RAW_SHA256
            and report["identity"]["reference"] == design["reference_sha256"], "quiet measurement identity")
    frames, saved = groups["hold"], report["holds"]
    require(len(frames) == len(saved) == 24, "quiet hold coverage")
    for f, h in zip(frames, saved):
        require({k: f[k] for k in h} == h and f["event_kw"] == 0 and not any(f["actions"].values()),
                "quiet baseline has an unverified hold or nonzero input")
    require(sensor_means(groups, frames, design["sites"]) == report["sensors"], "quiet native sensors")
    return report


def calibration_reference(path, quiet, design):
    import numpy as np
    from .run_three_feeder import commission

    raw = path.with_suffix(".jsonl")
    require(digest_file(path) == PULSE_SHA256 and digest_file(raw) == PULSE_RAW_SHA256, "commissioning pulse SHA-256")
    pulse = json.loads(path.read_bytes())
    groups = phase_groups(raw)
    frames, sites = groups["hold"], design["sites"]
    require(pulse["mode"] == "pulse" and pulse["raw_sha256"] == PULSE_RAW_SHA256
            and pulse["identity"] == quiet["identity"] and len(frames) == len(pulse["holds"]) == 24
            and all({k: f[k] for k in h} == h for f, h in zip(frames, pulse["holds"])), "commissioning pulse identity or holds")
    require(sensor_means(groups, frames, sites) == pulse["sensors"], "commissioning native P/Q meters")
    monitored = commission(quiet, pulse)
    require(monitored == pulse["commission"] and {(r["source"], r["quantity"]) for r in monitored}
            == {(s, axis) for s in sites for axis in ("DER-P", "port-Q")}, "isolated port commissioning witnesses")
    vectors = [np.array([[x for s in sites for x in r["delta"][s][key]] for r in monitored], dtype=float)
               for key in ("expected_kw_kvar", "measured_kw_kvar")]
    commands, observations = vectors
    require(commands.shape == (6, 6) and np.linalg.matrix_rank(commands) == 6, "commissioning pulse rank")
    matrix = np.linalg.solve(commands, observations)
    return dict(sites=list(sites), matrix=matrix.tolist(), condition=float(np.linalg.cond(commands)),
                commissioning_inputs=commands.tolist(), commissioning_measurements=observations.tolist(),
                pulse_sha256=PULSE_SHA256, raw_pulse_sha256=PULSE_RAW_SHA256)


def compare_sensors(frames, means, quiet, case, tolerance, calibration):
    import numpy as np

    sites = calibration["sites"]
    require(set(sites) == set(means), "transfer calibration port inventory")
    expected_commands = np.asarray([[f["target"][s][axis] - null["target"][s][axis]
                                    for s in sites for axis in range(2)]
                                   for f, null in zip(frames, quiet["holds"], strict=True)])
    routed = (expected_commands @ np.asarray(calibration["matrix"])).reshape(len(frames), len(sites), 2)
    residuals = {}
    for j, s in enumerate(sites):
        axis_means = means[s]
        maximum = [0., 0.]
        calibrated_max = [0., 0.]
        exceeds = [0, 0]
        onset = {}
        for i, (f, null) in enumerate(zip(frames, quiet["holds"], strict=True)):
            require(f["slot"] == null["slot"] and abs(f["write_s"] - null["write_s"]) <= EPS
                    and abs(f["end_s"] - null["end_s"]) <= EPS, "unpaired quiet sensor intervals")
            for axis in range(2):
                observed = axis_means[i][axis] - quiet["sensors"][s][i][axis]
                expected = f["target"][s][axis] - null["target"][s][axis]
                discrepancy = abs(observed - expected)
                maximum[axis] = max(maximum[axis], discrepancy)
                err = abs(observed - routed[i, j, axis])
                require(err <= tolerance, f"commissioned physical meter mismatch at {s}, slot {f['slot']}, "
                        f"{('P', 'Q')[axis]} residual {err:.6g} exceeds {tolerance:g}")
                calibrated_max[axis] = max(calibrated_max[axis], float(err))
                exceeds[axis] += int(discrepancy > tolerance)
                if f["slot"] == case["event"]["start"]:
                    unit = ("kw", "kvar")[axis]
                    onset[f"onset_measured_{unit}"], onset[f"onset_command_{unit}"] = observed, expected
            if f["slot"] == case["event"]["start"] and s == case["disturbance_site"]:
                impact = axis_means[i][0] - quiet["sensors"][s][i][0]
                require(impact >= .65 * case["event"]["kw"], f"load step not detected at its declared port {s}")
        residuals[s] = dict(**onset, max_p_error_kw=maximum[0], max_q_error_kvar=maximum[1],
                            calibrated_max_p_error_kw=calibrated_max[0], calibrated_max_q_error_kvar=calibrated_max[1],
                            p_above_commission_tolerance=exceeds[0], q_above_commission_tolerance=exceeds[1])
    return residuals


def load_fast_graphs(reference_path, ieee37, design):
    from .heterogeneous_feeders import PINS37
    from .phase_graph import PhaseGraph
    from .three_ports import ObservedReference, ROOT, ThreePorts, configuration, native

    require(digest_file(reference_path) == design["reference_sha256"] and digest_file(ieee37) == PINS37["ieee37.dss"],
            "graph reference or IEEE37 circuit SHA-256")
    cfg = configuration()
    reference = ObservedReference.read_report(reference_path.read_bytes())
    plants = ThreePorts(ieee37)
    result = {}
    with tempfile.TemporaryDirectory() as scratch, ExitStack() as stack:
        deck = native.archived_deck(ROOT, Path(scratch))
        for s in cfg["sites"]:
            plant = stack.enter_context(plants.plant(deck, reference, cfg, s))
            result[s] = (PhaseGraph(plant), dict(plant.pv))
    return result


def ranges(values):
    spans = []
    for i in values:
        if spans and spans[-1][1] == i - 1:
            spans[-1][1] = i
        else:
            spans.append([i, i])
    return ", ".join(str(a) if a == b else f"{a}–{b}" for a, b in spans)


def number_cases(design, split):
    if split == "train":
        return design["train_episodes"]
    return len(design["sites"]) ** 2 * len(design["test_panels_kw"][split])


def inventory(root, design):
    gaps, present, expected = {}, 0, 0
    for split in ("train", *PANELS):
        arms = design["learning_arms" if split == "train" else "evaluation_arms"]
        for arm in arms:
            for seed in design["seed_ids"]:
                group = f"{split}/{arm}/{seed}"
                folder = root / group
                count = number_cases(design, split)
                names = (("receipt.json", "branch-a.jsonl.gz", "branch-b.jsonl.gz", "update.json", "policy.pt")
                         if split == "train" else ("receipt.json", "native.jsonl.gz"))
                missing = [i for i in range(count) if not all((folder / f"{i:04d}" / f).is_file() for f in names)]
                notices = []
                if missing:
                    notices.append(f"缺少完整回合 {ranges(missing)}")
                if not (folder / "complete.json").is_file():
                    notices.append("缺少完成收据 complete.json")
                if notices:
                    gaps[group] = "，".join(notices)
                present += count - len(missing)
                expected += count
    training_updates = len(design["learning_arms"]) * len(design["seed_ids"]) * design["train_episodes"]
    return dict(expected_units=expected, expected_native_trajectories=expected + training_updates,
                present_file_sets=present, gaps=gaps)


def replay_fast_decision(ctrl, row, args, size, regenerated):
    site, slot, role = row["site"], row["slot"], row["role"]
    require(len(row["mask"]) == size and all(isinstance(x, bool) for x in row["mask"]), "native fast conditional support")
    chosen = ctrl.decide(role, args, row["mask"], slot, row["command"], site)
    actual_logp = regenerated[-1]["log_prob"]
    require(row["action"] == chosen and row["log_prob"] <= 0 and math.isfinite(row["log_prob"])
            and math.isclose(actual_logp, row["log_prob"], rel_tol=1e-6, abs_tol=1e-6),
            f"frozen fast action or likelihood at {site}/{slot}/{role}")


def verify_policy(groups, cfg, case, model, arm, branch, fast_graphs):
    """Reload slow decisions and match each common fast draw to its native device action."""
    from .clock_graph import Message, tensor, timing
    from .paired_policy import PairedCoordinator
    from .study_policy import keyed_uniform
    from .unified_marl import allocation_choices, slow_state

    seed = case["episode_seed"]
    holds = {h["slot"]: h for h in groups["hold"]}
    keys = ("sequence", "sampled", "arrival", "effective", "expiry", "data")
    reports = [Message(**{k: r[k] for k in keys}) for r in groups["telemetry"]]
    dispatch = {d["sequence"]: d for d in groups["dispatch"]}
    require([r.sequence for r in reports] == list(holds), "incomplete ordered telemetry")
    actions = {}
    for p in groups["policy"]:
        role, slot, site = p["role"], p["slot"], p["site"]
        key = (slot, site, role)
        require(key not in actions, f"duplicate physical decision {key}")
        if role in ("battery", "pv"):
            require(p["uniform"] == keyed_uniform(seed, slot, site, role), f"wrong physical draw {key}")
        action = p["action"]
        require(0 <= action < len(p["mask"]) and p["mask"][action], "executed a masked policy action")
        actions[key] = p
    window = cfg["window_slots"]
    ids = sorted(cfg["sites"])
    require({s: g.summary for s, (g, _) in fast_graphs.items()} == one(groups, "graphs")["graphs"],
            "reconstructed electrical graph, device pools or native adjacency digest differs")
    expected = {(c, None, "master") for c in window}
    expected.update((slot, s, role) for c in window for slot in range(c + 1, c + cfg["slow_s"] + 1)
                    for s in ids for role in ("battery", "pv"))
    require(set(actions) == expected and len(dispatch) == len(window), "native policy sample coverage")
    fref = one(groups, "native_frequency")["reference_hz"]
    ctrl = PairedCoordinator(model, cfg, arm, seed, greedy_master=case["split"] != "train",
                             focus_slot=case.get("earliest_focus_slot"), branch=branch)
    ctrl.case = case
    regenerated = []
    ctrl.emit = regenerated.append
    fast_draws = []
    for c in window:
        d, h = dispatch[c], holds[c]
        p = actions[c, None, "master"]
        ctrl.reports = [r for r in reports if r.sequence < c]
        err = fref - h["frequency"][1]
        rows, caps, demand, packet, history = slow_state(ids, ctrl.reports, c, h["write_s"], err, cfg)
        choices, mask = allocation_choices(caps, demand)
        idx, used = ctrl.choose_master(ids, rows, caps, choices, mask, c)
        rep = regenerated[-1]
        require(d["ids"] == ids and used.tolist() == d["inputs"] and caps == d["caps_kw"]
                and packet == d["report"] and history == d["completed_slots"] and p["mask"] == mask,
                "deployment input, delivery masking or admissible priority differs")
        require(p["action"] == idx and p["command"] == c and d["data"] == dict(zip(ids, choices[idx]))
                and p["uniform"] == rep["uniform"] and p["independent_focal_draw"] == rep["independent_focal_draw"],
                "loaded policy cannot reproduce observed priority, focal draw and allocation")
        if arm == "rule":
            require(digest_data(rep["rule_scores"]) == digest_data(p["rule_scores"]) and p["log_prob"] is None,
                    "same-information rule scores")
        else:
            require(math.isclose(rep["log_prob"], p["log_prob"], abs_tol=1e-6, rel_tol=1e-6),
                    "stored slow behavior log probability")
        command = Message(**{k: d[k] for k in keys})
        for slot in range(c + 1, c + cfg["slow_s"] + 1):
            hold, prior = holds[slot], holds[slot - 1]
            error = fref - hold["frequency"][1]
            for site in ids:
                b, v = (actions[slot, site, role] for role in ("battery", "pv"))
                require(c == b["command"] == v["command"]
                        and cfg["actions_battery_pv_kw"][holds[slot]["actions"][site]]
                        == [(0, 4, 8)[b["action"]], (0, 2)[v["action"]]], "device decision-to-DSS action")
                graph, pv = fast_graphs[site]
                actual = prior["actual"][site]
                observation = SimpleNamespace(last=actual, soc=lambda: actual["soc_after"], pv=pv)
                target = command.data[site]
                features = graph.features(observation, target)
                ctx = tensor([target / 10., error / cfg["frequency_scale_hz"], *timing(command, hold["write_s"])])
                for pool, q, size in zip(graph.pools, (b, v), (3, 2), strict=True):
                    replay_fast_decision(ctrl, q, (features, graph.adj, pool, ctx), size, regenerated)
                fast_draws.extend([[slot, site, q["role"], q["uniform"]] for q in (b, v)])
    ctrl.commands = [Message(**{k: dispatch[c][k] for k in keys}) for c in window]
    ctrl.reports = reports
    require(ctrl.fast_counts == Counter(f"{r}/{s}" for _, s, r, _ in fast_draws), "frozen physical decisions count")
    return digest_data(fast_draws), ctrl


@dataclass
class Episode:
    metrics: dict
    compact_holds: list
    frequency: list
    sensor_means: dict
    draw_digest: str
    initial_digest: str
    residuals: dict
    raw_sha256: str
    before: str
    after: str


def audit_branch(folder, name, branch, identity, cfg, model, heads, before, quiet, receipt, fast_graphs, calibration):
    from .driver import state_digest

    raw = folder / name
    require(receipt["raw_hashes"][name] == digest_file(raw), "raw SHA-256")
    g = phase_groups(raw)
    manifest, end = one(g, "manifest"), one(g, "complete")
    require(manifest["identity"] == identity and manifest["config"] == cfg and manifest["branch"] == branch
            and manifest["model_before"] == receipt["model_before"] == before == end["model_after"] == state_digest(model)
            and manifest["frozen"] == receipt["frozen"] == heads and not g.get("optimizer"),
            "configuration, frozen native behavior or policy lineage")
    case, training = identity["case"], identity["case"]["split"] == "train"
    f = one(g, "native_frequency")
    frames = g["hold"]
    m = score_episode(frames, f["samples"], f["reference_hz"], case["event"], cfg, dispatches=g["dispatch"])
    saved_metrics = receipt["metrics"][branch] if training else receipt["metrics"]
    require(m == end["metrics"] == saved_metrics and m["constraint_coverage_complete"] and m["dispatch_verified"],
            "recalculated physical metrics or constraint coverage differs")
    require(len(frames) == 24 and len(f["samples"]) >= 221, "incomplete native horizon")
    for h in frames:
        if case["limit_start"] <= h["slot"] < case["limit_stop"]:
            require(all(abs(kw) <= cfg["gates"]["power_abs_kw"] for kw in h["actual"][case["limited_site"]]["battery_kw"]),
                    "storage did not observe its registered unavailability")
    draws, ctrl = verify_policy(g, cfg, case, model, identity["arm"], branch, fast_graphs)
    census = one(g, "graphs")["graphs"]
    require(set(census) == set(cfg["sites"]), "physical graph census")
    initial = digest_data([census, frames[0]["actual"], frames[0]["target"], frames[0]["frequency"], f["reference_hz"]])
    means = sensor_means(g, frames, cfg["sites"])
    residuals = compare_sensors(frames, means, quiet, case, cfg["gates"]["sensor_increment_abs_kw_kvar"], calibration)
    compact = [{k: h[k] for k in ("slot", "used_slot", "write_s", "end_s", "request", "delivered")} for h in frames]
    ep = Episode(m, compact, f["samples"], means, draws, initial, residuals, receipt["raw_hashes"][name], before, end["model_after"])
    physics = dict(frames=frames, trace=f["samples"], ref=f["reference_hz"], sensors=means, policies=g["policy"])
    return ep, ctrl, physics


def check_tree(actual, expected, path="update"):
    """Compare serialized updates. Allow small CPU linear-algebra differences on derived floats."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), f"{path} fields")
        for k in expected:
            check_tree(actual[k], expected[k], f"{path}/{k}")
    elif isinstance(expected, (list, tuple)):
        require(len(actual) == len(expected), f"{path} length")
        for i, (a, b) in enumerate(zip(actual, expected)):
            check_tree(a, b, f"{path}/{i}")
    elif isinstance(expected, float):
        require(math.isclose(actual, expected, rel_tol=2e-5, abs_tol=2e-6), f"{path} numerical difference")
    else:
        require(actual == expected, f"{path} value differs")


def audit_unit(folder, identity, cfg, model, optimizer, heads, before, quiet, design, fast_graphs, calibration):
    from .driver import state_digest
    from .paired_policy import update_paired
    from .run_study import check_physical_pair

    receipt = json.loads((folder / "receipt.json").read_bytes())
    train = identity["case"]["split"] == "train"
    names = ["branch-a.jsonl.gz", "branch-b.jsonl.gz"] if train else ["native.jsonl.gz"]
    require(receipt["identity"] == identity and set(receipt["raw_hashes"]) == set(names), "receipt identity or raw inventory")
    parts = [audit_branch(folder, name, b, identity, cfg, model, heads, before, quiet, receipt, fast_graphs, calibration)
             for b, name in enumerate(names)]
    if not train:
        require(receipt["update"] is None and receipt["pair"] is None and receipt["update_sha256"] is None
                and receipt["checkpoint_sha256"] is None and receipt["model_after"] == before, "held-out update")
        return [parts[0][0]], receipt
    episodes, ctrls, physics = zip(*parts)
    a, b = ctrls
    left, right = physics
    require(a.realized_focus == b.realized_focus and episodes[0].initial_digest == episodes[1].initial_digest
            and episodes[0].draw_digest == episodes[1].draw_digest, "focal state or fast common randomness mismatch")
    pair = check_physical_pair(left, right, a.realized_focus)
    path = folder / "update.json"
    require(digest_file(path) == receipt["update_sha256"], "paired update file SHA-256")
    saved = json.loads(path.read_bytes())
    require(saved["identity"] == identity and saved["pair"] == pair == receipt["pair"]
            and receipt["update"] == saved["update"], "physical intervention or learning receipt mismatch")
    # Rebuild returns and the optimizer step from the two raw branches and the previous saved Adam state.
    records = []
    for number, ctrl in enumerate(ctrls):
        ctrl.emit = lambda record, n=number: records.append(dict(branch=n, **record))
    actor_before = {name: value.detach().clone() for name, value in model.heads["master"].actor.named_parameters()}
    model.train()
    reproduced = update_paired(a, left["frames"], left["trace"], left["ref"],
                               b, right["frames"], right["trace"], right["ref"], optimizer, epochs=design["epochs"])
    validation = confirm_checkpoint(folder, model, optimizer, receipt, identity, design, heads, actor_before)
    # The native actor path length includes the shared logit offset. Measure it directly from both checkpoints.
    reproduced["actor_delta_l2"] = validation["native_actor_delta_l2"]
    check_tree(reproduced, saved["update"])
    check_tree(records, saved["rows"], "learning_records")
    require(state_digest(model) == receipt["model_after"], "reload of stored paired update")
    model.eval()
    return list(episodes), dict(receipt, checkpoint_replay=validation)


def confirm_checkpoint(folder, model, optimizer, receipt, identity, design, heads, actor_before):
    import torch
    from .driver import state_digest

    ckpt = folder / "policy.pt"
    require(digest_file(ckpt) == receipt["checkpoint_sha256"], "checkpoint file SHA-256")
    state = torch.load(ckpt, weights_only=True, map_location="cpu")
    require(state["identity"] == identity and state["frozen"] == heads and state["model_before"] == receipt["model_before"],
            "checkpoint ancestry")
    u = receipt["update"]
    epochs = design["epochs"]
    require(u["optimizer_steps"] == epochs == len(u["epoch_losses"]) and all(map(math.isfinite, u["epoch_losses"]))
            and u["slow_decisions"] == 16 and u["fast_samples"] == 192
            and u["fast_by_role"] == {f"{r}/{s}": 32 for r in heads for s in design["sites"]}
            and u["paired_credit_enabled"] == (identity["arm"] != "ppo"), "paired training budget or ablation")
    modeled = optimizer.state_dict()
    opt = state["optimizer"]
    params = [k for group in opt["param_groups"] for k in group["params"]]
    n = len(list(model.heads["master"].parameters()))
    steps = epochs * (identity["case"]["index"] + 1)
    require(len(params) == len(set(params)) == n and set(opt["state"]) == set(modeled["state"]) == set(params)
            and all(group["lr"] == design["lr"] for group in opt["param_groups"])
            and all(float(opt["state"][k]["step"]) == steps for k in params), "per-parameter Adam step counts or parameter scope")
    require(len(opt["param_groups"]) == len(modeled["param_groups"]) == 1, "slow Adam parameter group count")
    group, replay = opt["param_groups"][0], modeled["param_groups"][0]
    keys = ("params", "lr", "betas", "eps", "weight_decay", "amsgrad", "maximize",
            "foreach", "capturable", "differentiable", "fused")
    require(all(group[k] == replay[k] for k in keys) and not group.get("decoupled_weight_decay"), "Adam configuration")
    native_weights = state["weights"]
    actor_prefix = "heads.master.actor."
    actor_delta = math.sqrt(math.fsum(float((native_weights[actor_prefix + name] - before).double().square().sum())
                                      for name, before in actor_before.items()))
    require(math.isclose(u["actor_delta_l2"], actor_delta, rel_tol=1e-11, abs_tol=1e-12),
            "native actor path length differs from input and output weights")
    # The final scalar bias is common to every selectable feeder. The zero sentinel is legal only by itself.
    # The masked softmax cancels this scalar exactly, but CPU reduction noise in its zero gradient enters Adam.
    offset = "score.layers.2.bias"
    local = model.state_dict()
    require(set(local) == set(native_weights) and native_weights[actor_prefix + offset].numel() == 1, "checkpoint tensors")
    difference = abs(float(native_weights[actor_prefix + offset].item() - local[actor_prefix + offset].item()))
    b1, b2 = group["betas"]
    q = b1 * b1 / b2
    # Cauchy-Schwarz on the first- and second-moment weights bounds any single Adam coordinate's travel.
    limit = group["lr"] * sum((1 - b1) / (1 - b1**t) * math.sqrt((1 - b2**t) / (1 - b2) * (1 - q**t) / (1 - q))
                              for t in range(steps - epochs + 1, steps + 1))
    actual_offset = abs(float(native_weights[actor_prefix + offset].item() - actor_before[offset].item()))
    require(actual_offset <= limit + 1e-7, "shared score offset exceeds the Adam step bound")
    effective_difference = 0.
    for name, tensor in local.items():
        if name != actor_prefix + offset:
            err = float((native_weights[name] - tensor).abs().max())
            effective_difference = max(effective_difference, err)
            require(torch.allclose(tensor, native_weights[name], rtol=2e-5, atol=2e-6),
                    f"replayed checkpoint weight {name} differs by {err:g}")
    for key in params:
        for field in ("exp_avg", "exp_avg_sq"):
            require(torch.allclose(modeled["state"][key][field], opt["state"][key][field], rtol=2e-5, atol=2e-6),
                    f"replayed Adam {key}/{field}")
    # Start the next audit from the bit-exact recorded predecessor on either CPU architecture.
    model.load_state_dict(state["weights"], strict=True)
    optimizer.load_state_dict(opt)
    require(state_digest(model) == state["model_digest"] == receipt["model_after"]
            and {r: state_digest(model.heads[r]) for r in heads} == heads, "updated state or frozen tensor digest")
    return dict(native_actor_delta_l2=actor_delta, common_score_offset_difference=difference,
                max_effective_weight_difference=effective_difference)


def collection_signature(folder, common, split, count, frozen, final):
    doc = json.loads((folder / "complete.json").read_bytes())
    require(doc == dict(**common, split=split, episodes=count, frozen=frozen, final_training_checkpoint=final),
            f"collection completion identity at {folder}")


def collect(root, design, source_git, weights, quiet, fast_graphs, calibration):
    import torch
    from .driver import setup, state_digest
    from .heterogeneous_feeders import PINS37
    from .paired_policy import PairedPolicy, make_paired_optimizer
    from .three_ports import configuration
    from .unified_marl import UnifiedPolicy

    require(digest_file(weights) == design["joint_checkpoint_sha256"], "joint checkpoint SHA-256")
    base = UnifiedPolicy()
    joint = torch.load(weights, map_location="cpu", weights_only=True)
    base.load_state_dict(joint["weights"], strict=True)
    require(state_digest(base) == joint["digest"], "joint state digest")
    heads = {k: state_digest(base.heads[k]) for k in ("battery", "pv")}
    design_sha = digest_file(DESIGN)
    evaluations, training, index = {}, [], hashlib.sha256()
    train_signatures = {}
    for seed in design["seed_ids"]:
        setup(seed)
        for arm in design["evaluation_arms"]:
            model = PairedPolicy(base, seed).eval()
            opt = None if arm == "rule" else make_paired_optimizer(model, design["lr"])
            digest = state_digest(model)
            previous = design["joint_checkpoint_sha256"]
            common = dict(source_git=source_git, design_sha256=design_sha,
                          weights_sha256=previous, reference_sha256=design["reference_sha256"],
                          ieee37_sha256=PINS37["ieee37.dss"], seed=seed, arm=arm)
            final_training = None
            for split in (("train", *PANELS) if arm != "rule" else PANELS):
                count, folder = number_cases(design, split), root / split / arm / str(seed)
                initial = digest
                total_delta = nonforced = nonzero_contrasts = changed_focus = train_gaps = 0
                max_effective_error = max_offset_difference = 0.
                for i in range(count):
                    episode_folder = folder / f"{i:04d}"
                    case = scenario(design, split, i, seed)
                    identity = dict(**common, parent_sha256=previous, case=case)
                    cfg = configuration()
                    cfg.update(disturbance_site=case["disturbance_site"], minimum_request_kw=design["minimum_request_kw"])
                    try:
                        eps, receipt = audit_unit(episode_folder, identity, cfg, model, opt, heads, digest, quiet,
                                                  design, fast_graphs, calibration)
                        index.update(digest_data([identity, receipt["raw_hashes"], receipt["checkpoint_sha256"]]).encode())
                        if split == "train":
                            pairing = (eps[0].draw_digest, eps[0].initial_digest)
                            key = (seed, i)
                            require(train_signatures.setdefault(key, pairing) == pairing,
                                    "initial physical state or common fast draws differ across training arms")
                            total_delta += receipt["update"]["actor_delta_l2"]
                            nonforced += receipt["update"]["nonforced_slow_decisions"]
                            paired = receipt["update"]["pair"]
                            changed_focus += int(paired["focus_actions_differ"])
                            nonzero_contrasts += int(paired["focus_actions_differ"] and paired["paired_score_gradient_l2"] > 0)
                            train_gaps += sum(int(ep.metrics["under_delivery_observed"]) for ep in eps)
                            replay = receipt["checkpoint_replay"]
                            max_effective_error = max(max_effective_error, replay["max_effective_weight_difference"])
                            max_offset_difference = max(max_offset_difference, replay["common_score_offset_difference"])
                            previous, digest = receipt["checkpoint_sha256"], receipt["model_after"]
                        else:
                            evaluations[split, seed, i, arm] = eps[0]
                    except (KeyError, IndexError, OSError, RuntimeError, TypeError, ValueError) as exc:
                        raise EvidenceError(f"{episode_folder.relative_to(root)}: {exc}") from exc
                if split == "train":
                    require(nonforced > 0 and total_delta > 0 and digest != initial, f"no deployed actor update for {arm}/{seed}")
                    final_training = previous
                    training.append(dict(arm=arm, seed=seed, updates=count, native_episodes=2 * count, slow_decisions=16 * count,
                                         optimizer_steps=design["epochs"] * count, nonforced_decisions=nonforced,
                                         actor_l2_path_length=total_delta, changed_focal_priorities=changed_focus,
                                         paired_credit_enabled=arm != "ppo", nonzero_paired_score_gradients=nonzero_contrasts,
                                         applied_nonzero_paired_updates=nonzero_contrasts if arm != "ppo" else 0,
                                         max_effective_weight_replay_error=max_effective_error,
                                         max_common_score_offset_difference=max_offset_difference,
                                         underdelivery_episodes=train_gaps, initial_model_digest=initial,
                                         final_model_digest=digest, final_checkpoint_sha256=previous))
                collection_signature(folder, common, split, count, heads, final_training)
    return evaluations, training, heads, index.hexdigest()


def pair_result(full, base, panel, seed, index, reference, case):
    require(full.draw_digest == base.draw_digest and full.initial_digest == base.initial_digest,
            "fast random stream or initial physical state differs across a held-out pair")
    af, bf = full.compact_holds, base.compact_holds
    require(all(a["slot"] == b["slot"] and a["used_slot"] == b["used_slot"]
                and abs(a["write_s"] - b["write_s"]) <= EPS and abs(a["end_s"] - b["end_s"]) <= EPS
                for a, b in zip(af, bf, strict=True)), "paired physical hold times")
    for name in ("event_write_s", "event_release_s", "horizon_s"):
        require(abs(full.metrics[name] - base.metrics[name]) <= EPS, "paired event boundaries")
    versions = list(zip(full.frequency, base.frequency, strict=True))
    require(all(abs(a[0] - b[0]) <= EPS for a, b in versions), "paired native frequency sample times")
    start, end = full.metrics["event_write_s"], full.metrics["horizon_s"]
    hz_delta = [(a[0], abs(a[1] - b[1])) for a, b in versions if start < a[0] <= end + EPS]
    sites = full.metrics["per_feeder"]
    witnesses = [(a, b) for a, b in zip(af, bf) if start - EPS <= a["write_s"] < end]
    changed = next((a for a, b in witnesses
                    if any(abs(a["request"][s] - b["request"][s]) > 1e-8 for s in sites)), None)
    receive = next((a["write_s"] for a in af if changed and a["used_slot"] == changed["slot"]), None)
    require(changed is None or receive is not None, "reassigned local hold has no later grid consumer")
    max_pcc = {s: max(abs(a["delivered"][s] - b["delivered"][s]) for a, b in witnesses) for s in sites}
    if receive is None:
        require(max(max_pcc.values()) <= .005 and max(v for _, v in hz_delta) <= 1e-8,
                "physical trajectories differ despite identical allocations and paired fast draws")
    else:
        require(all(delta <= 1e-8 for t, delta in hz_delta if t <= receive + EPS),
                "frequency difference precedes the earliest possible physical effect")
    means = {}
    for s in sites:
        a, b = full.sensor_means[s], base.sensor_means[s]
        observed = [(x, y) for h, x, y in zip(af, a, b, strict=True) if start - EPS <= h["write_s"] < end]
        means[s] = [max(abs(x[j] - y[j]) for x, y in observed) for j in range(2)]
    delf = max(v for _, v in hz_delta)
    row = dict(panel=panel, seed=seed, case_index=index, reference_arm=reference,
               load_kw=case["event"]["kw"], disturbance_site=case["disturbance_site"],
               limited_site=case["limited_site"], limit_start=case["limit_start"], limit_stop=case["limit_stop"],
               event_write_s=start, event_release_s=full.metrics["event_release_s"], draw_digest=full.draw_digest,
               full_raw_sha256=full.raw_sha256, reference_raw_sha256=base.raw_sha256,
               full_recovery_status=full.metrics["recovery_status"], reference_recovery_status=base.metrics["recovery_status"],
               full_recovery_s=full.metrics["recovery_s"], reference_recovery_s=base.metrics["recovery_s"],
               full_nadir_time_s=full.metrics["nadir_time_s"], reference_nadir_time_s=base.metrics["nadir_time_s"],
               first_changed_local_request_slot=changed["slot"] if changed else None,
               earliest_possible_grid_effect_s=receive, allocations_changed=changed is not None,
               pcc_changed_above_0_005kw=max(max_pcc.values()) > .005,
               frequency_trace_changed=delf > 0., frequency_max_abs_difference_hz=delf,
               full_nadir_precedes_effect=full.metrics["nadir_time_s"] <= receive + EPS if receive is not None else None,
               reference_nadir_precedes_effect=base.metrics["nadir_time_s"] <= receive + EPS if receive is not None else None)
    for k in METRICS:
        x, y = full.metrics[k], base.metrics[k]
        row["full_" + k], row["reference_" + k], row["delta_" + k] = x, y, x - y
    for s in sites:
        row[f"{s}_peak_delivery_difference_kw"] = max_pcc[s]
        row[f"{s}_peak_sensor_difference_kw"], row[f"{s}_peak_sensor_difference_kvar"] = means[s]
        for side, ep in (("full", full), ("reference", base)):
            for stat, val in ep.residuals[s].items():
                row[f"{s}_{side}_{stat}"] = val
        for metric in ("requested_wh", "delivered_wh", "unserved_wh", "peak_shortfall_kw",
                       "voltage_min_pu", "voltage_max_pu", "voltage_violation_s", "peak_loading_pu", "thermal_violation_s"):
            x, y = full.metrics["per_feeder"][s][metric], base.metrics["per_feeder"][s][metric]
            row[f"{s}_full_{metric}"], row[f"{s}_reference_{metric}"], row[f"{s}_delta_{metric}"] = x, y, x - y
    return row


def summarize_rows(rows):
    result = {kind: {k: fmean(r[f"{kind}_{k}"] for r in rows) for k in METRICS}
              for kind in ("full", "reference", "delta")}
    denom = result["reference"]["unserved_wh"]
    gain = -result["delta"]["unserved_wh"]
    result.update(n_pairs=len(rows), gain_wh=gain, relative_gain=gain / denom if denom > 0 else None,
                  net_gain_wh=-result["delta"]["net_droop_shortfall_wh"],
                  net_relative_gain=(-result["delta"]["net_droop_shortfall_wh"] / result["reference"]["net_droop_shortfall_wh"]
                                     if result["reference"]["net_droop_shortfall_wh"] > 0 else None),
                  changed_allocations=sum(r["allocations_changed"] for r in rows),
                  changed_pcc=sum(r["pcc_changed_above_0_005kw"] for r in rows),
                  changed_frequency=sum(r["frequency_trace_changed"] for r in rows),
                  peak_frequency_difference_hz=max(r["frequency_max_abs_difference_hz"] for r in rows),
                  full_nadir_before_effect=sum(r["full_nadir_precedes_effect"] is True for r in rows),
                  reference_nadir_before_effect=sum(r["reference_nadir_precedes_effect"] is True for r in rows))
    for side in ("full", "reference"):
        result[side + "_recovery_counts"] = {k: sum(r[side + "_recovery_status"] == k for r in rows)
                                             for k in ("recovered", "right_censored", "never_left_band")}
    suffix = "_peak_delivery_difference_kw"
    sites = [k.removesuffix(suffix) for k in rows[0] if k.endswith(suffix)]
    result["per_feeder"] = {}
    for s in sites:
        result["per_feeder"][s] = dict(changed_pairs=sum(r[s + suffix] > .005 for r in rows),
                                        max_difference_kw=max(r[s + suffix] for r in rows),
                                        mean_delivery_difference_wh=fmean(r[f"{s}_delta_delivered_wh"] for r in rows),
                                        mean_shortage_difference_wh=fmean(r[f"{s}_delta_unserved_wh"] for r in rows))
    result["safety"] = {}
    for kind in ("voltage", "thermal"):
        key = kind + "_violation_s"
        result["safety"][kind] = dict(newly_violating_pairs=sum(r["full_" + key] > EPS and r["reference_" + key] <= EPS
                                                                 for r in rows),
                                      delta_total_s=math.fsum(r["delta_" + key] for r in rows))
    return result


def decide_panel(rows, design, panel):
    ranked = {}
    for ref in REFERENCES:
        members = [r for r in rows if r["panel"] == panel and r["reference_arm"] == ref]
        by_seed = {}
        for seed in design["seed_ids"]:
            subset = [r for r in members if r["seed"] == seed]
            require(sorted(r["case_index"] for r in subset) == list(range(number_cases(design, panel))),
                    f"incomplete paired panel {panel}/{seed}/{ref}")
            by_seed[str(seed)] = summarize_rows(subset)
        # Each seed has the same 18 pairs. Weight the seed-level means equally.
        overall = summarize_rows(members)
        for side in ("full", "reference", "delta"):
            overall[side] = {k: fmean(s[side][k] for s in by_seed.values()) for k in METRICS}
        gain, base_wh = -overall["delta"]["unserved_wh"], overall["reference"]["unserved_wh"]
        overall.update(gain_wh=gain, relative_gain=gain / base_wh if base_wh > 0 else None)
        net_gain = -overall["delta"]["net_droop_shortfall_wh"]
        net_baseline = overall["reference"]["net_droop_shortfall_wh"]
        overall.update(net_gain_wh=net_gain, net_relative_gain=net_gain / net_baseline if net_baseline > 0 else None)
        diff = overall["delta"]
        guards = dict(sustained_underdelivery=any(r["full_under_delivery_observed"] or r["reference_under_delivery_observed"]
                                                  for r in members),
                      absolute_shortage_gain=gain >= design["minimum_shortage_gain_wh"],
                      relative_shortage_gain=(overall["relative_gain"] is not None
                                              and overall["relative_gain"] >= design["minimum_relative_shortage_gain"]),
                      all_seed_directions=all(s["gain_wh"] > 0 for s in by_seed.values()),
                      absolute_net_droop_gain=net_gain >= design["minimum_shortage_gain_wh"],
                      relative_net_droop_gain=(overall["net_relative_gain"] is not None
                                               and overall["net_relative_gain"] >= design["minimum_relative_shortage_gain"]),
                      all_seed_net_directions=all(s["net_gain_wh"] > 0 for s in by_seed.values()),
                      nadir=diff["nadir_hz"] >= -design["nadir_noninferiority_hz"],
                      recovery=diff["restricted_recovery_s"] <= design["recovery_noninferiority_s"],
                      integral=overall["full"]["iae_hz_s"] <= (1 + design["integrated_frequency_error_noninferiority_fraction"])
                      * overall["reference"]["iae_hz_s"])
        for kind in ("voltage", "thermal"):
            safety = overall["safety"][kind]
            guards[kind] = safety["newly_violating_pairs"] == 0 and safety["delta_total_s"] <= EPS
        local_gates = ("absolute_shortage_gain", "relative_shortage_gain", "all_seed_directions")
        net_gates = ("absolute_net_droop_gain", "relative_net_droop_gain", "all_seed_net_directions")
        ranked[ref] = dict(passed=all(guards.values()), feeder_shortage_passed=all(guards[k] for k in local_gates),
                           net_droop_passed=all(guards[k] for k in net_gates), gates=guards,
                           overall=overall, by_seed=by_seed)
    return ranked


def study_report(root, weights, quiet_path, source_git=SOURCE_GIT, *, reference_path=None, ieee37=None, pulse_path=None):
    design = read_design()
    coverage = inventory(root, design)
    report = dict(schema=1, status="incomplete", execution_git=source_git, design_sha256=digest_file(DESIGN),
                  inventory=coverage, issues=[])
    inputs = quiet_path.parent.parent / "inputs"
    reference_path = reference_path or inputs / "reference.json"
    ieee37 = ieee37 or inputs / "37Bus" / "ieee37.dss"
    pulse_path = pulse_path or quiet_path.with_name("pulse.json")
    for label, path in (("联合训练初始权重", weights), ("静置摘要", quiet_path), ("静置原生量测", quiet_path.with_suffix(".jsonl")),
                        ("三端口校准摘要", pulse_path), ("校准原生量测", pulse_path.with_suffix(".jsonl")),
                        ("电网工作点文件", reference_path), ("IEEE37 原始电路", ieee37)):
        if not path.is_file():
            report["issues"].append(f"缺少{label} {path}")
    if coverage["gaps"] or report["issues"]:
        return report, []
    try:
        require(source_git == SOURCE_GIT and report["design_sha256"] == DESIGN_SHA256, "execution commit or preregistration SHA-256 differs")
        repo = Path(__file__).resolve().parents[2]
        # Report-only commits may follow training. Numerical replay must use the pinned simulator and policy sources.
        for rel in ("study_design.json", "study_design.py", "paired_policy.py", "study_policy.py", "clock_graph.py",
                    "unified_marl.py", "study_metrics.py", "run_study.py", "driver.py", "three_ports.py",
                    "case_a_plant.py", "case_a.json", "heterogeneous_feeders.py", "phase_graph.py", "run_three_feeder.py"):
            name = "research/lfc_dual_pcc/" + rel
            stored = subprocess.run(["git", "-C", str(repo), "show", f"{source_git}:{name}"],
                                    capture_output=True, check=False)
            require(stored.returncode == 0 and stored.stdout == (repo / name).read_bytes(),
                    f"local {name} differs from the pinned execution source")
        require(design["ablation_aliases"] == {"no_cf": "ppo"} and len(design["seed_ids"]) >= 3
                and design["train_episodes"] == 128 and design["native_branches_per_update"] == 2 and design["epochs"] == 4
                and all(number_cases(design, panel) == 18 for panel in PANELS),
                "registered seed, budget, ablation, or held-out design")
        for p in PANELS:
            require(set(design["train_load_kw"]).isdisjoint(design["test_panels_kw"][p]),
                    "held-out magnitude appeared in training")
        require(set(design["test_panels_kw"][PANELS[0]]).isdisjoint(design["test_panels_kw"][PANELS[1]]),
                "held-out panels overlap")
        quiet = quiet_reference(quiet_path, design)
        calibration = calibration_reference(pulse_path, quiet, design)
        fast_graphs = load_fast_graphs(reference_path, ieee37, design)
        episodes, training, frozen, audit_index = collect(root, design, source_git, weights, quiet, fast_graphs, calibration)
        pairs = []
        for panel in PANELS:
            for seed in design["seed_ids"]:
                for i in range(number_cases(design, panel)):
                    case = scenario(design, panel, i, seed)
                    full = episodes[panel, seed, i, "full"]
                    for ref in REFERENCES:
                        pairs.append(pair_result(full, episodes[panel, seed, i, ref], panel, seed, i, ref, case))
        comparisons = {panel: decide_panel(pairs, design, panel) for panel in PANELS}
        success = {ref: all(comparisons[p][ref]["passed"] for p in PANELS) for ref in REFERENCES}
        residuals = {}
        for s in design["sites"]:
            rr = [ep.residuals[s] for ep in episodes.values()]
            residuals[s] = dict(max_p_error_kw=max(r["max_p_error_kw"] for r in rr),
                                max_q_error_kvar=max(r["max_q_error_kvar"] for r in rr),
                                calibrated_max_p_error_kw=max(r["calibrated_max_p_error_kw"] for r in rr),
                                calibrated_max_q_error_kvar=max(r["calibrated_max_q_error_kvar"] for r in rr),
                                p_above_commission_tolerance=sum(r["p_above_commission_tolerance"] for r in rr),
                                q_above_commission_tolerance=sum(r["q_above_commission_tolerance"] for r in rr))
            diagonal = [r["onset_measured_kw"] / r["onset_command_kw"] for r in rr if r["onset_command_kw"] >= 1.]
            others = [r["onset_measured_kw"] for r in rr if abs(r["onset_command_kw"]) < 1.]
            residuals[s].update(onset_min_selected_gain=min(diagonal), onset_max_selected_gain=max(diagonal),
                                onset_max_abs_other_kw=max(map(abs, others)))
        report.update(status="supported" if success["rule"] and success["ppo"] else "not_supported",
                      training=training, panels=comparisons, benchmark_passed=success,
                      ablations={"without_counterfactual": {"data_arm": "ppo", "passed": success["ppo"]},
                                 "without_delivery_feedback": {"data_arm": "no_feedback", "passed": success["no_feedback"]}},
                      joint_checkpoint_sha256=design["joint_checkpoint_sha256"], frozen_heads=frozen,
                      quiet_sha256=QUIET_SHA256, sensor_calibration=calibration, audited_episode_index_sha256=audit_index,
                      holdout_sensor_residuals=residuals)
        return report, pairs
    except (ImportError, KeyError, IndexError, OSError, RuntimeError, TypeError, ValueError) as exc:
        report["issues"].append(str(exc))
        return report, []


NAMES = {"rule": "同信息规则", "ppo": "普通 PPO（同去反事实）", "no_feedback": "去交付反馈",
         "full": "交付感知反事实方法", "primary": "主留出", "replication": "独立复验"}


def percent(value):
    return "无可用分母" if value is None else f"{100 * value:.2f}%"


def result_markdown(report):
    inv = report["inventory"]
    lines = ["# 多配网协同调频配对复验", "",
             f"南洋执行版本 `{report['execution_git']}`。登记预算包含 {inv['expected_native_trajectories']} 条原生轨迹。", ""]
    if report["status"] == "incomplete":
        lines += ["**证据尚未齐备。** 本次只列文件覆盖和核验缺口。", "",
                  f"按回合或双轨更新目录计，{inv['expected_units']} 组中有 {inv['present_file_sets']} 组具备所需文件。", ""]
        for collection, details in inv["gaps"].items():
            lines.append(f"- `{collection}`　{details}")
        for error in report["issues"]:
            lines.append(f"- 核验缺口　{error}")
        return "\n".join(lines).rstrip() + "\n"
    passed = report["status"] == "supported"
    lines.append("**两个留出面板均达到总体服务改善判据。**" if passed else
                 "**本次固定预算的公平复验未支持预注册的总体服务改善假设。**")
    lines += ["", "系统采用 60 Hz IEEE9 主网及 IEEE34、IEEE13、IEEE37 三条原生配网。每种学习方法和种子共享冻结快层、场景与随机数，复用各自第 128 次更新后的模型参加留出评估。每个面板在每个种子包含 18 个配对工况。面板均值给三个种子相同权重。", "",
              "## 两个面板的成对结果", "",
              "欠交改善量以对照减去完整方法计算，正值表示改善。最低频率、恢复时长和绝对频差积分按完整方法减去对照计算。两项能量指标各需至少改善 0.05 Wh 和 5%，三个训练种子均需同向。最低频率降幅限 0.00001 Hz，截断恢复增加限 0.4 s，积分增加限 5%。电压和热越限各自要求无新增越限配对且面板越限总时长不增。恢复时长计入观测终点右删失与全程未离带状态。", "",
              "| 面板 | 对照 | 逐站欠交改善 Wh（比例） | 系统下垂净缺口改善 Wh（比例） | 最低频率差 Hz | 截断恢复差 s | 积分差 Hz·s | 未达到的门槛 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    gate_names = dict(sustained_underdelivery="连续欠交见证", absolute_shortage_gain="逐站绝对改善",
                      relative_shortage_gain="逐站相对改善", all_seed_directions="逐站种子方向",
                      absolute_net_droop_gain="系统绝对改善", relative_net_droop_gain="系统相对改善",
                      all_seed_net_directions="系统种子方向", nadir="最低点", recovery="恢复", integral="频差积分",
                      voltage="相电压", thermal="热载率")
    for panel, comps in report["panels"].items():
        for ref, c in comps.items():
            m = c["overall"]
            d = m["delta"]
            failed = "、".join(gate_names[name] for name, passed in c["gates"].items() if not passed)
            lines.append(f"| {NAMES[panel]} | {NAMES[ref]} | {m['gain_wh']:.5f}（{percent(m['relative_gain'])}） | "
                         f"{m['net_gain_wh']:.5f}（{percent(m['net_relative_gain'])}） | {d['nadir_hz']:+.9f} | "
                         f"{d['restricted_recovery_s']:+.4f} | {d['iae_hz_s']:+.8f} | {failed or '全部达到'} |")
    lines += ["", "## 种子差异与物理响应", "",
              "下表给出每个种子内 18 对工况的均值。PCC 变化一栏按任一馈线实交曲线最大差超过 0.005 kW 的工况计数。频率差异另报告逐样最大值。", "",
              "| 面板 | 对照 | 种子 | 逐站改善 Wh | 系统下垂净缺口改善 Wh | 分配变化 / PCC 变化 / 频率变化 | 最大频率差 Hz | 完整方法最低点早于可改派数 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for panel, comparisons in report["panels"].items():
        for ref, c in comparisons.items():
            for seed, m in c["by_seed"].items():
                lines.append(f"| {NAMES[panel]} | {NAMES[ref]} | {seed} | {m['gain_wh']:.5f} | {m['net_gain_wh']:.5f} | "
                             f"{m['changed_allocations']} / {m['changed_pcc']} / {m['changed_frequency']} | "
                             f"{m['peak_frequency_difference_hz']:.9f} | {m['full_nadir_before_effect']} |")
    lines += ["", "最早可影响主网的时刻取首个改派快拍的实交经通信后写入主网的时刻。两方法分配始终相同的配对单列。逐对表保留两方最低点绝对时刻。", "",
              "| 面板 | 对照 | 种子 | 最低频率差 Hz | 截断恢复差 s | 积分差 Hz·s | 分配指令净欠交差 Wh | 电压 / 热越限时长差 s | 持续欠交率差（百分点） |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for panel, comparisons in report["panels"].items():
        for ref, c in comparisons.items():
            for seed, m in c["by_seed"].items():
                d = m["delta"]
                lines.append(f"| {NAMES[panel]} | {NAMES[ref]} | {seed} | {d['nadir_hz']:+.9f} | "
                             f"{d['restricted_recovery_s']:+.4f} | {d['iae_hz_s']:+.8f} | {d['net_unserved_wh']:+.5f} | "
                             f"{d['voltage_violation_s']:+.4f} / {d['thermal_violation_s']:+.4f} | "
                             f"{100 * d['under_delivery_observed']:+.2f} |")
    lines += ["", "## 馈线实交", "",
              "每组共有 54 对留出工况。逐站统计 PCC 实交曲线相差超过 0.005 kW 的工况数，同时列出区间累计实交与正欠交的平均差。", "",
              "| 面板 | 对照 | 馈线 | 实交变化工况数 | 最大实交差 kW | 平均实交差 Wh | 平均欠交差 Wh |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for panel, comparisons in report["panels"].items():
        for ref, c in comparisons.items():
            for s, m in c["overall"]["per_feeder"].items():
                lines.append(f"| {NAMES[panel]} | {NAMES[ref]} | {s} | {m['changed_pairs']} | "
                             f"{m['max_difference_kw']:.5f} | {m['mean_delivery_difference_wh']:+.5f} | "
                             f"{m['mean_shortage_difference_wh']:+.5f} |")
    lines += ["",
              "## 交付不足与越限", "",
              "| 面板 | 对照 | 完整方法 / 对照持续欠交率 | 系统净欠交差 Wh | 未分配差 Wh | 电压新增配对 / 总时长差 s | 热限新增配对 / 总时长差 s |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for panel, comparisons in report["panels"].items():
        for ref, c in comparisons.items():
            m = c["overall"]
            v, t = m["safety"]["voltage"], m["safety"]["thermal"]
            lines.append(f"| {NAMES[panel]} | {NAMES[ref]} | {percent(m['full']['under_delivery_observed'])} / "
                         f"{percent(m['reference']['under_delivery_observed'])} | {m['delta']['net_unserved_wh']:+.5f} | "
                         f"{m['delta']['unallocated_wh']:+.5f} | {v['newly_violating_pairs']} / {v['delta_total_s']:+.4f} | "
                         f"{t['newly_violating_pairs']} / {t['delta_total_s']:+.4f} |")
    lines += ["", "## 训练及消融", "",
              "每个臂及种子使用 128 对同工况的独立原生轨迹，合计 256 次原生闭环、2,048 个慢层样本和 512 个 Adam 步。表中的非零次数仅统计实际向优化器启用的反事实项。每轮以原生轨迹重做优化，复核各有效参数、Adam 矩和冻结权重。慢层所有合法馈线共享的末层标量偏置在 softmax 中相消。另从实存的前后权重核算其对整体参数变动范数的贡献。", "",
              "| 方法 | 种子 | 实际改变焦点优先项的训练对 | 实际采用非零反事实更新的训练对 |",
              "| --- | --- | --- | --- |"]
    for z in report["training"]:
        lines.append(f"| {NAMES[z['arm']]} | {z['seed']} | {z['changed_focal_priorities']} | "
                     f"{z['applied_nonzero_paired_updates']} |")
    lines.append("")
    for name, a in report["ablations"].items():
        label = "去反事实更新" if name == "without_counterfactual" else "去交付反馈"
        outcome = "两个面板都达到门槛" if a["passed"] else "两个面板未同时达到门槛"
        lines.append(f"- 与{label}的配对比较{outcome}。该消融使用{NAMES[a['data_arm']]}的原始轨迹。")
    lines += ["", "计量基于三个主网联络端传感器、逐馈线 PCC 和电压、热载率。各实测增量均以同一静置轨迹为基准。六次独立 commissioning 脉冲提供三端 P/Q 的固定交叉响应，逐保持段检验校准后误差是否超过原有 1.5 kW/kvar 限值。原始列保留实测增量直接减端口指令的误差。", "",
              "| 端口 | 扰动当拍实测 / 指令增量范围 | 其他端口扰动时本站最大有功变化 kW | 原始 P / Q 最大绝对误差 | 校准 P / Q 最大绝对误差 | 原始误差超过 1.5 的 P / Q 保持段数 |",
              "| --- | --- | --- | --- | --- | --- |"]
    for s, z in report["holdout_sensor_residuals"].items():
        lines.append(f"| {s} | {z['onset_min_selected_gain']:.4f} 至 {z['onset_max_selected_gain']:.4f} | "
                     f"{z['onset_max_abs_other_kw']:.5f} | {z['max_p_error_kw']:.5f} / {z['max_q_error_kvar']:.5f} | "
                     f"{z['calibrated_max_p_error_kw']:.5f} / {z['calibrated_max_q_error_kvar']:.5f} | "
                     f"{z['p_above_commission_tolerance']} / {z['q_above_commission_tolerance']} |")
    lines += ["", "三个种子的方向和效应大小见表。结果适用于已登记的负荷阶跃、暂时储能受限场景和训练预算。原始模型清点、权重冻结摘要、各门槛、恢复状态计数和配对指标可由同目录文件复查。", "",
              "[结构化结果](report.json) · [逐工况配对表](pairs.csv)", ""]
    return "\n".join(lines)


def write_report(output, report, pairs):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"choose a new results directory: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "report"
        stage.mkdir()
        (stage / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        (stage / "report.md").write_text(result_markdown(report), encoding="utf-8")
        if pairs:
            with (stage / "pairs.csv").open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
                writer.writeheader()
                writer.writerows(pairs)
        os.rename(stage, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("root", "quiet", "weights", "out"):
        parser.add_argument("--" + label, required=True, type=Path)
    parser.add_argument("--reference", type=Path, help="pinned observed IEEE34 reference used to rebuild the graph")
    parser.add_argument("--ieee37", type=Path, help="pinned IEEE37 circuit with its line-code and bus-coordinate files")
    parser.add_argument("--pulse", type=Path, help="historical six-pulse calibration JSON with its sibling raw JSONL")
    parser.add_argument("--source-git", default=SOURCE_GIT, help="registered execution revision")
    args = parser.parse_args()
    result, pairs = study_report(args.root, args.weights, args.quiet, args.source_git,
                                 reference_path=args.reference, ieee37=args.ieee37, pulse_path=args.pulse)
    write_report(args.out, result, pairs)
    print(result["status"], args.out / "report.md")
    if result["status"] == "incomplete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
