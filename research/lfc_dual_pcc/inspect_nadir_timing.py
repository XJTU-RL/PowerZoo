"""Bound when a legal slow allocation could first affect measured frequency in an archived native episode."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .driver import state_digest
from .heterogeneous_feeders import PINS37
from .inspect_slow_feedback import causal_history, joint_model, physical_packets
from .report_study import (DESIGN_SHA256, PANELS, SOURCE_GIT, collection_signature, digest_file,
                           inventory, number_cases, one, phase_groups, require, sensor_means)
from .run_study import frozen, read_receipt
from .study_design import DESIGN, read_design, scenario
from .study_metrics import TIME_EPS, score_episode
from .study_policy import keyed_uniform
from .three_ports import configuration
from .unified_marl import allocation_choices, slow_state


# Two complete prefix counts at the fixed full/A training snapshot of 2026-12-02 05:53:18 +08.
TRAIN_PREFIX = {17011: 28, 28019: 26}


def legal_vectors(ids, caps, demand, policy, dispatch):
    """Enumerate the native allocator's entire support, including its forced sentinel."""
    choices, mask = allocation_choices(caps, demand)
    action = policy["action"]
    require(policy["mask"] == mask and type(action) is int and 0 <= action < len(mask) and mask[action],
            "recorded master mask or selected action")
    require(dispatch["ids"] == ids and dispatch["caps_kw"] == caps and dispatch["demand_kw"] == demand
            and dispatch["favored"] == (ids[action] if action < len(ids) else None)
            and dispatch["data"] == dict(zip(ids, choices[action], strict=True)), "issued allocation vector")
    legal = {i: vector for i, (vector, allowed) in enumerate(zip(choices, mask, strict=True)) if allowed}
    distinct = len({tuple(vector) for vector in legal.values()})
    return legal, distinct


def nadir_bound(samples, start, horizon, first_write):
    """Only samples strictly before a possible grid write belong to the guaranteed common prefix."""
    event_samples = [(t, f) for t, f in samples if start + TIME_EPS < t <= horizon + TIME_EPS]
    require(event_samples, "no registered post-event frequency samples")
    time, hz = min(event_samples, key=lambda point: point[1])  # First occurrence handles tied minima.
    possible_sample = None
    if first_write is None:
        prefix = event_samples
        kind, relation = "all_allocations_forced", "equal"
    else:
        possible_sample = next((t for t, _ in samples
                                if first_write - TIME_EPS <= t <= horizon + TIME_EPS), None)
        prefix = [(t, f) for t, f in event_samples if t < first_write - TIME_EPS]
        covered = any(f == hz for _, f in prefix)
        kind = "observed_nadir_in_common_prefix" if covered else "timing_allows_nadir_effect"
        relation = "at_most" if covered else None
    return dict(classification=kind, observed_nadir_hz=hz, observed_nadir_time_s=time,
                first_possible_grid_write_s=first_write, first_possibly_affected_frequency_sample_s=possible_sample,
                write_minus_observed_nadir_s=None if first_write is None else first_write - time,
                common_event_samples=len(prefix), last_common_event_sample_s=prefix[-1][0] if prefix else None,
                alternative_nadir_relation=relation, alternative_nadir_bound_hz=hz if relation else None)


def causal_path(issue, holds, commands, packets, samples, native_means, horizon):
    """Follow the actual consumed command and returned PCC payload to its first main-grid write."""
    local = next((h for slot, h in holds.items() if commands[slot] == issue), None)
    require(local is not None, f"issued command {issue} lacked a local application")
    grid = next((h for h in holds.values() if h["used_slot"] is not None
                 and commands[h["used_slot"]] == issue), None)
    require(grid is not None and grid["used_slot"] == local["slot"], f"first grid write for command {issue}")
    packet = packets[local["slot"]]
    require(local["write_s"] < packet.sampled == local["end_s"]
            and packet.sampled < packet.arrival == grid["received_s"] < grid["write_s"],
            f"local measurement, received return and grid write clocks at {issue}")
    sample = next((t for t, _ in samples if grid["write_s"] - TIME_EPS <= t <= horizon + TIME_EPS), None)
    idx = grid["slot"] - next(iter(holds))
    return dict(first_local_slot=local["slot"], first_local_write_s=local["write_s"],
                consumed_request_kw=local["request"], local_pcc_kw_kvar=local["pcc"],
                local_delivery_kw=local["delivered"], meter_sample_s=packet.sampled, meter_arrival_s=packet.arrival,
                first_grid_slot=grid["slot"], used_slot=grid["used_slot"], received_s=grid["received_s"],
                first_grid_write_s=grid["write_s"], grid_target_kw_kvar=grid["target"],
                observed_grid_tail_mean_kw_kvar={s: axis[idx] for s, axis in native_means.items()},
                first_frequency_sample_at_or_after_write_s=sample)


def audit_raw(groups, cfg, case, receipt, training):
    manifest, end, frequency = (one(groups, phase) for phase in ("manifest", "complete", "native_frequency"))
    require(manifest["identity"] == receipt["identity"] and manifest["config"] == cfg and manifest["branch"] == 0
            and manifest["model_before"] == receipt["model_before"] == end["model_after"]
            and manifest["frozen"] == receipt["frozen"], "native episode, behavior or fast heads")
    frames, samples = groups["hold"], frequency["samples"]
    metrics = score_episode(frames, samples, frequency["reference_hz"], case["event"], cfg,
                            dispatches=groups["dispatch"])
    saved = receipt["metrics"][0] if training else receipt["metrics"]
    require(metrics == end["metrics"] == saved and metrics["dispatch_verified"], "registered episode score")
    holds = {h["slot"]: h for h in frames}
    dispatches = {d["sequence"]: d for d in groups["dispatch"]}
    messages, commands = physical_packets(groups, holds, dispatches, cfg)
    packets = {m.sequence: m for m in messages}
    sites = sorted(cfg["sites"])
    native_means = sensor_means(groups, frames, sites)
    masters = [p for p in groups["policy"] if p["role"] == "master"]
    require([p["slot"] for p in masters] == cfg["window_slots"], "master policy decision census")
    fast = [p for p in groups["policy"] if p["role"] != "master"]
    keys = {(slot, s, role) for slot, c in commands.items() if c is not None for s in sites for role in ("battery", "pv")}
    require(len(fast) == len(keys) and {(p["slot"], p["site"], p["role"]) for p in fast} == keys
            and all(p["command"] == commands[p["slot"]] and
                    p["uniform"] == keyed_uniform(case["episode_seed"], p["slot"], p["site"], p["role"])
                    for p in fast), "common uniform keys of the frozen local controls")
    windows = []
    for policy in masters:
        slot = policy["slot"]
        h, d = holds[slot], dispatches[slot]
        arrived, source, history = causal_history(slot, holds, commands, cfg)
        error = frequency["reference_hz"] - h["frequency"][1]
        _, caps, demand, report, completed = slow_state(sites, [packets[s] for s in arrived], slot, h["write_s"], error, cfg)
        require(policy["site"] is None and policy["command"] == slot and report == source == d["report"]
                and history == completed == d["completed_slots"], "command and arrived certificate")
        vectors, count = legal_vectors(sites, caps, demand, policy, d)
        path = causal_path(slot, holds, commands, packets, samples, native_means, metrics["horizon_s"])
        windows.append(dict(slot=slot, certificate_slot=source, frequency_input_s=d["frequency_sample_s"],
                            issue_s=d["sampled"], arrival_s=d["arrival"], nominal_effective_s=d["effective"],
                            expiry_s=d["expiry"], demand_kw=demand, caps_kw=caps, mask=policy["mask"],
                            selected_action=policy["action"], issued_kw=d["data"], legal_vectors_kw=vectors,
                            distinct_allocations=count, **path))
    first = next((row for row in windows if row["distinct_allocations"] > 1), None)
    result = nadir_bound(samples, metrics["event_write_s"], metrics["horizon_s"],
                         first["first_grid_write_s"] if first else None)
    require(result["observed_nadir_time_s"] == metrics["nadir_time_s"]
            and result["observed_nadir_hz"] == metrics["nadir_hz"], "registered measured nadir")
    return dict(**result, case=case, sites_in_vector_order=sites, event_write_s=metrics["event_write_s"],
                event_release_s=metrics["event_release_s"], horizon_s=metrics["horizon_s"], frequency_samples=len(samples),
                native_frequency_period_s=cfg["clock"]["native_frequency_period_s"], fast_draws=len(fast),
                first_multi_allocation_slot=first["slot"] if first else None, windows=windows)


def closed_evaluations(root, design, common, heads):
    """Check existing admission and every collection's completion before reading any held-out raw file."""
    admission = root / "evaluation-admission.json"
    require(admission.is_file(), "formal evaluation admission is absent")
    gate = json.loads(admission.read_bytes())
    require(gate["identity"] == common and gate["frozen"] == heads, "formal admission identity or fast heads")
    histories = {(h["arm"], h["seed"]): h["final_checkpoint_sha256"] for h in gate["histories"]}
    expected = {(arm, seed) for arm in design["learning_arms"] for seed in design["seed_ids"]}
    require(len(gate["histories"]) == len(expected) and set(histories) == expected, "admitted training histories")
    require(not inventory(root, design)["gaps"], "registered held-out study is incomplete")
    before = {}
    for arm in design["evaluation_arms"]:
        for seed in design["seed_ids"]:
            identity = dict(**common, arm=arm, seed=seed, ieee37_sha256=PINS37["ieee37.dss"])
            final = histories.get((arm, seed))
            if final is not None:
                run = root / "train" / arm / str(seed)
                count = design["train_episodes"]
                collection_signature(run, identity, "train", count, heads, final)
                last = run / f"{count - 1:04d}"
                receipt = json.loads((last / "receipt.json").read_bytes())
                require(final == receipt["checkpoint_sha256"] == digest_file(last / "policy.pt"),
                        "admitted final training checkpoint")
                before[arm, seed] = receipt["model_after"]
            for panel in PANELS:
                collection_signature(root / panel / arm / str(seed), identity, panel, number_cases(design, panel), heads, final)
    return histories, before


def inspect(root, weights, *, split="train", arm="full", prefix=None):
    design = read_design()
    require(digest_file(DESIGN) == DESIGN_SHA256 and split in ("train", *PANELS), "registered design and split")
    training = split == "train"
    require(arm in design["learning_arms" if training else "evaluation_arms"], "registered arm")
    common = dict(source_git=SOURCE_GIT, design_sha256=DESIGN_SHA256, weights_sha256=design["joint_checkpoint_sha256"],
                  reference_sha256=design["reference_sha256"])
    base = joint_model(weights, design)
    heads, initial = frozen(base), state_digest(base)
    if training:
        counts = dict(TRAIN_PREFIX if prefix is None else prefix)
        require(counts and all(s in design["seed_ids"] and type(n) is int and 0 < n <= design["train_episodes"]
                               for s, n in counts.items()), "registered training prefix")
        histories, before = {}, {}
    else:
        require(prefix is None, "partial held-out data are not used")
        histories, before = closed_evaluations(root, design, common, heads)
        counts = dict.fromkeys(design["seed_ids"], number_cases(design, split))
    cases = []
    filename = "branch-a.jsonl.gz" if training else "native.jsonl.gz"
    for seed, n in counts.items():
        previous = histories.get((arm, seed), common["weights_sha256"])
        behavior = before.get((arm, seed), initial)
        for i in range(n):
            case = scenario(design, split, i, seed)
            identity = dict(**common, arm=arm, seed=seed, ieee37_sha256=PINS37["ieee37.dss"],
                            case=case, parent_sha256=previous)
            folder = root / split / arm / str(seed) / f"{i:04d}"
            receipt = read_receipt(folder, identity)
            require(receipt["frozen"] == heads and receipt["model_before"] == behavior, "behavior checkpoint lineage")
            if training:
                update = json.loads((folder / "update.json").read_bytes())
                require(update["identity"] == identity and update["pair"] == receipt["pair"]
                        and update["update"] == receipt["update"], "training update receipt")
            else:
                require(receipt["model_after"] == behavior and all(receipt[k] is None for k in
                        ("update", "pair", "checkpoint_sha256", "update_sha256")), "held-out model or update")
            cfg = configuration()
            cfg.update(disturbance_site=case["disturbance_site"], minimum_request_kw=design["minimum_request_kw"])
            row = audit_raw(phase_groups(folder / filename), cfg, case, receipt, training)
            cases.append(dict(seed=seed, index=i, raw_sha256=receipt["raw_hashes"][filename],
                              receipt_sha256=digest_file(folder / "receipt.json"), behavior_checkpoint_sha256=previous,
                              behavior_model_digest=behavior, **row))
            if training:
                previous, behavior = receipt["checkpoint_sha256"], receipt["model_after"]
    counts_by_class = Counter(c["classification"] for c in cases)
    delays = [c["write_minus_observed_nadir_s"] for c in cases if c["write_minus_observed_nadir_s"] is not None]
    return dict(source_git=SOURCE_GIT, diagnostic_sha256=digest_file(Path(__file__)), design_sha256=DESIGN_SHA256,
                split=split, arm=arm, branch="A" if training else "evaluation", counts_by_seed=counts, frozen_heads=heads,
                case_count=len(cases), by_class=dict(counts_by_class), grid_minus_nadir_range_s=[min(delays), max(delays)] if delays else None,
                conditioning="Same initial physical state, disturbance, frozen fast policy, keyed fast draws and registered allocation contract.",
                interpretation="A distinct legal request gives the earliest possible grid-write time. The observed prefix bounds the best "
                               "attainable sampled nadir from above when it already contains that nadir. A later lower nadir is possible. "
                               "No unexecuted allocation outcome is estimated.",
                cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="native-pairs archive")
    parser.add_argument("--weights", type=Path, required=True, help="registered joint checkpoint or native-study-inputs.tar.gz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("train", *PANELS), default="train")
    parser.add_argument("--arm", default="full")
    args = parser.parse_args()
    result = inspect(args.root, args.weights, split=args.split, arm=args.arm)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["case_count"], result["by_class"], result["grid_minus_nadir_range_s"])


if __name__ == "__main__":
    main()
