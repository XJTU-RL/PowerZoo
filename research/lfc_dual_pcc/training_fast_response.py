"""Replay registered training pairs and measure how changed requests reach the frozen devices."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path

import torch

from . import report_study as audit
from .driver import setup, state_digest
from .heterogeneous_feeders import PINS37
from .paired_policy import PairedPolicy
from .run_study import check_physical_pair, load_checkpoint, read_receipt
from .study_design import DESIGN, read_design, scenario
from .study_policy import _distribution, _sample
from .three_ports import configuration
from .unified_marl import UnifiedPolicy


GRID = 2**53  # keyed_uniform returns an integer in [0, GRID) divided by GRID.
ROLES = ("battery", "pv")
REQUEST_TOL_KW = 1e-8


def cdf_cuts(probabilities, legal):
    """Counts of uniform keys below each CDF boundary, including masked and last-action handling.

    >>> cdf_cuts([.8, 0., .1999], [True, False, True])[-1] == GRID
    True
    """
    last = max(i for i, allowed in enumerate(legal) if allowed)
    total, cuts = 0., [0]
    for i, (p, allowed) in enumerate(zip(probabilities, legal, strict=True)):
        if allowed:
            total = 1. if i == last else min(1., total + p)
        cuts.append(math.ceil(total * GRID))
    return cuts


def shared_draw_difference(a, b):
    """Compute shared inverse-CDF mismatch and total variation on the sampler's actual key grid.

    >>> a = cdf_cuts([.5, .25, .25], [True] * 3)
    >>> b = cdf_cuts([.25, .25, .5], [True] * 3)
    >>> shared_draw_difference(a, b)
    (0.5, 0.25)
    """
    overlap = variation = 0
    for a0, a1, b0, b1 in zip(a[:-1], a[1:], b[:-1], b[1:], strict=True):
        overlap += max(0, min(a1, b1) - max(a0, b0))
        variation += abs((a1 - a0) - (b1 - b0))
    return (GRID - overlap) / GRID, variation / (2 * GRID)


def capture_branch(folder, name, branch, identity, cfg, model, heads, quiet, receipt, graphs, calibration):
    """Observe frozen actor outputs inside the independently verified native policy replay."""
    samples = defaultdict(list)

    def observer(role):
        def capture(module, args, logits):
            x, _, _, context = args
            # The request occupies the last feature in each graph row and the first scalar in the context.
            digest = hashlib.sha256(x[:, :-1].contiguous().numpy().tobytes() + context[1:].numpy().tobytes())
            samples[role].append((logits.detach().clone(), float(context[0]) * 10, digest.hexdigest()))
        return capture

    with ExitStack() as stack:
        for role in ROLES:
            handle = model.heads[role].actor.register_forward_hook(observer(role))
            stack.callback(handle.remove)
        episode, ctrl, physics = audit.audit_branch(folder, name, branch, identity, cfg, model, heads, state_digest(model),
                                                    quiet, receipt, graphs, calibration)
    result = {}
    frames = {f["slot"]: f for f in physics["frames"]}
    for role in ROLES:
        policies = [p for p in physics["policies"] if p["role"] == role]
        for record, (logits, target, context_hash) in zip(policies, samples[role], strict=True):
            slot, site = record["slot"], record["site"]
            mask = torch.as_tensor(record["mask"], dtype=torch.bool)
            logp = _distribution(logits, mask)
            u = record["uniform"]
            act = _sample(logp, mask, u)
            audit.require(act == record["action"] and math.isclose(float(logp[act]), record["log_prob"],
                          rel_tol=1e-6, abs_tol=1e-6) and abs(target - frames[slot]["request"][site]) <= 1e-5,
                          "capture does not match the native fast actor, request, or chosen likelihood")
            probabilities = logp.exp().tolist()
            cuts = cdf_cuts(probabilities, record["mask"])
            audit.require(cuts[act] <= int(u * GRID) < cuts[act + 1], "native action outside its inverse-CDF interval")
            result[slot, site, role] = dict(action=act, mask=record["mask"], probabilities=probabilities,
                                            cuts=cuts, uniform=u, context_hash=context_hash,
                                            native_logp=record["log_prob"], replayed_logp=float(logp[act]))
    return episode, ctrl, physics, result


def physical_prefixes(a, b):
    """Mark true only while all earlier physical holds and observable native frequencies coincide."""
    history_equal, k = True, 0
    grid = list(zip(a["trace"], b["trace"], strict=True))
    result = {}
    for i, (x, y) in enumerate(zip(a["frames"], b["frames"], strict=True)):
        audit.require(x["slot"] == y["slot"] and x["write_s"] == y["write_s"], "unpaired physical holds")
        while k < len(grid) and grid[k][0][0] <= x["write_s"]:
            history_equal &= grid[k][0] == grid[k][1]
            k += 1
        result[x["slot"]] = bool(history_equal and x["frequency"] == y["frequency"])
        history_equal &= (all(x[field] == y[field] for field in ("frequency", "actions", "actual", "pcc", "target", "delivered"))
                          and all(a["sensors"][s][i] == b["sensors"][s][i] for s in a["sensors"]))
    return result


def describe_pair(parts, receipt):
    (ea, ca, pa, da), (eb, cb, pb, db) = parts
    audit.require(ea.draw_digest == eb.draw_digest and ea.initial_digest == eb.initial_digest
                  and ca.realized_focus == cb.realized_focus, "branches differ in initial state, random stream or causal focus")
    pair = check_physical_pair(pa, pb, ca.realized_focus)
    audit.require(pair == receipt["pair"] and set(da) == set(db), "native pair receipt or fast decision correspondence")
    identity = receipt["identity"]
    case = identity["case"]
    registered = audit.pair_result(ea, eb, "train", identity["seed"], case["index"], "branch-b", case)
    prefix = physical_prefixes(pa, pb)
    holds = {a["slot"]: (a, b) for a, b in zip(pa["frames"], pb["frames"], strict=True)}
    sites = sorted(ea.metrics["per_feeder"])
    first_by_site = {s: next((t for t, (a, b) in holds.items() if abs(a["request"][s] - b["request"][s]) > REQUEST_TOL_KW), None)
                     for s in sites}
    first = min((t for t in first_by_site.values() if t is not None), default=None)
    audit.require(first == registered["first_changed_local_request_slot"], "reassigned request outside the scored event")
    if first is not None:
        audit.require(pair["action_changed"] and first == ca.realized_focus + 1 and prefix[first], "first reassigned physical hold")
    maxima = {s: registered[f"{s}_peak_delivery_difference_kw"] for s in sites}
    details = []
    for key, left in da.items():
        slot, site, role = key
        right = db[key]
        a, b = holds[slot]
        qa, qb = a["request"][site], b["request"][site]
        changed = abs(qa - qb) > REQUEST_TOL_KW
        audit.require(left["uniform"] == right["uniform"], "fast draws are unpaired")
        if not changed and prefix[slot] and slot != first:
            continue
        mismatch, tv = shared_draw_difference(left["cuts"], right["cuts"])
        moved_edges = [(x, y) for x, y in zip(left["cuts"][1:-1], right["cuts"][1:-1], strict=True) if x != y]
        boundary_distance = min((abs(left["uniform"] - edge / GRID) for edges in moved_edges for edge in edges), default=None)
        ba, bb = (z[slot, site, "battery"]["action"] for z in (da, db))
        condition_equal = role == "battery" or ba == bb
        observation_equal = left["context_hash"] == right["context_hash"]
        audit.require(not prefix[slot] or observation_equal, "changed physical fast input during common physical prefix")
        details.append(dict(slot=slot, site=site, role=role, request_a_kw=qa, request_b_kw=qb, request_changed=changed,
                            first_arrival=slot == first, first_at_site=slot == first_by_site[site],
                            common_physical_prefix=prefix[slot], same_observation_except_request=observation_equal,
                            same_conditioning_battery_action=condition_equal, conditioning_battery_actions=[ba, bb] if role == "pv" else None,
                            mask_a=left["mask"], mask_b=right["mask"], actor_probability_a=left["probabilities"],
                            actor_probability_b=right["probabilities"], uniform=left["uniform"],
                            archived_selected_logp=[left["native_logp"], right["native_logp"]],
                            action_a=left["action"], action_b=right["action"], coupled_mismatch_probability=mismatch,
                            total_variation=tv, distance_to_nearest_moved_boundary=boundary_distance,
                            action_changed=left["action"] != right["action"]))
    support = defaultdict(int)
    for k in da:
        support[f"{sum(da[k]['mask'])}/{sum(db[k]['mask'])}"] += 1
    return dict(arm=identity["arm"], seed=identity["seed"], case=case, raw_hashes=receipt["raw_hashes"],
                model_before=receipt["model_before"], checkpoint_sha256=receipt["checkpoint_sha256"],
                focus_slot=ca.realized_focus, focus_action_changed=pair["action_changed"],
                first_different_request_slot=first, first_different_request_by_site=first_by_site,
                first_different_request_time_s=holds[first][0]["write_s"] if first is not None else None,
                earliest_possible_grid_effect_s=registered["earliest_possible_grid_effect_s"],
                nadir_precedes_effect=[registered["full_nadir_precedes_effect"], registered["reference_nadir_precedes_effect"]],
                first_decision_after_physical_divergence=next((r["slot"] for r in details if not r["common_physical_prefix"]), None),
                aligned_fast_decisions=len(da), fast_support_sizes=dict(support),
                max_selected_logp_replay_error=max(abs(r["native_logp"] - r["replayed_logp"]) for side in (da, db) for r in side.values()),
                device_actions_changed=pair["local_actions_changed"], peak_pcc_delivery_difference_kw_by_site=maxima,
                pcc_changed_above_0_005kw=registered["pcc_changed_above_0_005kw"],
                peak_frequency_difference_hz=registered["frequency_max_abs_difference_hz"],
                metrics=[{k: ep.metrics[k] for k in (*audit.METRICS, "nadir_time_s", "recovery_status")} for ep in (ea, eb)],
                decisions=sorted(details, key=lambda r: (r["slot"], r["site"], ROLES.index(r["role"]))))


def group_summary(pairs):
    counts = dict(pairs=len(pairs), focal_opportunities=sum(p["focus_slot"] is not None for p in pairs),
                  distinct_focal_choices=sum(p["focus_action_changed"] for p in pairs),
                  arrived_reassignments=sum(p["first_different_request_slot"] is not None for p in pairs),
                  pairs_with_post_divergence_fast_decisions=sum(p["first_decision_after_physical_divergence"] is not None for p in pairs),
                  both_nadirs_before_possible_effect=sum(p["nadir_precedes_effect"] == [True, True] for p in pairs),
                  changed_native_device_pairs=sum(p["device_actions_changed"] for p in pairs),
                  changed_pcc_pairs=sum(p["pcc_changed_above_0_005kw"] for p in pairs),
                  changed_pcc_pairs_exact=sum(max(p["peak_pcc_delivery_difference_kw_by_site"].values()) > 0 for p in pairs),
                  aligned_fast_decisions=sum(p["aligned_fast_decisions"] for p in pairs),
                  changed_frequency_pairs=sum(p["peak_frequency_difference_hz"] > 0 for p in pairs))
    counts["fast_support_sizes"] = {k: sum(p["fast_support_sizes"].get(k, 0) for p in pairs)
                                    for k in sorted({k for p in pairs for k in p["fast_support_sizes"]})}
    counts["max_selected_logp_replay_error"] = max(p["max_selected_logp_replay_error"] for p in pairs)
    stages = defaultdict(list)
    for p in pairs:
        for r in p["decisions"]:
            if not r["common_physical_prefix"]:
                phase = "after_physical_divergence"
            elif r["request_changed"]:
                phase = "first_arrival_changed_request" if r["first_arrival"] else "subsequent_changed_request_common_prefix"
            else:
                phase = "first_arrival_same_request"
            stages[f"{phase}/{r['role']}"].append(r)
    counts["by_stage_role"] = {name: dict(n=len(rows), both_forced=sum(sum(r["mask_a"]) == sum(r["mask_b"]) == 1 for r in rows),
                                          condition_changed=sum(not r["same_conditioning_battery_action"] for r in rows),
                                          different_masks=sum(r["mask_a"] != r["mask_b"] for r in rows),
                                          positive_probability=sum(r["coupled_mismatch_probability"] > 0 for r in rows),
                                          above_resolution={str(tol): sum(r["coupled_mismatch_probability"] > tol for r in rows)
                                                            for tol in (1e-8, 1e-7, 1e-6)},
                                          min_distance_to_moved_boundary=min((r["distance_to_nearest_moved_boundary"] for r in rows
                                                                              if r["distance_to_nearest_moved_boundary"] is not None), default=None),
                                          mean_mismatch_probability=math.fsum(r["coupled_mismatch_probability"] for r in rows) / len(rows),
                                          max_mismatch_probability=max(r["coupled_mismatch_probability"] for r in rows),
                                          realized_action_changes=sum(r["action_changed"] for r in rows))
                               for name, rows in sorted(stages.items())}
    return counts


def run(root, run1, reference, ieee37, requested):
    design = read_design()
    weights = run1 / "updated.pt"
    audit.require(audit.digest_file(DESIGN) == audit.DESIGN_SHA256 and audit.digest_file(weights) == design["joint_checkpoint_sha256"],
                  "unregistered design or joint weights")
    quiet = audit.quiet_reference(run1 / "quiet.json", design)
    calibration = audit.calibration_reference(run1 / "pulse.json", quiet, design)
    graphs = audit.load_fast_graphs(reference, ieee37, design)
    joint = torch.load(weights, map_location="cpu", weights_only=True)
    base = UnifiedPolicy()
    base.load_state_dict(joint["weights"], strict=True)
    audit.require(state_digest(base) == joint["digest"], "joint model digest")
    heads = {r: state_digest(base.heads[r]) for r in ROLES}
    limits = {}
    for arm in design["learning_arms"]:
        for seed in design["seed_ids"]:
            folder = root / "train" / arm / str(seed)
            available = sorted(int(e.name) for e in folder.glob("[0-9][0-9][0-9][0-9]") if (e / "receipt.json").is_file())
            count = len(available) if not requested else requested.get((arm, seed), 0)
            audit.require(0 <= count <= design["train_episodes"] and available[:count] == list(range(count)), f"training gap in {arm}/{seed}")
            if count:
                limits[arm, seed] = count
    audit.require(limits and set(requested) <= set(limits), "no such complete registered training prefix")
    pairs = []
    for (arm, seed), count in limits.items():
        setup(seed)
        model = PairedPolicy(base, seed).eval()
        previous = design["joint_checkpoint_sha256"]
        for i in range(count):
            folder = root / "train" / arm / str(seed) / f"{i:04d}"
            case = scenario(design, "train", i, seed)
            cfg = configuration()
            cfg.update(disturbance_site=case["disturbance_site"], minimum_request_kw=design["minimum_request_kw"])
            identity = dict(arm=arm, seed=seed, case=case, source_git=audit.SOURCE_GIT, design_sha256=audit.DESIGN_SHA256,
                            weights_sha256=design["joint_checkpoint_sha256"], reference_sha256=design["reference_sha256"],
                            ieee37_sha256=PINS37["ieee37.dss"], parent_sha256=previous)
            receipt = read_receipt(folder, identity)
            parts = [capture_branch(folder, name, b, identity, cfg, model, heads, quiet, receipt, graphs, calibration)
                     for b, name in enumerate(("branch-a.jsonl.gz", "branch-b.jsonl.gz"))]
            pairs.append(describe_pair(parts, receipt))
            state = load_checkpoint(folder / "policy.pt", model)
            audit.require(state["identity"] == identity and state["model_before"] == receipt["model_before"]
                          and state["model_digest"] == receipt["model_after"] and state["frozen"] == heads
                          and all(state_digest(model.heads[r]) == heads[r] for r in ROLES), "native checkpoint lineage or device weights")
            previous = receipt["checkpoint_sha256"]
    return dict(execution_git=audit.SOURCE_GIT, diagnostic_sha256=audit.digest_file(Path(__file__)),
                design_sha256=audit.DESIGN_SHA256, checkpoint_sha256=design["joint_checkpoint_sha256"],
                frozen_head_digests=heads, torch_version=str(torch.__version__), prefix={f"{a}/{s}": c for (a, s), c in limits.items()},
                distinct_seed_case_count=len({(p["seed"], p["case"]["index"]) for p in pairs}),
                interpretation="仅登记训练前缀。每条概率条件于本次两支观测、合法动作集和储能对光伏的先行选择。共同均匀键覆盖 2^53 个取值。跨臂重复工况单列。逐行概率不可换算为整回合改派成功率。",
                request_tolerance_kw=REQUEST_TOL_KW,
                support_source="正式原始轨迹所存当拍物理掩码。光伏以本拍同站已采储能动作为条件。",
                common_prefix="此前所有保持段的设备实际状态、动作、PCC、端口指令、实交、实测传感器均相同，此刻可见的频率也相同。发生分叉后即使重新重合，仍单列。",
                action_levels_kw=dict(battery=[0, 4, 8], pv=[0, 2]), totals=group_summary(pairs),
                by_arm_seed={f"{a}/{s}": group_summary([p for p in pairs if p["arm"] == a and p["seed"] == s]) for a, s in limits},
                pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "run1", "reference", "ieee37", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--prefix", action="append", default=[], metavar="ARM/SEED=COUNT",
                        help="audit exactly this registered prefix; may be supplied multiple times")
    args = parser.parse_args()
    requested = {}
    for spec in args.prefix:
        key, count = spec.split("=")
        arm, seed = key.split("/")
        audit.require((arm, int(seed)) not in requested, "duplicate requested prefix")
        requested[arm, int(seed)] = int(count)
    report = run(args.root, args.run1, args.reference, args.ieee37, requested)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(report, output, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        output.write("\n")
    print(json.dumps(report["totals"], ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
