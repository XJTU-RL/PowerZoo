"""Audit slow decisions in committed A training branches, using each historical behavior checkpoint."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import tarfile
import tempfile

import torch

from .clock_graph import Message, tensor
from .driver import setup, state_digest
from .heterogeneous_feeders import PINS37
from .paired_policy import PairedCoordinator, PairedPolicy
from .report_study import (DESIGN_SHA256, SOURCE_GIT, check_tree, digest_data, digest_file, one,
                           phase_groups, require)
from .run_study import frozen, load_checkpoint, read_receipt
from .study_design import DESIGN, read_design, scenario
from .study_metrics import GAP_KW, POWER_EPS, TIME_EPS, score_episode
from .study_policy import _distribution, _sample, keyed_uniform, without_delivery
from .three_ports import configuration
from .unified_marl import UnifiedPolicy, allocation_choices, slow_state


TV_EPS = 1e-7
RAW = "branch-a.jsonl.gz"
FEATURES = ("p_kw", "q_kvar", "delivered_kw", "available_kw", "duration_s", "ramp_kw_s", "ramp_limited",
            "energy_limited", "network_limited", "consumed_request_kw", "request_minus_delivery_kw",
            "battery_kw", "pv_kw", "complete_history", "history_mean_delivery_kw", "history_mean_shortfall_kw",
            "history_age_s", "valid_report", "sample_age_s", "arrival_age_s", "time_to_expiry_s", "demand_kw",
            "frequency_error")


def joint_model(path, design):
    """Accept the original .pt or its archived study input bundle without extracting it."""
    if path.suffix == ".pt":
        data = path.read_bytes()
    else:
        with tarfile.open(path, "r:*") as archive:
            with archive.extractfile("native-study-inputs/run1/updated.pt") as stream:
                data = stream.read()
    require(hashlib.sha256(data).hexdigest() == design["joint_checkpoint_sha256"], "joint checkpoint SHA-256")
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    base = UnifiedPolicy()
    base.load_state_dict(state["weights"], strict=True)
    require(state_digest(base) == state["digest"], "joint state digest")
    return base


def physical_packets(groups, holds, dispatches, cfg):
    """Cross-check each telemetry payload against its physical hold and the command then effective."""
    keys = ("sequence", "sampled", "arrival", "effective", "expiry", "data")
    packets = [Message(**{k: row[k] for k in keys}) for row in groups["telemetry"]]
    require([m.sequence for m in packets] == list(holds), "missing, repeated or unordered native telemetry")
    sites = set(cfg["sites"])
    commands = {}
    for m in packets:
        h = holds[m.sequence]
        require((m.sampled, m.arrival, m.effective, m.expiry) ==
                (h["end_s"], h["arrival_s"], h["end_s"], h["end_s"] + 3.) and
                math.isclose(m.arrival, h["end_s"] + cfg["clock"]["report_latency_s"], abs_tol=TIME_EPS, rel_tol=0),
                f"native meter clock {m.sequence}")
        live = [c for c in dispatches.values() if c["arrival"] < h["write_s"]
                and c["effective"] <= h["write_s"] < c["expiry"]]
        require(len(live) <= 1 and set(m.data) == sites, f"effective command or telemetry receivers {m.sequence}")
        c = live[0] if live else None
        commands[m.sequence] = c["sequence"] if c else None
        for site, d in m.data.items():
            actual = h["actual"][site]
            requested = c["data"][site] if c else 0.
            require(d["consumed_command"] == commands[m.sequence] and d["consumed_request_kw"] == h["request"][site]
                    == requested and d["delivered_kw"] == h["delivered"][site] == actual["delivered_kw"]
                    == h["reports"][site]["y"] and [d["p_kw"], d["q_kvar"]] == actual["pcc"] == h["pcc"][site]
                    and d["battery_kw"] == actual["battery_kw"] and d["pv_kw"] == actual["pv_kw"]
                    and d["soc"] == actual["soc_after"] and d["action"] == actual["action"],
                    f"telemetry/issued request/native PCC mismatch at {site}/{m.sequence}")
    return packets, commands


def causal_history(slot, holds, commands, cfg):
    """Use source hold clocks, independently of slow_state and the telemetry's own consumed_command labels."""
    now = holds[slot]["write_s"]
    arrived = [s for s, h in holds.items() if h["end_s"] + cfg["clock"]["report_latency_s"] < now]
    live = [s for s in arrived if holds[s]["end_s"] <= now < holds[s]["end_s"] + 3.]
    require(live and live[-1] == holds[slot]["used_slot"] == slot - 2, f"current arrived packet at {slot}")
    complete = []
    for issue in cfg["window_slots"]:
        members = list(range(issue + 1, issue + 1 + cfg["slow_s"]))
        if all(s in arrived and commands[s] == issue for s in members):
            complete = members
    return arrived, live[-1], complete


def native_history(complete, holds, ids):
    """A qualifying site has a positive effective request and a >0.05 kW deficit in each of two holds."""
    samples, gap_sites = {}, []
    require(not complete or len(complete) == 2 and complete[1] == complete[0] + 1, "two consecutive fast holds")
    for site in ids:
        pair = []
        for s in complete:
            h = holds[s]
            req, delivery = h["request"][site], h["actual"][site]["delivered_kw"]
            pair.append(dict(slot=s, request_kw=req, delivered_kw=delivery, request_minus_delivery_kw=req-delivery,
                             shortfall_kw=max(0., req-delivery)))
        samples[site] = pair
        if len(pair) == 2 and all(v["request_kw"] > 0 and v["shortfall_kw"] > GAP_KW + POWER_EPS for v in pair):
            gap_sites.append(site)
    return samples, gap_sites


def choice(head, rows, active, mask, draw):
    logp = _distribution(head.actor(rows, active), mask)
    return logp.exp().tolist(), _sample(logp, mask, draw)


def variation(a, b):
    return .5 * math.fsum(abs(x-y) for x, y in zip(a, b, strict=True))


def check_focal_b(folder, a, case, pair, record):
    """Verify only the matching B decision and issued command; all diagnostic windows come from A."""
    slot = a["slot"]
    policy = dispatch = None
    with gzip.open(folder / "branch-b.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if r["phase"] == "policy" and r["role"] == "master" and r["slot"] == slot:
                require(policy is None, "duplicate B focal master decision")
                policy = r
            if r["phase"] == "dispatch" and r["sequence"] == slot:
                dispatch = r
                break
    require(policy is not None and dispatch is not None, "B focal decision or allocation is absent")
    action = policy["action"]
    draw = keyed_uniform(case["episode_seed"], slot, None, "master-independent")
    behavior = a["erased_observation"] if a["arm"] == "no_feedback" else a["full_observation"]
    require(policy["command"] == slot and policy["site"] is None and policy["independent_focal_draw"]
            and policy["uniform"] == draw and policy["mask"] == a["mask"]
            and 0 <= action < len(a["mask"]) and a["mask"][action]
            and action == _sample(record.old_logp, record.mask, draw) == pair["focus_actions"][1]
            and math.isclose(policy["log_prob"], float(record.old_logp[action]), abs_tol=1e-6, rel_tol=1e-6)
            and dispatch["inputs"] == behavior and dispatch["caps_kw"] == a["physical_caps_kw"]
            and dispatch["ids"] == list(record.ids) and dispatch["data"] == pair["focus_requests_kw"][1] ==
            dict(zip(dispatch["ids"], a["allocations_by_action_kw"][action], strict=True)), "original B focal action")
    return action


@torch.no_grad()
def audit_windows(folder, identity, cfg, model, receipt):
    case, arm, seed = identity["case"], identity["arm"], identity["seed"]
    g = phase_groups(folder / RAW)
    manifest, end, freq = (one(g, p) for p in ("manifest", "complete", "native_frequency"))
    before = state_digest(model)
    require(manifest["identity"] == identity == receipt["identity"] and manifest["branch"] == 0
            and manifest["config"] == cfg and manifest["model_before"] == before == receipt["model_before"]
            == end["model_after"] and manifest["frozen"] == receipt["frozen"] == frozen(model), "A behavior identity")
    dispatches = {d["sequence"]: d for d in g["dispatch"]}
    frames = g["hold"]
    metrics = score_episode(frames, freq["samples"], freq["reference_hz"], case["event"], cfg, dispatches=g["dispatch"])
    check_tree(metrics, end["metrics"], "A physical holds")
    check_tree(metrics, receipt["metrics"][0], "A receipt metrics")
    holds = {h["slot"]: h for h in frames}
    packets, commands = physical_packets(g, holds, dispatches, cfg)
    actors = [p for p in g["policy"] if p["role"] == "master"]
    require([p["slot"] for p in actors] == list(dispatches) == cfg["window_slots"], "A slow decision coverage/order")
    ctrl = PairedCoordinator(model, cfg, arm, case["episode_seed"], focus_slot=case["earliest_focus_slot"], branch=0)
    emitted = []
    ctrl.emit = emitted.append
    ids = sorted(cfg["sites"])
    rows = []
    for p in actors:
        slot = p["slot"]
        d, h = dispatches[slot], holds[slot]
        arrived, packet, completed = causal_history(slot, holds, commands, cfg)
        ctrl.reports = [m for m in packets if m.sequence in arrived]
        x, caps, demand, source, hist = slow_state(ids, ctrl.reports, slot, h["write_s"],
                                                  freq["reference_hz"]-h["frequency"][1], cfg)
        require(packet == source == d["report"] and completed == hist == d["completed_slots"], "temporal provenance")
        require(x.shape == (len(ids), len(FEATURES)) and ids == d["ids"] and caps == d["caps_kw"]
                and demand == d["demand_kw"] and d["frequency_sample_s"] == h["frequency"][0], "23-D deployment state")
        alloc, mask = allocation_choices(caps, demand)
        require(len({tuple(a) for a, allowed in zip(alloc, mask, strict=True) if allowed}) == sum(mask),
                "legal priorities do not produce distinct physical allocations")
        action, used = ctrl.choose_master(ids, x, caps, alloc, mask, slot)
        draw = keyed_uniform(case["episode_seed"], slot, None, "master")
        require(p["mask"] == mask and p["command"] == slot and p["site"] is None and not p["independent_focal_draw"]
                and p["uniform"] == draw == emitted[-1]["uniform"] and p["action"] == action
                and used.tolist() == d["inputs"] and d["data"] == dict(zip(ids, alloc[action], strict=True))
                and math.isclose(p["log_prob"], emitted[-1]["log_prob"], abs_tol=1e-6, rel_tol=1e-6),
                "A sampled behavior, legal mask, issued allocation or old log probability")
        erased = without_delivery(x, ids, ctrl.reports, cfg["clock"]["first_hold_s"])
        allowed, active = torch.as_tensor(mask, dtype=torch.bool), tensor(caps) > 0
        head = model.heads["master"]
        pf, af = choice(head, x, active, allowed, draw)
        pe, ae = choice(head, erased, active, allowed, draw)
        actual_prob, actual_draw = (pe, ae) if arm == "no_feedback" else (pf, af)
        require(action == actual_draw and math.isclose(math.exp(p["log_prob"]), actual_prob[action],
                                                       abs_tol=1e-6, rel_tol=1e-6), "behavior probability replay")
        samples, gap_sites = native_history(completed, holds, ids)
        current = ctrl.reports[-1]
        next_packet = next((m for m in packets if m.sequence not in arrived), None)
        rows.append(dict(arm=arm, seed=seed, case=case["index"], slot=slot, comparable=sum(mask) >= 2,
                         legal_count=sum(mask), focal=ctrl.realized_focus == slot,
                         paired_credit_enabled=receipt["update"]["paired_credit_enabled"], gap_sites=gap_sites,
                         has_two_hold_gap=bool(gap_sites), sample_time_s=h["frequency"][0], decided_s=h["write_s"],
                         arrived_packets=arrived, current_packet=packet, current_sampled_s=current.sampled,
                         current_arrival_s=current.arrival, current_expiry_s=current.expiry,
                         next_unarrived_packet=next_packet.sequence if next_packet else None,
                         next_unarrived_arrival_s=next_packet.arrival if next_packet else None, completed_holds=completed,
                         history_observations=samples, demand_kw=demand, physical_caps_kw=caps, mask=mask,
                         allocations_by_action_kw=alloc, uniform=draw, behavior_action=action, full_action=af,
                         erased_action=ae, actual_issued_kw=d["data"], behavior_probabilities=actual_prob,
                         full_probabilities=pf, erased_probabilities=pe,
                         erased_minus_behavior_probability=[e-b for e, b in zip(pe, actual_prob, strict=True)],
                         recorded_log_probability=p["log_prob"], behavior_to_erased_tv=variation(actual_prob, pe),
                         full_to_erased_tv=variation(pf, pe), behavior_to_erased_changed=action != ae,
                         full_to_erased_changed=af != ae, full_observation=x.tolist(),
                         erased_observation=erased.tolist()))
    pair = receipt["update"]["pair"]
    focus = ctrl.realized_focus
    require(focus == receipt["pair"]["focus_slot"] == pair["realized_focus"] and
            pair["earliest_focus"] == case["earliest_focus_slot"] and
            receipt["update"]["paired_credit_enabled"] == (arm != "ppo"), "causal focal stopping rule")
    if focus is not None:
        a = next(r for r in rows if r["focal"])
        require(a["behavior_action"] == pair["focus_actions"][0] and a["actual_issued_kw"] == pair["focus_requests_kw"][0]
                and pair["focus_actions_differ"] == (pair["focus_actions"][0] != pair["focus_actions"][1])
                == receipt["pair"]["action_changed"], "focal A action versus paired receipt")
        record = next(r for r in ctrl.slow_records if r.slot == focus)
        b_action = check_focal_b(folder, a, case, pair, record)
    else:
        b_action = None
        require(not pair["focus_actions"] and not pair["focus_requests_kw"] and not pair["focus_actions_differ"]
                and not receipt["pair"]["action_changed"], "unexpected intervention without a focal window")
    for r in rows:
        r["original_b_focal_action"] = b_action if r["focal"] else None
        r["focal_actions_differ"] = bool(r["focal"] and r["behavior_action"] != b_action)
    return rows


def sensitivity(rows):
    return dict(windows=len(rows), behavior_tv_over_epsilon=sum(r["behavior_to_erased_tv"] > TV_EPS for r in rows),
                mean_behavior_tv=math.fsum(r["behavior_to_erased_tv"] for r in rows)/len(rows) if rows else None,
                max_behavior_tv=max((r["behavior_to_erased_tv"] for r in rows), default=None),
                changed_same_draw=sum(r["behavior_to_erased_changed"] for r in rows))


def counts(rows):
    eligible = [r for r in rows if r["comparable"]]
    both = [r for r in eligible if r["has_two_hold_gap"]]
    return dict(cases=len({(r["arm"], r["seed"], r["case"]) for r in rows}), slow_windows=len(rows),
                at_least_two_legal=len(eligible), complete_two_holds=sum(bool(r["completed_holds"]) for r in rows),
                persistent_gap=sum(r["has_two_hold_gap"] for r in rows), two_legal_and_gap=len(both),
                realized_foci=sum(r["focal"] for r in rows), foci_two_legal_and_gap=sum(r["focal"] for r in both),
                paired_credit_foci_two_legal_and_gap=sum(r["focal"] and r["paired_credit_enabled"] for r in both),
                focal_different_actions_two_legal_and_gap=sum(r["focal_actions_differ"] for r in both),
                paired_credit_different_actions_two_legal_and_gap=sum(r["focal_actions_differ"]
                                                                       and r["paired_credit_enabled"] for r in both),
                sensitivity_when_two_legal_and_gap=sensitivity(both),
                sensitivity_at_foci_two_legal_and_gap=sensitivity([r for r in both if r["focal"]]),
                behavior_vs_erased_tv_over_epsilon=sum(r["behavior_to_erased_tv"] > TV_EPS for r in eligible),
                behavior_vs_erased_changed_draw=sum(r["behavior_to_erased_changed"] for r in eligible),
                full_vs_erased_tv_over_epsilon=sum(r["full_to_erased_tv"] > TV_EPS for r in eligible),
                full_vs_erased_changed_draw=sum(r["full_to_erased_changed"] for r in eligible),
                max_behavior_vs_erased_tv=max((r["behavior_to_erased_tv"] for r in eligible), default=None),
                max_full_vs_erased_tv=max((r["full_to_erased_tv"] for r in eligible), default=None))


def snapshot(root, weights):
    design = read_design()
    require(digest_file(DESIGN) == DESIGN_SHA256, "registered design SHA-256")
    base = joint_model(weights, design)
    units = {}
    for arm in design["learning_arms"]:
        for seed in design["seed_ids"]:
            paths = sorted((root / "train" / arm / str(seed)).glob("[0-9][0-9][0-9][0-9]/receipt.json"))
            require([int(p.parent.name) for p in paths] == list(range(len(paths)))
                    and len(paths) <= design["train_episodes"], f"noncontiguous receipt prefix {arm}/{seed}")
            units[arm, seed] = paths
    all_rows, provenance = [], []
    for (arm, seed), paths in units.items():
        setup(seed)
        model = PairedPolicy(base, seed).eval()
        previous = design["joint_checkpoint_sha256"]
        for index, path in enumerate(paths):
            case = scenario(design, "train", index, seed)
            identity = dict(source_git=SOURCE_GIT, design_sha256=DESIGN_SHA256, weights_sha256=design["joint_checkpoint_sha256"],
                            reference_sha256=design["reference_sha256"], ieee37_sha256=PINS37["ieee37.dss"],
                            seed=seed, arm=arm, case=case, parent_sha256=previous)
            cfg = configuration()
            cfg.update(disturbance_site=case["disturbance_site"], minimum_request_kw=design["minimum_request_kw"])
            try:
                receipt = read_receipt(path.parent, identity)
                saved = json.loads((path.parent / "update.json").read_bytes())
                require(saved["identity"] == identity and saved["pair"] == receipt["pair"]
                        and saved["update"] == receipt["update"], "committed paired update/receipt mismatch")
                all_rows.extend(audit_windows(path.parent, identity, cfg, model, receipt))
                checkpoint = path.parent / "policy.pt"
                state = load_checkpoint(checkpoint, model)
                require(state["identity"] == identity and state["model_before"] == receipt["model_before"]
                        and state["model_digest"] == receipt["model_after"] and frozen(model) == receipt["frozen"],
                        "checkpoint ancestry or frozen fast weights")
            except (ValueError, KeyError, OSError, RuntimeError) as exc:
                raise ValueError(f"{arm}/{seed}/{index:04d}: {exc}") from exc
            provenance.append(dict(arm=arm, seed=seed, case=index, receipt_sha256=digest_file(path),
                                   branch_a_sha256=receipt["raw_hashes"][RAW], branch_b_sha256=receipt["raw_hashes"]["branch-b.jsonl.gz"],
                                   paired_update_sha256=receipt["update_sha256"], behavior_checkpoint_sha256=previous,
                                   behavior_model_digest=receipt["model_before"], output_checkpoint_sha256=receipt["checkpoint_sha256"]))
            previous = receipt["checkpoint_sha256"]
    require(all_rows, "no committed A training branches")
    by_arm = {a: counts([r for r in all_rows if r["arm"] == a]) for a in design["learning_arms"]}
    by_group = {f"{a}/{s}": counts([r for r in all_rows if r["arm"] == a and r["seed"] == s]) for a, s in units}
    summary = dict(schema=1, scientific_source=SOURCE_GIT, design_sha256=DESIGN_SHA256, script_sha256=digest_file(Path(__file__)),
                   snapshot_sha256=digest_data(provenance), branch="A", units=provenance, sites_order=sorted(design["sites"]),
                   observation_columns=FEATURES, probability_total_variation_epsilon=TV_EPS, shortfall_threshold_kw=GAP_KW, shortfall_tolerance_kw=POWER_EPS,
                   sample="One committed A-branch decision per arm, seed, case and slow slot. Training arms can share scenarios and uniforms. B contributes only its original focal action for receipt authentication.",
                   action_order="Sorted physical site IDs followed by the forced proportional allocation.",
                   estimand="One-step observation sensitivity of the same historical actor on the same physical trajectory and feasible mask.",
                   feedback_scope="Current P/Q are replaced with commissioning P/Q and explicit delivery, executed power and history shortfalls are erased. Capacity, physical mask, requests, timing and frequency are retained.",
                   interpretation="For no_feedback, full input is an offline restoration; its behavior already uses erased input. These training diagnostics do not estimate held-out physical outcomes.",
                   total=counts(all_rows), by_arm=by_arm, by_arm_seed=by_group)
    return summary, all_rows


def write_snapshot(out, summary, rows):
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        with (stage / "windows.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, allow_nan=False, separators=(",", ":")) if isinstance(v, (list, dict))
                                 else v for k, v in row.items()})
        summary["windows_sha256"] = digest_file(stage / "windows.csv")
        (stage / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        target = out / (summary["snapshot_sha256"][:12] + "-" + summary["script_sha256"][:12])
        if target.exists():
            require(all(digest_file(stage / n) == digest_file(target / n) for n in ("summary.json", "windows.csv")),
                    "existing snapshot has different contents")
        else:
            stage.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="registered native-pairs directory")
    parser.add_argument("--weights", required=True, type=Path, help="original updated.pt or native-study-inputs tar")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    summary, rows = snapshot(args.root, args.weights)
    print(write_snapshot(args.out, summary, rows))
    print(json.dumps(summary["total"], allow_nan=False))


if __name__ == "__main__":
    main()
