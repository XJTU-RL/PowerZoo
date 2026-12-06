"""Audit one unified native training receipt against meters and checkpoint weights."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import torch

from .case_a_plant import CONFIG
from .driver import dump, setup, sha, state_digest
from .unified_marl import UnifiedPolicy, allocation_choices


def audit(directory):
    raw = directory / "raw.jsonl"
    weights = directory / "model.pt"
    summary = json.loads((directory / "summary.json").read_bytes())
    if summary["key"].get("policy") != "unified" or summary["mode"] != "train":
        raise ValueError("expected unified on-policy training")
    if sha(raw) != summary["raw_sha256"] or sha(weights) != summary["checkpoint_sha256"]:
        raise ValueError("raw trace or checkpoint checksum mismatch")
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    if rows[-1]["phase"] != "complete" or rows[-1]["after"] != summary["after"]:
        raise ValueError("incomplete trajectory")
    def phase(name):
        return [r for r in rows if r["phase"] == name]
    holds = {h["slot"]: h for h in phase("hold")}
    reports = {r["sequence"]: r for r in phase("telemetry")}
    commands = {c["sequence"]: c for c in phase("dispatch")}
    physical = {h["used_slot"]: h for h in holds.values() if h["used_slot"] is not None}
    policies = {(p["role"], p["site"], p["slot"]): p for p in phase("policy")}
    targets = {(p["role"], p["action_slot"]): p for p in phase("learning_target")}
    expected_targets = {(role if site is None else f"{role}/{site}", slot) for role, site, slot in policies}
    if set(targets) != expected_targets or len(policies) != len(phase("policy")):
        raise ValueError("missing or duplicate decision/return")
    setup(summary["seed"])
    model = UnifiedPolicy()
    if state_digest(model) != summary["before"]:
        raise ValueError("behavior weights do not match seed")
    table = json.loads(CONFIG.read_bytes())["actions_battery_pv_kw"]
    choices, fast = 0, Counter()
    for slot, cmd in commands.items():
        decision = policies["master", None, slot]
        now, ids = cmd["sampled"], cmd["ids"]
        meter = reports[cmd["report"]]
        earlier = cmd["completed_slots"]
        if not (cmd["frequency_sample_s"] < now and meter["arrival"] < now < meter["expiry"]
                and all(reports[k]["arrival"] < now for k in earlier)):
            raise ValueError("future or expired input")
        expected_history = [slot - 3, slot - 2] if slot - 4 in commands else []
        if cmd["report"] != slot - 2 or earlier != expected_history:
            raise ValueError("wrong reporting window")
        for site, cap, row in zip(ids, cmd["caps_kw"], cmd["inputs"], strict=True):
            d = holds[meter["sequence"]]
            hist = [holds[k] for k in earlier]
            mean_delivery = sum(h["delivered"][site] for h in hist) / max(len(hist), 1)
            mean_shortfall = sum(max(0., h["request"][site] - h["delivered"][site]) for h in hist) / max(len(hist), 1)
            if (bool(row[13]) != bool(hist) or abs(row[14] * 10 - mean_delivery) > 1.e-5
                    or abs(row[15] * 10 - mean_shortfall) > 1.e-5):
                raise ValueError("window history and delayed physical meters disagree")
            if (not 0 <= cmd["data"][site] <= cap + 1.e-9 or
                    abs(row[2] * 10 - d["delivered"][site]) > 1.e-5 or
                    abs(row[10] * 10 - (d["request"][site] - d["delivered"][site])) > 1.e-5):
                raise ValueError("source, target or shortfall mismatch")
        if not math.isclose(sum(cmd["data"].values()), min(cmd["demand_kw"], sum(cmd["caps_kw"])), abs_tol=1.e-9):
            raise ValueError("infeasible aggregate allocation")
        candidates, allowed = allocation_choices(cmd["caps_kw"], cmd["demand_kw"])
        idx = decision["action"]
        if (allowed != decision["mask"] or not allowed[idx]
                or any(abs(candidates[idx][i] - cmd["data"][s]) > 1.e-9 for i, s in enumerate(ids))):
            raise ValueError("sampled categorical action and dispatched kW differ")
        logits = model.heads["master"].actor(torch.tensor(cmd["inputs"]), torch.tensor(cmd["caps_kw"]) > 0)
        mask = torch.tensor(decision["mask"])
        logp = logits.masked_fill(~mask, -torch.inf).log_softmax(0)[decision["action"]].item()
        if not math.isclose(logp, decision["log_prob"], abs_tol=1.e-6):
            raise ValueError("stored sample likelihood differs from behavior policy")
        choices += sum(decision["mask"]) > 1
        for k in (slot + 1, slot + 2):
            h, rep, downstream = holds[k], reports[k], physical[k]
            if not (cmd["arrival"] < h["write_s"] and cmd["effective"] <= h["write_s"] < cmd["expiry"]):
                raise ValueError("command consumed outside effective interval")
            for site in ids:
                d, actual = rep["data"][site], h["actual"][site]
                if (cmd["data"][site] != h["request"][site] or d["consumed_command"] != slot
                        or d["consumed_request_kw"] != h["request"][site] or d["action"] != h["actions"][site]
                        or actual["veto"] or actual["action"] != d["action"]
                        or d["battery_kw"] != actual["battery_kw"] or d["pv_kw"] != actual["pv_kw"]
                        or [d["p_kw"], d["q_kvar"]] != h["pcc"][site] or d["delivered_kw"] != h["delivered"][site]):
                    raise ValueError("physical ID or meter join")
                pair = [(0, 4, 8)[policies["battery", site, k]["action"]], (0, 2)[policies["pv", site, k]["action"]]]
                if pair != table[h["actions"][site]]:
                    raise ValueError("sampled device actions differ from executed action")
                for role in ("battery", "pv"):
                    p = policies[role, site, k]
                    target = targets[f"{role}/{site}", k]
                    if not p["mask"][p["action"]] or p["command"] != slot or target["last_physical_consumer"] != downstream["slot"]:
                        raise ValueError("infeasible fast action or wrong physical return")
                    fast[f"{role}/{site}"] += 1
    if not choices:
        raise ValueError("all slow allocations were physically forced")
    trained = torch.load(weights, map_location="cpu", weights_only=True)
    after = UnifiedPolicy()
    after.load_state_dict(trained["weights"])
    if state_digest(after) != summary["after"] or trained["digest"] != summary["after"]:
        raise ValueError("checkpoint readback")
    deltas = {}
    for key, original in model.named_parameters():
        measured = (after.state_dict()[key] - original.detach()).norm().item()
        if not math.isclose(measured, summary["optimizer"]["deltas"][key], rel_tol=2.e-5, abs_tol=1.e-8):
            raise ValueError(f"optimizer delta does not match checkpoint for {key}")
        deltas[key] = measured
    actor_l2 = {head: math.sqrt(sum(v*v for k, v in deltas.items() if k.startswith(f"heads.{head}.actor.")))
                for head in model.heads}
    if min(actor_l2.values()) <= 0 or any(deltas[f"heads.{h}.actor.message.weight"] <= 0 for h in ("battery", "pv")):
        raise ValueError("inactive actor or graph message layer")
    return dict(git=summary["key"]["git"], native_hz=summary["key"]["frequency_hz"], holds=len(holds),
                sampled_decisions=len(policies), slow_windows=len(commands), nonforced_slow_windows=choices,
                fast_decisions=dict(fast), joined_learning_targets=len(targets), actor_change_l2=actor_l2,
                native_raw_sha256=sha(raw), checkpoint_sha256=sha(weights))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    dump(args.out, audit(args.training))
