"""Read back feeder identity, graph policy actions, transport, commissioning and weights."""
import argparse
import json
import math
from pathlib import Path

import torch

from .driver import dump, sha, state_digest
from .run_three_feeder import commission
from .three_ports import SITES, configuration
from .unified_marl import UnifiedPolicy


def audit(root, initial_weights):
    def read(name):
        result = json.loads((root/f"{name}.json").read_bytes())
        if "raw_sha256" in result and result["raw_sha256"] != sha(root/f"{name}.jsonl"):
            raise ValueError("trace checksum")
        return result
    intake, quiet, pulse, train = [read(k) for k in ("intake","quiet","pulse","train")]
    if not all(r["identity"] == train["identity"] for r in (intake,quiet,pulse)):
        raise ValueError("different physical execution context")
    gates = commission(quiet,pulse)
    if gates != pulse["commission"]:
        raise ValueError("independent commissioning readback")
    rows = [json.loads(line) for line in (root/"train.jsonl").read_text().splitlines()]
    def phase(name):
        return [r for r in rows if r["phase"] == name]
    graphs, = phase("graphs")
    holds = {h["slot"]:h for h in phase("hold")}
    reports = {r["sequence"]:r for r in phase("telemetry")}
    commands = {c["sequence"]:c for c in phase("dispatch")}
    policies = {(p["slot"],p["site"],p["role"]):p for p in phase("policy")}
    for slot, cmd in commands.items():
        rep = reports[cmd["report"]]
        hist = cmd["completed_slots"]
        if (not rep["arrival"] < cmd["sampled"] or any(reports[k]["arrival"] >= cmd["sampled"] for k in hist)
                or hist != ([slot-3, slot-2] if slot-4 in commands else [])):
            raise ValueError("unavailable or incomplete slow telemetry")
        for site, x in zip(cmd["ids"],cmd["inputs"],strict=True):
            d = rep["data"][site]
            mean_gap = sum(max(0., holds[k]["request"][site]-holds[k]["delivered"][site]) for k in hist) / max(1,len(hist))
            if (abs(x[10]*10 - (d["consumed_request_kw"]-d["delivered_kw"])) > 1.e-5
                    or abs(x[15]*10-mean_gap) > 1.e-5):
                raise ValueError("slow shortfall does not match metered site history")
    roles = ("master","battery","pv")
    ports = dict(zip(SITES,(8,6,5)))
    if (set(graphs["graphs"]) != set(SITES) or len(holds) != 24 or len(commands) != 8
            or len(policies) != 104 or len(phase("learning_target")) != 104):
        raise ValueError("missing graph/command/actor trajectory")
    per_site = {}
    action_table = configuration()["actions_battery_pv_kw"]
    for site in SITES:
        graph = graphs["graphs"][site]
        spec = intake["sites"][site]
        if graph != spec["graph"]:
            raise ValueError("different electrical adjacency, nodes or device roles")
        actions = set()
        samples = []
        for slot,h in holds.items():
            r, actual = reports[slot]["data"][site], h["actual"][site]
            if (actual["veto"] or actual["action"] != r["action"] or r["action"] != h["actions"][site] or
                    r["battery_kw"] != actual["battery_kw"] or r["pv_kw"] != actual["pv_kw"] or
                    [r["p_kw"],r["q_kvar"]] != h["pcc"][site] or r["delivered_kw"] != h["delivered"][site] or
                    actual["end_local_s"] != slot-19 or abs(actual["delivered_kw"] - (spec["base_pcc"][0]-h["pcc"][site][0])) > 1.e-5):
                raise ValueError("feeder action, meter or local clock mismatch")
            used = h["used_slot"]
            if used is not None:
                if not reports[used]["arrival"] < h["write_s"]:
                    raise ValueError("premature feedback")
                source = holds[used]["pcc"][site]
                for j, base in enumerate(spec["base_pcc"]):
                    event = h["event_kw"] if site == "IEEE34" and j == 0 else 0.
                    delta = h["target"][site][j] - holds[20]["target"][site][j]
                    if abs(delta - (source[j]-base+event)) > 1.e-7:
                        raise ValueError("wrong port, sign or power unit")
            if r["consumed_command"] is None:
                continue
            c = commands[r["consumed_command"]]
            if (r["consumed_request_kw"] != c["data"][site] or c["arrival"] >= h["write_s"]
                    or not c["effective"] <= h["write_s"] < c["expiry"]):
                raise ValueError("command routing or lifetime")
            chosen = []
            for role, levels in (("battery",(0,4,8)),("pv",(0,2))):
                pick = policies[slot,site,role]
                if not pick["mask"][pick["action"]]:
                    raise ValueError("infeasible graph decision")
                chosen.append(levels[pick["action"]])
            if action_table[actual["action"]] != chosen:
                raise ValueError("graph actions differ from executed devices")
            actions.add(tuple(chosen))
            samples.append(actual["delivered_kw"])
        per_site[site] = dict(bus=ports[site], nodes=graph["nodes"], edges=graph["directed_phase_edges"],
                              delivered_range_kw=[min(samples), max(samples)], executed_settings=sorted(actions))
    if sha(initial_weights) != train["identity"]["weights"]:
        raise ValueError("wrong input checkpoint")
    saved = torch.load(initial_weights, weights_only=True)["weights"]
    after = torch.load(root/"updated.pt", weights_only=True)["weights"]
    model = UnifiedPolicy()
    for weights, digest in ((saved,train["before"]), (after,train["after"])):
        model.load_state_dict(weights)
        if state_digest(model) != digest:
            raise ValueError("weight fingerprint mismatch")
    l2 = {role:math.sqrt(sum((after[k]-v).double().square().sum().item() for k,v in saved.items()
                             if k.startswith(f"heads.{role}.actor."))) for role in roles}
    if not all(math.isclose(v,train["actor_l2"][role],rel_tol=1.e-5) and v>0 for role,v in l2.items()):
        raise ValueError("actor change disagrees with native receipt")
    return dict(source=train["identity"]["git"], phase_graphs=per_site, commission=gates, actor_change_l2=l2,
                counts=train["optimizer"]["samples"], optimizer_steps=len(train["optimizer"]["steps"]),
                nonforced_master=sum(sum(p["mask"])>1 for p in phase("policy") if p["role"]=="master"),
                raw_sha256=train["raw_sha256"], checkpoint_sha256=sha(root/"updated.pt"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run","weights","out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    dump(args.out, audit(args.run,args.weights))
