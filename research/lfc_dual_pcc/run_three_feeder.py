"""Bounded three-port commissioning and one native stochastic PPO update."""
import argparse
import json
import math
from pathlib import Path
import subprocess

import torch

from .case_a_runtime import native_episode
from .clock_graph import update
from .driver import dump, report, setup, sha, state_digest
from .three_ports import ThreePorts, PortProbe, SITES, PULSES, configuration, intake
from .unified_marl import UnifiedPolicy, UnifiedCoordinator


def commission(quiet, active):
    checks = []
    for site, first in PULSES.items():
        for axis, consumer in ((0, first+3), (1, 35+3*SITES.index(site))):
            i = consumer - 20
            h, neutral = active["holds"][i], quiet["holds"][i]
            src = active["holds"][i-2]
            if not (src["slot"] == h["used_slot"] and src["arrival_s"] < h["write_s"]
                    and [h["write_s"], h["end_s"]] == [neutral["write_s"], neutral["end_s"]]):
                raise ValueError("transport or paired clock")
            deltas = {}
            for port in SITES:
                expected = [x-y for x,y in zip(h["target"][port], neutral["target"][port])]
                actual = [x-y for x,y in zip(active["sensors"][port][i], quiet["sensors"][port][i])]
                if max(abs(x-y) for x,y in zip(actual,expected)) > 1.5:
                    raise ValueError(f"{site}/{axis} port {port} physical P/Q mismatch {actual} vs {expected}")
                if port == site:
                    if abs(expected[axis]) < 3. or actual[axis]/expected[axis] < .65:
                        raise ValueError("undetected diagonal response")
                    if axis == 0 and (src["actions"][site] != 2 or src["request"][site] != 4.
                                      or abs(src["delivered"][site] + expected[0]) > .01):
                        raise ValueError("native DER command, execution or PCC mismatch")
                elif abs(actual[axis]) > 1.5:
                    raise ValueError("unselected port moved")
                deltas[port] = dict(expected_kw_kvar=expected, measured_kw_kvar=actual)
            checks.append(dict(source=site, quantity=("DER-P", "port-Q")[axis], source_slot=src["slot"] if axis==0 else consumer,
                               receiver_slot=consumer, delta=deltas))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("intake","quiet","pulse","train"))
    for name in ("ieee37","reference","weights","out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    cfg, fleet = configuration(), ThreePorts(args.ieee37)
    git = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    identity = dict(git=git, reference=sha(args.reference), weights=sha(args.weights))
    root = args.out
    root.mkdir(exist_ok=True)
    if args.mode == "intake":
        dump(root/"intake.json",dict(identity=identity, sites=intake(fleet,cfg,args.reference)))
        return
    def prior(name):
        obj = json.loads((root/f"{name}.json").read_bytes())
        if obj["identity"] != identity:
            raise ValueError("incompatible prior receipt")
        return obj
    prior("intake")
    if args.mode == "pulse":
        quiet = prior("quiet")
    if args.mode == "train" and len(prior("pulse")["commission"]) != 6:
        raise ValueError("three independent metered P/Q branches required")
    setup(cfg["study"]["seed"])
    model = UnifiedPolicy()
    saved = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["weights"])
    before = state_digest(model)
    if before != saved["digest"] or saved["key"]["policy"] != "unified":
        raise ValueError("unexpected source weights")
    training = args.mode == "train"
    ctrl = UnifiedCoordinator(model, cfg, False) if training else PortProbe(args.mode == "pulse")
    event = dict(cfg["events"]["development"])
    if not training:
        event["kw"] = 0.
    raw = root / f"{args.mode}.jsonl"
    with report(raw) as emit:
        emit(dict(phase="manifest", identity=identity, event=event, seed=cfg["study"]["seed"], before=before,
                  wiring="IEEE34/Bus8, IEEE13/Bus6, IEEE37/Bus5", frequency_hz=60))
        with torch.no_grad():
            _,_,frames,trace,sensors,ref = native_episode(model,cfg,"unified",event,args.reference,
                cfg["study"]["seed"],False,emit,coordinator=ctrl,fleet=fleet)
        if abs(trace[0][0]) > 1.e-8 or abs(trace[0][1]-60) > .01:
            raise ValueError("nominal frequency")
        holds = [{k: h[k] for k in ("slot","used_slot","write_s","end_s","arrival_s","event_kw","request",
                                     "actions","delivered","pcc","target")} for h in frames]
        for h in frames:
            if any(r["end_local_s"] != h["slot"]-19 for r in h["actual"].values()):
                raise ValueError("local clocks disagree with physical holds")
        result = dict(identity=identity, mode=args.mode, before=before, holds=holds, sensors=sensors)
        if args.mode == "pulse":
            result["commission"] = commission(quiet,result)
        if training:
            grouped = ctrl.returns(frames, trace, ref)
            steps = update(model, grouped, cfg["study"]["learning_rate"])
            counts = steps["samples"]
            if counts != {"master":8, **{f"{role}/{s}":16 for role in ("battery","pv") for s in SITES}}:
                raise ValueError("incomplete aligned PPO trajectories")
            change = {h: math.sqrt(sum(v*v for k,v in steps["deltas"].items() if k.startswith(f"heads.{h}.actor.")))
                      for h in model.heads}
            if not all(v > 0 for v in change.values()):
                raise ValueError("actor did not update")
            result.update(actor_l2=change, optimizer=steps, after=state_digest(model))
            with (root/"updated.pt").open("xb") as handle:
                torch.save(dict(weights=model.state_dict(), digest=result["after"], identity=identity),handle)
            restored = UnifiedPolicy()
            restored.load_state_dict(torch.load(root/"updated.pt", weights_only=True)["weights"])
            if state_digest(restored) != result["after"]:
                raise ValueError("weight readback")
        emit(dict(phase="complete", mode=args.mode))
    dump(root/f"{args.mode}.json",dict(raw_sha256=sha(raw), **result))


if __name__ == "__main__":
    main()
