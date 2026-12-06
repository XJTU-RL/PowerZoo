"""One frozen priority intervention on the same three-feeder development event."""
import argparse
import json
from pathlib import Path
import subprocess

import torch

from research.lfc_dual_pcc.case_a_runtime import native_episode
from research.lfc_dual_pcc.driver import dump, report, setup, sha, state_digest
from research.lfc_dual_pcc.three_ports import SITES, ThreePorts, configuration
from research.lfc_dual_pcc.unified_marl import UnifiedCoordinator, UnifiedPolicy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run","reference","weights","ieee37","out"):
        p.add_argument("--"+key, required=True, type=Path)
    args = p.parse_args()
    factual = json.loads((args.run/"train.json").read_bytes())
    origin = args.run/"train.jsonl"
    identity = factual["identity"]
    if (sha(origin) != factual["raw_sha256"] or sha(args.reference) != identity["reference"]
            or sha(args.weights) != identity["weights"]
            or subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip() != identity["git"]
            or subprocess.check_output(["git","status","--porcelain"]).strip()):
        raise ValueError("requires original clean execution checkout, checkpoint, physics and trace")
    rows = [json.loads(l) for l in origin.read_text().splitlines()]
    order = [r for r in rows if r["phase"] == "policy"]
    decisions = {d["slot"]:d for d in order if d["role"] == "master"}
    # Predeclared selection uses pre-action information only, never realized delivery.
    choice = next((c for c in rows if c["phase"] == "dispatch" and c["demand_kw"] >= 1.
                   and sum(decisions[c["sequence"]]["mask"]) >= 2), None)
    if choice is None:
        raise ValueError("no nontrivial discretionary window on the development event")
    slot = choice["sequence"]
    cfg = configuration()
    setup(cfg["study"]["seed"])
    model = UnifiedPolicy()
    model.load_state_dict(torch.load(args.weights,weights_only=True)["weights"])
    if state_digest(model) != factual["before"]:
        raise ValueError("behavior weights mismatch")
    # Original policy makes one CPU Categorical.sample per recorded head. Mirror
    # its multinomial draw shapes on a separate generator; probability changes
    # may alter the index but must not shift the random stream for later heads.
    stream = torch.Generator().set_state(torch.get_rng_state())
    class Intervention(UnifiedCoordinator):
        calls = 0
        def decide(self, head, args, mask, k, command, site=None):
            expected = order[self.calls]
            self.calls += 1
            if (head,site,k,command,len(mask)) != tuple(expected[t] for t in ("role","site","slot","command")) + (len(expected["mask"]),):
                raise ValueError("draw sequence changed")
            a = super().decide(head, args, mask, k, command, site)
            torch.multinomial(torch.ones(1, len(expected["mask"])), 1, replacement=True, generator=stream)
            if not torch.equal(stream.get_state(), torch.get_rng_state()):
                raise ValueError("categorical draw stream changed")
            if head == "master" and k == slot:
                if a != expected["action"] or mask != expected["mask"]:
                    raise ValueError("different pretreatment sample or support")
                active = [i for i, allowed in enumerate(mask) if allowed]
                return active[(active.index(a)+1)%len(active)]
            return a
    ctrl = Intervention(model, cfg, False)
    compare = True
    seen = 1  # original manifest
    rows_by_slot = {f["slot"]: f for f in factual["holds"]}
    args.out.mkdir(exist_ok=False)
    with report(args.out/"raw.jsonl") as write:
        def emit(r):
            nonlocal seen, compare
            write(r)
            if r["phase"] == "dispatch" and r["sequence"] == slot:
                if not all(choice[k] == r[k] for k in choice if k not in ("data","favored")) or choice["data"] == r["data"]:
                    raise ValueError("invalid priority intervention")
                compare = False
            if compare and json.loads(json.dumps(r)) != rows[seen]:
                raise ValueError(f"physical or policy prefix mismatch at {seen}")
            seen += 1
        with torch.no_grad():
            _,_,holds,trace,sensors,_ = native_episode(model,cfg,"unified",cfg["events"]["development"],
                args.reference,cfg["study"]["seed"],False,emit,coordinator=ctrl,fleet=ThreePorts(args.ieee37))
    if state_digest(model) != factual["before"] or ctrl.calls != len(order):
        raise ValueError("weights or sample count changed")
    command = next(c for c in ctrl.commands if c.sequence == slot)
    result = []
    if any([h["slot"], h["write_s"], h["end_s"], h["event_kw"]] !=
           [f["slot"], f["write_s"], f["end_s"], f["event_kw"]] for h,f in zip(holds, factual["holds"], strict=True)):
        raise ValueError("different exogenous trajectory")
    for h in holds:
        if h["slot"] not in (slot+1,slot+2):
            continue
        f = rows_by_slot[h["slot"]]
        if (h["write_s"],h["event_kw"]) != (f["write_s"], f["event_kw"]):
            raise ValueError("mismatched event or clock")
        consumer = next(x for x in holds if x["used_slot"] == h["slot"])
        for site in SITES:
            result.append(dict(slot=h["slot"],site=site,targets=[f["request"][site],h["request"][site]],
                               actions=[f["actions"][site],h["actions"][site]], delivered=[f["delivered"][site],h["delivered"][site]],
                               pcc=[f["pcc"][site],h["pcc"][site]], receiver_slot=consumer["slot"],
                               receiver=[factual["sensors"][site][consumer["slot"]-20],sensors[site][consumer["slot"]-20]]))
    dump(args.out/"pair.json",dict(identity=identity, slot=slot, source_raw_sha256=sha(origin),
         alternative_raw_sha256=sha(args.out/"raw.jsonl"),before=factual["before"],after=state_digest(model), decisions=ctrl.calls,
         effective=command.effective, expiry=command.expiry, original_priority=choice["favored"],
         original_targets=choice["data"], alternative_targets=command.data, observations=result))


if __name__ == "__main__":
    main()
