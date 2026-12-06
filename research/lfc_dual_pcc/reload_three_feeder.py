"""Reload the three-feeder joint checkpoint and measure a complete native development event."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess

import torch

from .audit_three_feeder import audit
from .case_a_runtime import native_episode
from .driver import dump, report, setup, sha, state_digest
from .three_ports import ThreePorts, configuration
from .unified_marl import UnifiedCoordinator, UnifiedPolicy


def replay(args):
    cfg = configuration()
    train = json.loads((args.training / "train.json").read_bytes())
    source = audit(args.training, args.parent)
    checkpoint = args.training / "updated.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["identity"] != train["identity"] or sha(args.reference) != train["identity"]["reference"]:
        raise ValueError("checkpoint lineage or native reference differs from training")
    setup(cfg["study"]["seed"])
    model = UnifiedPolicy()
    model.load_state_dict(saved["weights"], strict=True)
    model.eval().requires_grad_(False)
    restored = state_digest(model)
    if restored != saved["digest"] or restored != train["after"] or restored == train["before"]:
        raise ValueError("expected the updated joint policy")
    coordinator = UnifiedCoordinator(model, cfg, False)
    args.out.mkdir(parents=True, exist_ok=False)
    raw = args.out / "native.jsonl"
    event = cfg["events"]["development"]
    identity = dict(source_git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    config=cfg, checkpoint_sha256=sha(checkpoint), training_git=source["source"],
                    reference_sha256=sha(args.reference), ieee37_sha256=sha(args.ieee37),
                    seed=cfg["study"]["seed"], event=event, model_digest=restored)
    with report(raw) as emit, torch.inference_mode():
        emit(dict(phase="manifest", **identity))
        _, _, frames, trace, sensors, ref = native_episode(
            model, cfg, "unified", event, args.reference, cfg["study"]["seed"], False, emit,
            coordinator=coordinator, fleet=ThreePorts(args.ieee37))
        counts = Counter(row["trajectory"] for row in coordinator.records)
        if (dict(counts) != source["counts"] or state_digest(model) != restored
                or set(sensors) != set(cfg["sites"]) or any(len(x) != len(frames) for x in sensors.values())):
            raise ValueError("incomplete frozen-policy native evaluation")
        # Continuous elapsed holds and raw meters are retained to reproduce all gaps.
        short = {s: 0. for s in cfg["sites"]}
        consecutive = {s: 0 for s in short}
        longest = consecutive.copy()
        for h in frames:
            if h["slot"] < event["start"]:
                continue
            dt = h["end_s"] - h["write_s"]
            for s in short:
                a = h["actual"][s]
                if a["action"] != h["actions"][s] or a["pcc"] != h["pcc"][s] or a["delivered_kw"] != h["delivered"][s]:
                    raise ValueError("device execution or PCC readback differs")
                gap = max(0., h["request"][s] - a["delivered_kw"])
                short[s] += gap * dt / 3.6
                consecutive[s] = consecutive[s] + 1 if gap > cfg["gates"]["power_abs_kw"] else 0
                longest[s] = max(longest[s], consecutive[s])
        if max(longest.values()) < 2:
            raise ValueError("no feeder showed sustained underdelivery on the development event")
        emit(dict(phase="complete", model_digest=restored))
    start = next(h["write_s"] for h in frames if h["slot"] == event["start"])
    dump(args.out / "replay.json", dict(identity=identity, historical_training=source, policy_calls=dict(counts),
         native_holds=len(frames), native_frequency_samples=len(trace), stable_reference_hz=ref,
         event_nadir_hz=min(v for t, v in trace if start <= t <= cfg["clock"]["stop_s"]),
         undelivered_wh=short, consecutive_shortage_holds=longest, native_sha256=sha(raw)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "parent", "reference", "ieee37", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    replay(p.parse_args())


if __name__ == "__main__":
    main()
