"""Replay only the A/B priority choice at slot 26 on the original native behavior code."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import subprocess

import torch

from research.lfc_dual_pcc.case_a_plant import CONFIG
from research.lfc_dual_pcc.case_a_runtime import native_episode
from research.lfc_dual_pcc.driver import dump, gates, report, setup, sha, state_digest
from research.lfc_dual_pcc.stage0 import CONFIG as WIRING
from research.lfc_dual_pcc.unified_marl import UnifiedCoordinator, UnifiedPolicy


SOURCE = "2b78e4ed031e3879067c44780a34c59b98994b72"
ORIGINAL_RAW = "8bec74c489b0a2a8f9f3dd1f6176b79c43fb5e74775940a3b1bdc3d33f8fc913"
PHASES = {"graphs", "policy", "dispatch", "telemetry", "hold", "native_frequency",
          "physical_native", "sensor_means"}


def rng_digest():
    return hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()


class WindowReplay(UnifiedCoordinator):
    def __init__(self, policy, cfg, arm):
        super().__init__(policy, cfg, False)
        self.arm = arm
        self.treatments = 0

    def decide(self, head, args, mask, slot, command, site=None):
        before = rng_digest()
        sampled = super().decide(head, args, mask, slot, command, site)
        executed = sampled
        if head == "master" and slot == 26:
            if mask != [True, True, False] or sampled != 0:
                raise ValueError("original 26 s legal support or behavior sample changed")
            executed = int(self.arm == "priority-B")
            self.treatments += int(executed != sampled)
        logits = self.model.heads[head].actor(*args)
        probs = logits.masked_fill(~torch.tensor(mask), -torch.inf).softmax(0)
        self.emit(dict(phase="draw", head=head, slot=slot, site=site, command=command,
                       rng_before=before, rng_after=rng_digest(), probabilities=probs.tolist(),
                       sampled=sampled, executed=executed))
        return executed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["baseline", "priority-B"])
    for name in ("original", "stage0", "mechanism", "reference", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    args.dry_run = False
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    if (subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != SOURCE
            or subprocess.check_output(["git", "status", "--porcelain"]).strip()
            or CONFIG.resolve().parents[2] != root.resolve() or sha(args.original) != ORIGINAL_RAW):
        raise ValueError("use the clean original behavior checkout and original native trace")
    original = [json.loads(line) for line in args.original.read_text().splitlines()]
    manifest = original[0]
    key = manifest["key"]
    cfg = json.loads(CONFIG.read_bytes())
    event = cfg["events"]["development"]
    if (key["git"] != SOURCE or key["frequency_hz"] != 60 or key["policy"] != "unified"
            or cfg["study"]["seed"] != manifest["seed"] or manifest["event"] != event
            or {k: version(k) for k in key["versions"]} != key["versions"]
            or [sha(p) for p in (CONFIG, WIRING, args.reference, args.mechanism)]
            != [key[k] for k in ("config", "wiring", "reference", "mechanism")]):
        raise ValueError("behavior environment or physics inputs differ")
    gates(args, cfg)
    cfg["phase_graph"] = True
    setup(manifest["seed"])
    policy = UnifiedPolicy()
    before = state_digest(policy)
    if before != manifest["before"]:
        raise ValueError("original pre-update behavior weights differ")
    controller = WindowReplay(policy, cfg, args.arm)
    expected = [r for r in original if r["phase"] in PHASES]
    args.out.mkdir(exist_ok=False)
    with report(args.out / "raw.jsonl") as write:
        write(dict(phase="manifest", arm=args.arm, git=SOURCE, harness_sha256=sha(Path(__file__)),
                   key=key, seed=manifest["seed"], event=event, before=before,
                   original_raw_sha256=ORIGINAL_RAW))
        seen = 0
        compare = True

        def emit(row):
            nonlocal seen, compare
            write(row)
            if row["phase"] not in PHASES:
                return
            if args.arm == "priority-B" and row["phase"] == "dispatch" and row["sequence"] == 26:
                compare = False
            if compare and json.loads(json.dumps(row, allow_nan=False)) != expected[seen]:
                raise ValueError(f"original trajectory mismatch at {row['phase']} record {seen}")
            seen += 1

        with torch.no_grad():
            native_episode(policy, cfg, "clock_graph", event, args.reference, manifest["seed"],
                           False, emit, coordinator=controller)
        after = state_digest(policy)
        if (seen != len(expected) or after != before
                or controller.treatments != int(args.arm == "priority-B")):
            raise ValueError("incomplete replay, changed weights or wrong treatment count")
        write(dict(phase="complete", after=after, physical_and_policy_rows=seen,
                   forced_decisions=controller.treatments))
    dump(args.out / "summary.json", dict(arm=args.arm, source=SOURCE, before=before,
                                        after=after, raw_sha256=sha(args.out / "raw.jsonl")))


if __name__ == "__main__":
    main()
