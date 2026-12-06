"""Admit held-out evaluation after all nine native training histories have closed."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

from .driver import sha
from .run_study import read_receipt
from .study_design import DESIGN, read_design, scenario


def admit(root, design, revision):
    groups = [(arm, seed, root / "train" / arm / str(seed))
              for arm in design["learning_arms"] for seed in design["seed_ids"]]
    if any(not (run / "complete.json").is_file() for _, _, run in groups):
        return False
    with (root / "admission.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        receipt_file = root / "evaluation-admission.json"
        common = dict(source_git=revision, design_sha256=sha(DESIGN),
                      weights_sha256=design["joint_checkpoint_sha256"],
                      reference_sha256=design["reference_sha256"])
        if receipt_file.is_file():
            record = json.loads(receipt_file.read_bytes())
            if record["identity"] != common or len(record["histories"]) != len(groups):
                raise ValueError("incompatible training admission receipt")
            return True
        frozen = None
        histories = []
        for arm, seed, run in groups:
            end = json.loads((run / "complete.json").read_bytes())
            if (any(end[k] != v for k, v in common.items()) or end["arm"] != arm or end["seed"] != seed
                    or end["split"] != "train" or end["episodes"] != design["train_episodes"]):
                raise ValueError(f"invalid completion receipt for {arm}/{seed}")
            initial = dict(**common, arm=arm, seed=seed, ieee37_sha256=end["ieee37_sha256"])
            previous = design["joint_checkpoint_sha256"]
            interventions = changed = 0
            for i in range(design["train_episodes"]):
                case = scenario(design, "train", i, seed)
                r = read_receipt(run / f"{i:04d}", dict(**initial, case=case, parent_sha256=previous))
                update = r["update"]
                if (update["optimizer_steps"] != design["epochs"] or update["slow_decisions"] != 16
                        or update["fast_samples"] != 192 or len(r["metrics"]) != design["native_branches_per_update"]
                        or not all(m["constraint_coverage_complete"] and m["dispatch_verified"] for m in r["metrics"])
                        or update["paired_credit_enabled"] != (arm in ("full", "no_feedback"))):
                    raise ValueError(f"native data, optimizer, or credit budget mismatch at {arm}/{seed}/{i}")
                if frozen is None:
                    frozen = r["frozen"]
                if r["frozen"] != frozen:
                    raise ValueError("inconsistent frozen local controllers")
                interventions += update["pair"]["realized_focus"] is not None
                changed += update["pair"]["focus_actions_differ"]
                previous = r["checkpoint_sha256"]
            if previous != end["final_training_checkpoint"] or end["frozen"] != frozen:
                raise ValueError("training head or frozen local weights changed")
            histories.append(dict(arm=arm, seed=seed, final_checkpoint_sha256=previous,
                                  focal_opportunities=interventions, actual_priority_changes=changed))
        temporary = root / ".evaluation-admission.tmp"
        temporary.write_text(json.dumps(dict(identity=common, frozen=frozen, histories=histories),
                                        indent=2, allow_nan=False) + "\n")
        temporary.replace(receipt_file)
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    while not admit(args.root, read_design(), revision):
        if args.once:
            raise SystemExit(3)
        time.sleep(60)


if __name__ == "__main__":
    main()
