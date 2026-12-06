"""Run or resume one pinned study arm, saving native episodes and optimizer state atomically."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import multiprocessing
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import torch

from .case_a_runtime import native_episode
from .driver import dump, setup, sha, state_digest
from .study_design import DESIGN, apply_limit, read_design, scenario
from .study_metrics import score_episode
from .paired_policy import (PairedCoordinator, PairedPolicy, make_paired_optimizer, pack_branch,
                            unpack_branch, update_paired)
from .three_ports import ThreePorts, configuration
from .unified_marl import UnifiedPolicy


class ScheduledCoordinator(PairedCoordinator):
    def dispatch(self, slot, now, freq_time, error, plants):
        # Local hardware availability changes at this fast tick. Already in-flight
        # reports continue to carry the state actually measured at their timestamps.
        apply_limit(self.cfg, self.case, slot)
        return super().dispatch(slot, now, freq_time, error, plants)


def frozen(model):
    return {role: state_digest(model.heads[role]) for role in ("battery", "pv")}


def file_hash(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1048576), b""):
            h.update(chunk)
        return h.hexdigest()


def load_checkpoint(path, model, optimizer=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["weights"], strict=True)
    if state_digest(model) != state["model_digest"]:
        raise ValueError(f"invalid weights in {path}")
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    return state


def read_receipt(root, identity):
    doc = json.loads((root / "receipt.json").read_bytes())
    if doc["identity"] != identity:
        raise ValueError(f"inconsistent native episode identity: {root}")
    training = identity["case"]["split"] == "train"
    expected = {"branch-a.jsonl.gz", "branch-b.jsonl.gz"} if training else {"native.jsonl.gz"}
    if set(doc["raw_hashes"]) != expected or any(
            file_hash(root / name) != digest for name, digest in doc["raw_hashes"].items()):
        raise ValueError(f"native trace checksum mismatch: {root}")
    if training and (file_hash(root / "policy.pt") != doc["checkpoint_sha256"]
                     or file_hash(root / "update.json") != doc["update_sha256"]):
        raise ValueError(f"checkpoint or paired update checksum mismatch: {root}")
    return doc


def physical_branch(args, design, identity, source_weights, frozen_heads, raw, branch):
    """Each call constructs three native DSS contexts and a fresh MATLAB engine."""
    case = identity["case"]
    cfg = configuration()
    cfg["minimum_request_kw"] = design["minimum_request_kw"]
    if cfg["clock"]["stop_s"] != design["observational_horizon_s"]:
        raise ValueError("inconsistent observation horizon")
    cfg["disturbance_site"] = case["disturbance_site"]
    training = case["split"] == "train"
    setup(case["episode_seed"])
    model = PairedPolicy(UnifiedPolicy(), args.seed)
    model.load_state_dict(torch.load(io.BytesIO(source_weights), map_location="cpu", weights_only=True))
    model.eval()
    before = state_digest(model)
    if frozen(model) != frozen_heads:
        raise ValueError("wrong fast checkpoint in native branch")
    ctrl = ScheduledCoordinator(model, cfg, args.arm, case["episode_seed"], greedy_master=not training,
                                focus_slot=case.get("earliest_focus_slot"), branch=branch)
    ctrl.case = case
    dispatches = []
    policy_rows = []
    with (raw.open("xb") as binary,
          gzip.GzipFile(filename="", mode="wb", fileobj=binary, compresslevel=2, mtime=0) as compressed,
          io.TextIOWrapper(compressed, encoding="utf-8") as f):
        def emit(row):
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            if row["phase"] == "dispatch":
                dispatches.append(row)
            elif row["phase"] == "policy":
                policy_rows.append(row)
        emit(dict(phase="manifest", identity=identity, branch=branch, model_before=before,
                  frozen=frozen_heads, config=cfg))
        with torch.no_grad():
            _, _, frames, trace, sensors, ref = native_episode(
                model, cfg, "unified", case["event"], args.reference, case["episode_seed"], not training,
                emit, coordinator=ctrl, fleet=ThreePorts(args.ieee37))
        if (len(frames) != 24 or len(dispatches) != len(cfg["window_slots"])
                or set(sensors) != set(cfg["sites"]) or any(len(x) != len(frames) for x in sensors.values())):
            raise ValueError("missing native port, meter, or slow command")
        for frame in frames:
            for site in cfg["sites"]:
                a = frame["actual"][site]
                if (frame["actions"][site] != a["action"] or frame["pcc"][site] != a["pcc"]
                        or frame["delivered"][site] != a["delivered_kw"] or a["veto"]):
                    raise ValueError("native PCC or device action mismatch")
            if case["limit_start"] <= frame["slot"] < case["limit_stop"]:
                actual_battery = frame["actual"][case["limited_site"]]["battery_kw"]
                if any(abs(p) > cfg["gates"]["power_abs_kw"] for p in actual_battery):
                    raise ValueError("battery delivered through the declared unavailability")
        metrics = score_episode(frames, trace, ref, case["event"], cfg, dispatches=dispatches)
        if not metrics["constraint_coverage_complete"] or state_digest(model) != before:
            raise ValueError("missing native measurements or mutated behavior policy")
        emit(dict(phase="complete", model_after=before, metrics=metrics))
    if not training:
        return dict(metrics=metrics)
    return dict(tape=pack_branch(ctrl), cfg=cfg, frames=frames, trace=trace, sensors=sensors, ref=ref,
                metrics=metrics, policies=policy_rows)


def check_physical_pair(left, right, focus):
    a, b = left["frames"], right["frames"]
    if (left["ref"] != right["ref"] or len(a) != len(b)
            or [x["event_kw"] for x in a] != [x["event_kw"] for x in b]):
        raise ValueError("mismatched physical event or reference")
    keys = ("role", "site", "slot")
    saw_intervention = False
    same_focus_action = True
    for p, q in zip(left["policies"], right["policies"], strict=True):
        if any(p[k] != q[k] for k in keys):
            raise ValueError("policy draws in different native slots")
        focal = p["role"] == "master" and p["slot"] == focus
        if focal:
            saw_intervention = True
            same_focus_action = p["action"] == q["action"]
        elif p["uniform"] != q["uniform"]:
            raise ValueError("nonfocal branches consumed different uniforms")
        if (not saw_intervention or (saw_intervention and same_focus_action)) and p["action"] != q["action"]:
            raise ValueError("actions diverged without a focal allocation change")
    if saw_intervention != (focus is not None):
        raise ValueError("missing or unexpected focal decision")
    # A new allocation can first operate on a local device one fast tick later.
    prefix = len(a) if same_focus_action else sum(h["slot"] <= focus for h in a)
    if a[:prefix] != b[:prefix] or any(left["sensors"][s][:prefix] != right["sensors"][s][:prefix]
                                       for s in left["sensors"]):
        raise ValueError("physical state or receiving meter diverged before intervention")
    cutoff = a[prefix - 1]["end_s"]
    if [x for x in left["trace"] if x[0] <= cutoff] != [x for x in right["trace"] if x[0] <= cutoff]:
        raise ValueError("native frequency prefix differs")
    return dict(focus_slot=focus, action_changed=not same_focus_action, identical_prefix_holds=prefix,
                local_actions_changed=any(x["actions"] != y["actions"] for x, y in zip(a, b)),
                maximum_frequency_difference_hz=max(abs(x[1] - y[1]) for x,y in
                                                    zip(left["trace"], right["trace"], strict=True)))


def run_one(args, design, model, optimizer, identity, frozen_heads, directory, workers):
    training = identity["case"]["split"] == "train"
    weights = io.BytesIO()
    torch.save(model.state_dict(), weights)
    common = (args, design, identity, weights.getvalue(), frozen_heads)
    before = state_digest(model)
    begin = time.monotonic()
    update = pair = None
    ckpt = None
    if training:
        names = ["branch-a.jsonl.gz", "branch-b.jsonl.gz"]
        futures = [workers.submit(physical_branch, *common, directory / name, i)
                   for i, name in enumerate(names)]
        branches = [f.result() for f in futures]
        ctrl = [unpack_branch(model, x["cfg"], x["tape"]) for x in branches]
        focus = ctrl[0].realized_focus
        if ctrl[1].realized_focus != focus:
            raise ValueError("physical branches chose different intervention times")
        pair = check_physical_pair(*branches, focus)
        learning_rows = []
        for i, obj in enumerate(ctrl):
            obj.emit = lambda row, idx=i: learning_rows.append(dict(branch=idx, **row))
        a, b = branches
        model.train()
        update = update_paired(ctrl[0], a["frames"], a["trace"], a["ref"],
                               ctrl[1], b["frames"], b["trace"], b["ref"],
                               optimizer, epochs=design["epochs"])
        dump(directory / "update.json", dict(identity=identity, pair=pair, update=update, rows=learning_rows))
        after = state_digest(model)
        ckpt = directory / "policy.pt"
        torch.save(dict(weights=model.state_dict(), optimizer=optimizer.state_dict(), model_digest=after,
                        identity=identity, model_before=before, frozen=frozen_heads), ckpt)
        metrics = [x["metrics"] for x in branches]
    else:
        names = ["native.jsonl.gz"]
        metrics = physical_branch(*common, directory / names[0], 0)["metrics"]
        after = state_digest(model)
    if frozen(model) != frozen_heads or (not training and after != before):
        raise ValueError("frozen evaluation or fast parameters changed")
    receipt = dict(identity=identity, model_before=before, model_after=after, frozen=frozen_heads,
                   update=update, pair=pair, metrics=metrics, seconds=time.monotonic()-begin,
                   raw_hashes={name: file_hash(directory / name) for name in names},
                   update_sha256=file_hash(directory / "update.json") if training else None,
                   checkpoint_sha256=file_hash(ckpt) if ckpt else None)
    dump(directory / "receipt.json", receipt)
    return receipt


def run_arm(args):
    design = read_design()
    train = args.split == "train"
    if args.arm not in design["learning_arms" if train else "evaluation_arms"] or args.seed not in design["seed_ids"]:
        raise ValueError("unregistered arm, split, or seed")
    if sha(args.weights) != design["joint_checkpoint_sha256"] or sha(args.reference) != design["reference_sha256"]:
        raise ValueError("physics reference or joint checkpoint differs from preregistration")
    code = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=normal"]).strip():
        raise ValueError("study requires a clean source worktree")
    if not train:
        from .await_training import admit
        if not admit(args.out, design, code):
            raise ValueError("all registered paired training histories must close before held-out evaluation")
    setup(args.seed)
    base = UnifiedPolicy()
    init = torch.load(args.weights, map_location="cpu", weights_only=True)
    base.load_state_dict(init["weights"], strict=True)
    if state_digest(base) != init["digest"]:
        raise ValueError("invalid joint checkpoint")
    model = PairedPolicy(base, args.seed)
    heads = frozen(base)
    if frozen(model) != heads:
        raise ValueError("invalid shared fast checkpoint")
    opt = make_paired_optimizer(model, design["lr"]) if train else None
    run = args.out / args.split / args.arm / str(args.seed)
    run.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) if train else nullcontext()
    with (run / "runner.lock").open("a+") as lock, pool as workers:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("the same study arm and seed is already active")
        common = dict(source_git=code, design_sha256=sha(DESIGN), weights_sha256=sha(args.weights),
                      reference_sha256=sha(args.reference), ieee37_sha256=sha(args.ieee37), seed=args.seed, arm=args.arm)
        previous = design["joint_checkpoint_sha256"]
        if not train and args.arm != "rule":
            final_index = design["train_episodes"] - 1
            parent = args.out / "train" / args.arm / str(args.seed) / f"{final_index:04d}"
            previous_dir = parent.parent / f"{final_index - 1:04d}"
            previous_digest = sha(previous_dir / "policy.pt") if final_index else previous
            parent_id = dict(**common, case=scenario(design, "train", final_index, args.seed), parent_sha256=previous_digest)
            receipt = read_receipt(parent, parent_id)
            state = load_checkpoint(parent / "policy.pt", model)
            if state["identity"] != parent_id or frozen(model) != heads:
                raise ValueError("incompatible final evaluation checkpoint")
            previous = receipt["checkpoint_sha256"]
        total = design["train_episodes"] if train else len(design["test_panels_kw"][args.split]) * len(design["sites"])**2
        count = total if args.until is None else args.until
        if not 1 <= count <= total:
            raise ValueError("episode count out of range")
        for i in range(count):
            identity = dict(**common, case=scenario(design, args.split, i, args.seed), parent_sha256=previous)
            final = run / f"{i:04d}"
            if final.is_dir():
                receipt = read_receipt(final, identity)
                if state_digest(model) != receipt["model_before"]:
                    raise ValueError("resume input policy differs from the previous rollout")
                if train:
                    state = load_checkpoint(final / "policy.pt", model, opt)
                    if state["identity"] != identity or frozen(model) != heads:
                        raise ValueError("resume lineage mismatch")
            else:
                # Retain failed attempts for diagnosis and use a fresh directory on retries.
                work = Path(tempfile.mkdtemp(prefix=f".{i:04d}-", dir=run))
                receipt = run_one(args, design, model, opt, identity, heads, work, workers)
                os.rename(work, final)
                print(f"{args.split} {args.arm} {args.seed} {i+1}/{total} "
                      f"{receipt['seconds']:.1f}s {next(iter(receipt['raw_hashes'].values()))[:12]}", flush=True)
            if train:
                previous = receipt["checkpoint_sha256"]
        if count == total and not (run / "complete.json").exists():
            dump(run / "complete.json", dict(**common, split=args.split, episodes=total, frozen=heads,
                                             final_training_checkpoint=previous if train or args.arm != "rule" else None))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=("train", "primary", "replication"))
    p.add_argument("arm", choices=("rule", "ppo", "full", "no_feedback"))
    p.add_argument("seed", type=int)
    p.add_argument("--until", type=int, help="run the registered prefix, preserving exact training state on resume")
    for name in ("out", "ieee37", "reference", "weights"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    for name in ("out", "ieee37", "reference", "weights"):
        setattr(args, name, getattr(args, name).resolve())
    run_arm(args)


if __name__ == "__main__":
    main()
