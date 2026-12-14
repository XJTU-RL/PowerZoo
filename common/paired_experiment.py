"""Paired, on-policy rollouts with independent simulators and resumable updates.

The algorithm owns the allocation, action distributions, scoring and update.
The runner owns process lifetime, shared random-stream checks and atomic receipts.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import gzip
import io
import json
import math
import multiprocessing
import os
import re
from pathlib import Path
import tempfile
import time
from typing import Callable, Protocol


class PairedAlgorithm(Protocol):
    """Callbacks run in isolated CPU workers; only update may change model state."""

    def frozen(self, model) -> dict:
        """Digests of all heads which must not change during the experiment."""
        ...

    def rollout(self, weights: bytes, case: dict, branch: int, emit: Callable) -> dict:
        """Build fresh policy and physical sessions; return meters, metrics and tape."""
        ...

    def update(self, model, optimizer, left: dict, right: dict, emit: Callable) -> dict:
        """Apply one on-policy update from the two checked branches."""
        ...


def keyed_uniform(seed, slot, site, role):
    """Fixed streams indexed by physical decisions, independent of action order."""
    key = json.dumps([int(seed), int(slot), site, role], separators=(",", ":")).encode()
    return (int.from_bytes(sha256(key).digest()[:8], "big") >> 11) / 2**53


def digest_file(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def model_digest(model):
    digest = sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _json(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, sort_keys=True, allow_nan=False, ensure_ascii=False)


def _canonical(obj):
    return json.dumps(
        obj, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


@contextmanager
def _exclusive(directory):
    """Prevent two drivers from advancing a checkpoint chain simultaneously."""
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "runner.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_physical_pair(left, right, focus):
    """Reject mismatched exogenous inputs, streams, or pre-intervention meters."""
    a, b = left["frames"], right["frames"]
    if not a or not left["trace"] or not left["policies"] or not left["sensors"]:
        raise ValueError("missing branch evidence")
    if [h["slot"] for h in a] != [h["slot"] for h in b]:
        raise ValueError("different hold times")
    if not set(left["sensors"]) == set(right["sensors"]) == set(a[0]["actions"]):
        raise ValueError("different sensor inventories")
    for run in (left, right):
        if any(len(series) != len(a) for series in run["sensors"].values()):
            raise ValueError("missing sensor sample")
        if any(not math.isfinite(t) or not math.isfinite(hz) for t, hz in run["trace"]):
            raise ValueError("invalid frequency")
    if [t for t, _ in left["trace"]] != [t for t, _ in right["trace"]]:
        raise ValueError("different frequency clocks")
    if (
        left["ref"] != right["ref"]
        or len(a) != len(b)
        or [x["event_kw"] for x in a] != [x["event_kw"] for x in b]
    ):
        raise ValueError("mismatched physical event or reference")
    keys = ("role", "site", "slot")
    saw_intervention = False
    same_focus_action = True
    for p, q in zip(left["policies"], right["policies"], strict=True):
        if any(p[k] != q[k] for k in keys):
            raise ValueError("policy draws in different native slots")
        focal = p["role"] == "master" and p["slot"] == focus
        if focal:
            if saw_intervention or focus not in {h["slot"] for h in a}:
                raise ValueError("invalid focal slot")
            saw_intervention = True
            same_focus_action = p["action"] == q["action"]
        elif p["uniform"] != q["uniform"]:
            raise ValueError("nonfocal branches consumed different uniforms")
        if (not saw_intervention or (saw_intervention and same_focus_action)) and p[
            "action"
        ] != q["action"]:
            raise ValueError("actions diverged without a focal allocation change")
    if saw_intervention != (focus is not None):
        raise ValueError("missing or unexpected focal decision")
    # A new allocation can first operate on a local device one fast tick later.
    prefix = len(a) if same_focus_action else sum(h["slot"] <= focus for h in a)
    if a[:prefix] != b[:prefix] or any(
        left["sensors"][s][:prefix] != right["sensors"][s][:prefix]
        for s in left["sensors"]
    ):
        raise ValueError(
            "physical state or receiving meter diverged before intervention"
        )
    cutoff = a[prefix - 1]["end_s"]
    if [x for x in left["trace"] if x[0] <= cutoff] != [
        x for x in right["trace"] if x[0] <= cutoff
    ]:
        raise ValueError("native frequency prefix differs")
    return dict(
        focus_slot=focus,
        action_changed=not same_focus_action,
        identical_prefix_holds=prefix,
        local_actions_changed=any(x["actions"] != y["actions"] for x, y in zip(a, b)),
        maximum_frequency_difference_hz=max(
            abs(x[1] - y[1]) for x, y in zip(left["trace"], right["trace"], strict=True)
        ),
    )


def _branch(algorithm, weights, identity, before, frozen, path, index, provenance):
    from evaluation.lfc_artifacts import save_episode

    case = identity["case"]
    with (
        path.open("xb") as raw,
        gzip.GzipFile(
            filename="", fileobj=raw, mode="wb", compresslevel=2, mtime=0
        ) as stream,
    ):

        def emit(record):
            stream.write(
                json.dumps(record, allow_nan=False, separators=(",", ":")).encode()
                + b"\n"
            )

        emit(
            dict(
                phase="manifest",
                identity=identity,
                branch=index,
                model_before=before,
                frozen=frozen,
                provenance=provenance,
            )
        )
        result = algorithm.rollout(weights, case, index, emit)
        if result["model_digest"] != before or result["frozen"] != frozen:
            raise ValueError("branch used the wrong policy or changed its weights")
        emit(dict(phase="complete", model_after=before, metrics=result["metrics"]))

    # Keep the full trace once per training branch in the registered gzip format.
    # Held-out rollouts also expose the portable data-only replay contract.
    if case["split"] != "train":
        save_episode(
            path.parent / "replay",
            frames=result["frames"],
            trace=result["trace"],
            sensors=result["sensors"],
            reference_hz=result["ref"],
            metrics=result["metrics"],
            provenance=provenance,
        )
    return result


class Experiment:
    """Run one arm and seed, retrying only from a verified checkpoint boundary."""

    def __init__(
        self,
        algorithm: PairedAlgorithm,
        model,
        *,
        output,
        identity,
        provenance,
        optimizer=None,
        workers=2,
    ):
        if workers not in (1, 2):
            raise ValueError("one or two spawn workers required")
        self.algorithm = algorithm
        self.model = model
        self.output = Path(output)
        self.identity = json.loads(_canonical(identity))
        self.provenance = json.loads(_canonical(provenance))
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", self.identity["arm"])
            or type(self.identity["seed"]) is not int
        ):
            raise ValueError("invalid arm or seed")
        self.optimizer = optimizer
        self.workers = workers
        self.frozen = algorithm.frozen(model)
        self.initial_digest = model_digest(model)
        self._restored = None

    def train(self, cases, *, until=None):
        if self.optimizer is None:
            raise ValueError("training needs an optimizer")
        return self._run("train", list(cases), self.identity["weights_sha256"], until)

    def evaluate(self, cases, *, checkpoint_sha256, until=None):
        cases = list(cases)
        if not cases or cases[0]["split"] == "train":
            raise ValueError("evaluation requires a held-out split")
        return self._run(cases[0]["split"], cases, checkpoint_sha256, until)

    def restore(self, path, *, expected_sha256, identity, optimizer=False):
        """Restore a registered parent, checking bytes, lineage and frozen heads."""
        import torch

        if digest_file(path) != expected_sha256:
            raise ValueError("checkpoint checksum mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            state["identity"] != identity
            or state["frozen"] != self.frozen
            or any(identity.get(k) != v for k, v in self.identity.items())
            or identity.get("case", {}).get("split") != "train"
            or state.get("provenance") != self.provenance
        ):
            raise ValueError("checkpoint lineage mismatch")
        self._restored = None
        self.model.load_state_dict(state["weights"], strict=True)
        if (
            model_digest(self.model) != state["model_digest"]
            or self.algorithm.frozen(self.model) != self.frozen
        ):
            raise ValueError("checkpoint model or frozen head differs")
        if optimizer:
            self.optimizer.load_state_dict(state["optimizer"])
        self._restored = (expected_sha256, state["model_digest"])
        return state["model_digest"]

    def _resume(self, directory, identity, training):
        receipt = json.loads((directory / "receipt.json").read_bytes())
        if (
            receipt["identity"] != identity
            or receipt["model_before"] != model_digest(self.model)
            or receipt["frozen"] != self.frozen
            or receipt["provenance"] != self.provenance
        ):
            raise ValueError("resume identity mismatch")
        expected = (
            {"branch-a.jsonl.gz", "branch-b.jsonl.gz"}
            if training
            else {"native.jsonl.gz"}
        )
        if set(receipt["raw_hashes"]) != expected or any(
            digest_file(directory / name) != digest
            for name, digest in receipt["raw_hashes"].items()
        ):
            raise ValueError("invalid raw evidence")
        if training:
            if digest_file(directory / "update.json") != receipt["update_sha256"]:
                raise ValueError("invalid update")
            self.restore(
                directory / "policy.pt",
                expected_sha256=receipt["checkpoint_sha256"],
                identity=identity,
                optimizer=True,
            )
        else:
            from evaluation.lfc_artifacts import replay

            if (
                digest_file(directory / "replay/manifest.json")
                != receipt["replay_sha256"]
            ):
                raise ValueError("invalid replay evidence")
            if replay(directory / "replay")["metrics"] != receipt["metrics"][0]:
                raise ValueError("inconsistent replay")
        if model_digest(self.model) != receipt["model_after"]:
            raise ValueError("model after resume differs from receipt")
        return receipt

    def _run(self, split, cases, previous, until):
        total = len(cases)
        count = total if until is None else until
        if not re.fullmatch(r"[A-Za-z0-9_-]+", split):
            raise ValueError("invalid split")
        if not 1 <= count <= total or any(
            case["split"] != split or case["index"] != i for i, case in enumerate(cases)
        ):
            raise ValueError("expected a nonempty, ordered scenario schedule")
        training = split == "train"
        if training and model_digest(self.model) != self.initial_digest:
            raise ValueError("resume from the initial policy in a fresh Experiment")
        if not training:
            expected = (
                (self.identity["weights_sha256"], self.initial_digest)
                if self.identity["arm"] == "rule"
                else self._restored
            )
            if expected != (previous, model_digest(self.model)):
                raise ValueError("evaluation requires the matching restored checkpoint")
        run = self.output / split / self.identity["arm"] / str(self.identity["seed"])
        pool = (
            ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=multiprocessing.get_context("spawn"),
            )
            if training
            else nullcontext()
        )
        with _exclusive(run), pool as workers:
            plan = dict(
                identity=self.identity,
                provenance=self.provenance,
                split=split,
                episodes=total,
                cases_sha256=sha256(_canonical(cases)).hexdigest(),
                parent_sha256=previous,
                model=model_digest(self.model),
            )
            register = run / "schedule.json"
            marker = run / "complete.json"
            if register.exists():
                if json.loads(register.read_bytes()) != plan:
                    raise ValueError("experiment schedule changed")
            else:
                if marker.exists() or any(run.glob("[0-9]*")):
                    raise ValueError("cannot reuse an unregistered run")
                with tempfile.TemporaryDirectory(dir=run) as tmp:
                    path = Path(tmp) / register.name
                    _json(path, plan)
                    path.rename(register)
            if marker.exists():
                done = json.loads(marker.read_bytes())
                if (
                    done["episodes"] != total
                    or done["split"] != split
                    or any(done[k] != v for k, v in self.identity.items())
                    or not all(
                        (run / f"{i:04d}/receipt.json").is_file() for i in range(total)
                    )
                ):
                    raise ValueError("inconsistent completed history")
            for i, case in enumerate(cases[:count]):
                identity = dict(self.identity, case=case, parent_sha256=previous)
                final = run / f"{i:04d}"
                if final.exists():
                    receipt = self._resume(final, identity, training)
                else:
                    # Failed attempts retain raw evidence under a unique hidden name.
                    work = Path(tempfile.mkdtemp(prefix=f".{i:04d}-", dir=run))
                    receipt = self._step(work, identity, workers)
                    work.rename(final)
                if training:
                    previous = receipt["checkpoint_sha256"]
            if count == total:
                end = dict(
                    self.identity,
                    split=split,
                    episodes=total,
                    frozen=self.frozen,
                    final_training_checkpoint=(
                        previous if training or self.identity["arm"] != "rule" else None
                    ),
                )
                if marker.exists():
                    if json.loads(marker.read_bytes()) != end:
                        raise ValueError("inconsistent completion receipt")
                else:
                    with tempfile.TemporaryDirectory(dir=run) as tmp:
                        path = Path(tmp) / marker.name
                        _json(path, end)
                        path.rename(marker)
        return run

    def _step(self, directory, identity, workers):
        import torch

        begin = time.monotonic()
        before = model_digest(self.model)
        buffer = io.BytesIO()
        torch.save(self.model.state_dict(), buffer)
        inputs = dict(
            self.provenance["inputs"],
            policy=before,
            case=sha256(_canonical(identity["case"])).hexdigest(),
        )
        provenance = dict(
            self.provenance,
            inputs=inputs,
            seed=identity["case"]["episode_seed"],
            arm=identity["arm"],
            split=identity["case"]["split"],
        )
        common = (self.algorithm, buffer.getvalue(), identity, before, self.frozen)
        update = pair = checkpoint = changes = None
        if workers is not None:
            names = ["branch-a.jsonl.gz", "branch-b.jsonl.gz"]
            futures = [
                workers.submit(_branch, *common, directory / name, i, provenance)
                for i, name in enumerate(names)
            ]
            a, b = [future.result() for future in futures]
            if a["focus"] != b["focus"]:
                raise ValueError("different intervention times")
            pair = check_physical_pair(a, b, a["focus"])
            rows = []
            self.model.train()
            update = self.algorithm.update(
                self.model, self.optimizer, a, b, rows.append
            )
            changes = directory / "update.json"
            _json(changes, dict(identity=identity, pair=pair, update=update, rows=rows))
            checkpoint = directory / "policy.pt"
            torch.save(
                dict(
                    weights=self.model.state_dict(),
                    provenance=self.provenance,
                    optimizer=self.optimizer.state_dict(),
                    model_digest=model_digest(self.model),
                    identity=identity,
                    model_before=before,
                    frozen=self.frozen,
                ),
                checkpoint,
            )
            metrics = [a["metrics"], b["metrics"]]
        else:
            names = ["native.jsonl.gz"]
            result = _branch(*common, directory / names[0], 0, provenance)
            metrics = [result["metrics"]]
        after = model_digest(self.model)
        if self.algorithm.frozen(self.model) != self.frozen or (
            workers is None and after != before
        ):
            raise ValueError("frozen model changed")
        receipt = dict(
            identity=identity,
            provenance=self.provenance,
            model_before=before,
            model_after=after,
            frozen=self.frozen,
            pair=pair,
            metrics=metrics,
            seconds=time.monotonic() - begin,
            update=update,
            raw_hashes={name: digest_file(directory / name) for name in names},
            replay_sha256=(
                None if checkpoint else digest_file(directory / "replay/manifest.json")
            ),
            checkpoint_sha256=digest_file(checkpoint) if checkpoint else None,
            update_sha256=digest_file(changes) if changes else None,
        )
        _json(directory / "receipt.json", receipt)
        return receipt
