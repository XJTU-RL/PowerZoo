"""Paired runner integration with synthetic, explicitly labelled meter fixtures."""

from copy import deepcopy
import gzip
import io
import json
import multiprocessing
import os
import shutil

import pytest
import torch

from powerzoo.api import (
    Experiment,
    check_physical_pair,
    export_case,
    export_paper,
    replay,
)
from powerzoo.api.experiment import digest_file, keyed_uniform, model_digest


_SITES = ("IEEE34", "IEEE13", "IEEE37")
_IDENTITY = {"seed": 11, "arm": "full", "weights_sha256": "d" * 64}
_PROVENANCE = {
    "source": "fixture",
    "platform_commit": "b" * 40,
    "study_commit": "c" * 40,
    "inputs": {"weights": _IDENTITY["weights_sha256"], "design": "e" * 64},
}


def _cases(split):
    return [dict(split=split, index=i, episode_seed=12 + i) for i in range(2)]


def _model():
    heads = torch.nn.ModuleDict(
        {name: torch.nn.Linear(1, 1, bias=False) for name in ("slow", "fast")}
    )
    with torch.no_grad():
        heads["slow"].weight.zero_()
        heads["fast"].weight.fill_(1.0)
    heads["fast"].requires_grad_(False)
    return heads


def _pair_branch(case, branch):
    seed = case["episode_seed"]
    frames = []
    for slot, response in ((20, 0), (21, branch)):
        frames.append(
            {
                "slot": slot,
                "event_kw": 10.0,
                "write_s": slot,
                "end_s": slot + 1,
                "actions": dict.fromkeys(_SITES, response),
                "request": dict.fromkeys(_SITES, 2.0),
                "delivered": dict.fromkeys(_SITES, float(response)),
                "pcc": {site: [10.0 - response, 2.0] for site in _SITES},
            }
        )
    policies = [
        dict(
            role="master",
            site="system",
            slot=20,
            action=branch,
            uniform=keyed_uniform(seed + branch, 20, "system", "master"),
        ),
        dict(
            role="battery",
            site="IEEE13",
            slot=21,
            action=branch,
            uniform=keyed_uniform(seed, 21, "IEEE13", "battery"),
        ),
    ]
    trace = [(20.0, 60.0), (21.0, 59.9), (22.0, 59.91 + 0.01 * branch)]
    return dict(
        focus=20,
        policies=policies,
        frames=frames,
        trace=trace,
        sensors={s: [frame["pcc"][s] for frame in frames] for s in _SITES},
        ref=60.0,
        metrics={"nadir_hz": 59.9, "recovery_s": None},
    )


class _FixtureAlgorithm:
    """Module-level class so a fresh spawn interpreter can import the callbacks."""

    def frozen(self, model):
        return {"fast": model_digest(model["fast"])}

    def rollout(self, weights, case, branch, emit):
        model = _model()
        model.load_state_dict(
            torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
        )
        model.eval()
        emit(
            dict(
                phase="fixture_worker",
                pid=os.getpid(),
                start=multiprocessing.get_start_method(),
            )
        )
        return dict(
            **_pair_branch(case, branch),
            model_digest=model_digest(model),
            frozen=self.frozen(model)
        )

    def update(self, model, optimizer, left, right, emit):
        # A fixed unit gradient and momentum make the second update depend on restored state.
        difference = (
            right["frames"][1]["delivered"]["IEEE34"]
            - left["frames"][1]["delivered"]["IEEE34"]
        )
        optimizer.zero_grad()
        loss = -difference * model["slow"](torch.ones(1)).sum()
        loss.backward()
        optimizer.step()
        emit(dict(phase="fixture_update", loss=float(loss.detach())))
        return {"difference": difference}


def _experiment(output, training=False):
    model = _model()
    optimizer = (
        torch.optim.SGD(model["slow"].parameters(), lr=0.1, momentum=0.5)
        if training
        else None
    )
    return Experiment(
        _FixtureAlgorithm(),
        model,
        output=output,
        identity=_IDENTITY,
        provenance=_PROVENANCE,
        optimizer=optimizer,
        workers=1,
    )


def test_spawn_training_resume_and_frozen_exports(tmp_path):
    training = _cases("train")
    first = _experiment(tmp_path, training=True)
    initial = model_digest(first.model)
    run = first.train(training, until=1)
    assert not (run / "complete.json").exists()
    receipt = (run / "0000/receipt.json").read_bytes()
    assert json.loads(receipt)["model_before"] == initial
    for name in ("branch-a.jsonl.gz", "branch-b.jsonl.gz"):
        with gzip.open(run / "0000" / name, "rt", encoding="utf-8") as stream:
            manifest, worker, completed = [json.loads(line) for line in stream]
        assert manifest["provenance"]["source"] == "fixture"
        assert worker["start"] == "spawn" and worker["pid"] != os.getpid()
        assert completed["model_after"] == initial
    assert first.model["slow"].weight.item() == pytest.approx(0.1)

    with pytest.raises(ValueError, match="schedule"):
        _experiment(tmp_path, training=True).train(training[:1])
    assert not (run / "0001").exists()
    resumed = _experiment(tmp_path, training=True)
    assert resumed.train(training) == run
    assert (run / "0000/receipt.json").read_bytes() == receipt
    assert resumed.model["slow"].weight.item() == pytest.approx(0.25)
    assert resumed.model["fast"].weight.item() == 1.0
    final = json.loads((run / "0001/receipt.json").read_bytes())
    checkpoint = run / "0001/policy.pt"
    digest = digest_file(checkpoint)
    assert (
        final["identity"]["parent_sha256"] == json.loads(receipt)["checkpoint_sha256"]
    )
    assert (
        json.loads((run / "complete.json").read_bytes())["final_training_checkpoint"]
        == digest
    )

    evaluator = _experiment(tmp_path)
    with pytest.raises(ValueError, match="restored"):
        evaluator.evaluate(_cases("primary"), checkpoint_sha256=digest)
    for key, value in (("arm", "ppo"), ("seed", 99), ("weights_sha256", "0" * 64)):
        foreign = _experiment(tmp_path)
        foreign.identity[key] = value
        with pytest.raises(ValueError, match="lineage"):
            foreign.restore(
                checkpoint, expected_sha256=digest, identity=final["identity"]
            )
    foreign = _experiment(tmp_path)
    foreign.provenance["platform_commit"] = "0" * 40
    with pytest.raises(ValueError, match="lineage"):
        foreign.restore(checkpoint, expected_sha256=digest, identity=final["identity"])
    with pytest.raises(ValueError, match="checksum"):
        evaluator.restore(
            checkpoint, expected_sha256="0" * 64, identity=final["identity"]
        )
    with pytest.raises(ValueError, match="lineage"):
        evaluator.restore(
            checkpoint, expected_sha256=digest, identity=json.loads(receipt)["identity"]
        )
    before = evaluator.restore(
        checkpoint, expected_sha256=digest, identity=final["identity"]
    )
    assert before == model_digest(resumed.model) != initial
    heldout = _cases("primary")
    with pytest.raises(ValueError, match="restored"):
        evaluator.evaluate(heldout, checkpoint_sha256="0" * 64)
    with torch.no_grad():
        evaluator.model["slow"].weight.add_(1)
    with pytest.raises(ValueError, match="restored"):
        evaluator.evaluate(heldout, checkpoint_sha256=digest)
    evaluator.restore(checkpoint, expected_sha256=digest, identity=final["identity"])
    panel = evaluator.evaluate(heldout, checkpoint_sha256=digest)
    assert model_digest(evaluator.model) == before
    assert evaluator.evaluate(heldout, checkpoint_sha256=digest) == panel
    with pytest.raises(ValueError, match="schedule"):
        evaluator.evaluate(
            heldout + [dict(heldout[-1], index=2)], checkpoint_sha256=digest, until=1
        )
    assert not (panel / "0002").exists()
    raw = panel / "0000/replay"
    values = replay(raw)
    assert values["provenance"]["inputs"]["policy"] == before
    assert values["provenance"]["source"] == "fixture"
    assert values["metrics"]["recovery_s"] is None
    case = export_case(raw, tmp_path / "case")
    assert replay(case)["trace"] == values["trace"]
    assert replay(case)["provenance"]["arm"] == _IDENTITY["arm"]
    assert replay(case)["provenance"]["split"] == "primary"
    paper = export_paper(raw, tmp_path / "paper")
    assert json.loads((paper / "manifest.json").read_bytes())[
        "source_episode_sha256"
    ] == digest_file(raw / "episode.json")

    # Two otherwise valid replays with identical metrics but different case IDs.
    assert replay(panel / "0001/replay")["metrics"] == values["metrics"]
    raw.rename(tmp_path / "held_out_original")
    shutil.copytree(panel / "0001/replay", raw)
    with pytest.raises(ValueError, match="replay"):
        evaluator.evaluate(heldout, checkpoint_sha256=digest)

    # Damaged training evidence must be rejected before a checkpoint can be consumed.
    with (run / "0000/branch-a.jsonl.gz").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="raw evidence"):
        _experiment(tmp_path, training=True).train(training)


def test_pair_rejects_changed_prefix_stream_or_event():
    scenario = _cases("train")[0]
    a = _pair_branch(scenario, 0)
    b = _pair_branch(scenario, 1)
    result = check_physical_pair(a, b, 20)
    assert result["action_changed"] and result["local_actions_changed"]
    assert result["identical_prefix_holds"] == 1
    other = deepcopy(b)
    other["policies"][-1]["uniform"] = -1
    with pytest.raises(ValueError):
        check_physical_pair(a, other, 20)
    other = deepcopy(b)
    other["frames"][0]["pcc"]["IEEE13"][0] += 1
    with pytest.raises(ValueError):
        check_physical_pair(a, other, 20)
    other = deepcopy(b)
    other["trace"][0] = (20.0, 60.01)
    with pytest.raises(ValueError):
        check_physical_pair(a, other, 20)
    other = deepcopy(b)
    other["frames"][1]["event_kw"] += 1
    with pytest.raises(ValueError):
        check_physical_pair(a, other, 20)


def test_unsafe_split_and_mixed_panels_rejected(tmp_path):
    evaluator = _experiment(tmp_path / "run")
    with pytest.raises(ValueError):
        evaluator.evaluate(_cases("../foreign"), checkpoint_sha256="d" * 64)
    with pytest.raises(ValueError):
        evaluator.evaluate(
            [_cases("primary")[0], _cases("replication")[1]], checkpoint_sha256="d" * 64
        )
    assert not list(tmp_path.iterdir())
