"""Small labelled fixtures exercise file contracts, not physical performance."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

from evaluation.lfc_artifacts import export_case, export_paper, replay, save_episode


@pytest.fixture
def episode():
    sites = ("IEEE34", "IEEE13", "IEEE37")
    frames = []
    for slot in (20, 21):
        frames.append(
            dict(
                slot=slot,
                write_s=slot,
                end_s=slot + 1,
                arrival_s=slot + 1.1,
                used_slot=None,
                frequency=[slot - 0.2, 60.0],
                request=dict.fromkeys(sites, 3.0),
                actions=dict.fromkeys(sites, 2),
                pcc=dict.fromkeys(sites, [100.0, 2.5]),
                target=dict.fromkeys(sites, [600.0, 8.0]),
                delivered=dict.fromkeys(sites, 4.0),
                actual={
                    s: {"soc_after": [0.54], "note": "private-note"} for s in sites
                },
            )
        )
    return dict(
        frames=frames,
        trace=[[19.8, 60.0], [20.0, 59.99], [20.2, 59.985]],
        sensors={s: [[600.05, 8.0], [600.03, 8.0]] for s in sites},
        reference_hz=60.0,
        provenance=dict(
            source="fixture",
            platform_commit="a" * 40,
            study_commit="b" * 40,
            paper_commit="c" * 40,
            seed=12,
            inputs={"weights": "b" * 64, "private/path": "d" * 64, "case": "a" * 64},
            folder="private data",
        ),
        metrics=dict(
            nadir_hz=59.985,
            recovery_status="right_censored",
            recovery_s=None,
            private_metadata="private",
            per_feeder={
                s: {"first_two_shortfall_slots": None, "voltage_min_pu": 0.95}
                for s in sites
            },
        ),
    )


def test_local_recording_is_exclusive_and_preserves_original_observations(
    tmp_path, episode
):
    directory = save_episode(tmp_path / "episode", **episode)
    assert replay(directory) == episode
    with pytest.raises(FileExistsError):
        save_episode(directory, **episode)
    assert replay(directory) == episode


def test_portable_case_and_paper_are_traceable_and_private_by_default(
    tmp_path, episode
):
    raw = save_episode(tmp_path / "local", **episode)
    paper = export_paper(raw, tmp_path / "paper")
    case = export_case(raw, tmp_path / "case")
    digest = sha256((raw / "episode.json").read_bytes()).hexdigest()
    for path in (case, paper):
        manifest = json.loads((path / "manifest.json").read_bytes())
        assert manifest["source_episode_sha256"] == digest
        assert manifest["provenance"]["source"] == "fixture"
        assert manifest["provenance"]["inputs"]["case"] == "a" * 64
        for key, fingerprint in manifest["sha256"].items():
            assert sha256((path / key).read_bytes()).hexdigest() == fingerprint
        assert all(b"private" not in file.read_bytes() for file in path.iterdir())
    with (paper / "delivery.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6
    assert [
        rows[0][key]
        for key in ("source", "request_kw", "delivered_kw", "pcc_p_kw", "sensor_p_kw")
    ] == ["fixture", "3.0", "4.0", "100.0", "600.05"]
    with (paper / "metrics.csv").open(encoding="utf-8", newline="") as f:
        results = {
            (row["scope"], row["metric"]): json.loads(row["value_json"])
            for row in csv.DictReader(f)
        }
    assert results["system", "recovery_s"] is None
    assert results["IEEE37", "first_two_shortfall_slots"] is None
    assert results["system", "recovery_status"] == "right_censored"
    assert results["IEEE13", "voltage_min_pu"] == 0.95
    assert replay(case)["frames"][0]["pcc"] == episode["frames"][0]["pcc"]
    assert replay(case)["trace"] == episode["trace"]
    assert replay(case)["sensors"] == episode["sensors"]
    with pytest.raises(FileExistsError):
        export_case(raw, case)
    with pytest.raises(FileExistsError):
        export_paper(raw, paper)
    assert replay(raw) == episode


def test_replay_runs_without_training_dependencies_or_original_files(tmp_path, episode):
    episode.pop("metrics")
    raw = save_episode(tmp_path / "original", **episode)
    case = export_case(raw, tmp_path / "standalone")
    raw.rename(tmp_path / "moved")
    root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-IS",
            "-c",
            "import sys; sys.path.insert(0,sys.argv[1]); "
            "from evaluation.lfc_artifacts import replay; "
            "assert replay(sys.argv[2])['metrics'] is None; "
            "assert not {'torch','dss','matlab','research'} & set(sys.modules)",
            str(root),
            str(case),
        ],
        cwd=tmp_path,
        check=True,
        timeout=15,
    )


@pytest.mark.parametrize(
    "missing", ["source", "study_commit", "platform_commit", "inputs"]
)
def test_provenance_is_mandatory(tmp_path, episode, missing):
    del episode["provenance"][missing]
    with pytest.raises(ValueError):
        save_episode(tmp_path / "out", **episode)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x["trace"].reverse(),
        lambda x: x["trace"][0].__setitem__(1, float("nan")),
        lambda x: x["sensors"]["IEEE13"].pop(),
        lambda x: x["frames"][0]["delivered"].pop("IEEE13"),
        lambda x: x["frames"][1].update(slot=22),
        lambda x: x["frames"][0]["request"].update(IEEE34=None),
        lambda x: x["frames"][0]["actions"].update(IEEE13=False),
        lambda x: x["frames"][0]["pcc"].update(IEEE37=[1.0, None]),
        lambda x: x["provenance"].update(source="unknown"),
        lambda x: x["provenance"]["inputs"].update(case="private"),
    ],
)
def test_no_synthetic_repair_of_incomplete_episodes(tmp_path, episode, change):
    change(episode)
    with pytest.raises(ValueError):
        save_episode(tmp_path / "out", **episode)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("exporter", [export_paper, export_case])
def test_replay_and_export_reject_modified_file(tmp_path, episode, exporter):
    raw = save_episode(tmp_path / "raw", **episode)
    path = raw / "episode.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        replay(raw)
    with pytest.raises(ValueError, match="SHA-256"):
        exporter(raw, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_manifest_cannot_relabel_fixture_as_native(tmp_path, episode):
    raw = save_episode(tmp_path / "recording", **episode)
    path = raw / "manifest.json"
    path.write_bytes(path.read_bytes().replace(b"fixture", b"native"))
    with pytest.raises(ValueError, match="provenance"):
        replay(raw)


@pytest.mark.parametrize(
    "arm,split",
    [
        ("full", "train"),
        ("rule", "primary"),
        ("ppo", "replication"),
        ("no_feedback", "primary"),
        ("private-arm", "private-split"),
    ],
)
def test_only_registered_arm_and_split_are_exported(tmp_path, episode, arm, split):
    episode["provenance"].update(arm=arm, split=split)
    raw = save_episode(tmp_path / "local", **episode)
    assert replay(raw)["provenance"]["arm"] == arm
    expected = {} if arm == "private-arm" else {"arm": arm, "split": split}
    for exporter in (export_case, export_paper):
        directory = exporter(raw, tmp_path / exporter.__name__)
        provenance = json.loads((directory / "manifest.json").read_bytes())[
            "provenance"
        ]
        assert {
            k: provenance[k] for k in ("arm", "split") if k in provenance
        } == expected
        if exporter is export_case:
            assert replay(directory)["provenance"] == provenance
