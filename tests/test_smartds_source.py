"""用临时清单和模拟的曲线摘要测试输入绑定，不宣称外部馈线已验证。"""

from types import SimpleNamespace

import pytest

from envs.grid_common.smartds_source import resolve_source
from envs.grid_common.smartds_timeseries import SmartDSEpisodeDataset
from utils import external_cases
from utils.training_setup import prepare_run


@pytest.fixture
def source(tmp_path, monkeypatch):
    folder = tmp_path / "model" / "region" / "area" / "substation" / "feeder"
    folder.mkdir(parents=True)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        external_cases, "locate_entry", lambda case, entry: (folder, "main.dss")
    )
    monkeypatch.setattr(external_cases, "manifest_path", lambda case: manifest)
    monkeypatch.setattr(
        SmartDSEpisodeDataset, "sha256_for_split", lambda self, split: f"mock-{split}"
    )
    return {"case": "example", "entry": "test", "train_days": [0], "validation_days": [3]}


def resolve(spec):
    return resolve_source(
        spec,
        locate_entry=external_cases.locate_entry,
        manifest_path=external_cases.manifest_path,
    )


def test_workers_bind_the_same_entry_as_training_and_require_own_split(source):
    cfg = SimpleNamespace(
        main_args={"env": "der_vvc"},
        env_args={"data": {}, "smartds_series": source},
        algo_args={"seed": {"seed_specify": True}},
        files={},
        history={},
    )
    prepare_run(cfg)
    frozen = cfg.env_args["smartds_series"]
    assert frozen["dataset_sha256"] == "mock-train"
    assert frozen["dataset_sha256_validation"] == "mock-validation"
    worker = resolve({**frozen, "split": "validation"})
    root, master = worker.dataset.series_source
    assert (str(root), master) == (cfg.env_args["dss_folder"], cfg.env_args["dss_file"])
    assert worker.dataset.sha256 == frozen["dataset_sha256_validation"]
    assert cfg.files[str(worker.manifest)] == worker.manifest_sha256
    with pytest.raises(ValueError, match="缺少当前 split"):
        resolve({**frozen, "split": "validation", "dataset_sha256_validation": None})
    with pytest.raises(ValueError, match="validation 摘要"):
        resolve({**frozen, "split": "validation", "dataset_sha256_validation": "mock-train"})
    with pytest.raises(ValueError, match="清单摘要"):
        resolve({**frozen, "manifest_sha256": "stale"})


def test_no_cross_split_reuse_or_silent_fallback(source):
    with pytest.raises(ValueError, match="没有可用天"):
        resolve({**source, "split": "validation", "validation_days": []})
    with pytest.raises(ValueError):
        resolve({**source, "validation_days": source["train_days"]})
    with pytest.raises(ValueError, match="分片"):
        resolve({**source, "split": "test"})
