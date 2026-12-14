"""训练准备与仿真进程共享的 SMART-DS 输入定位和快照校验。"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from envs.grid_common.smartds_timeseries import SmartDSEpisodeDataset


DIGEST_KEYS = {"train": "dataset_sha256", "validation": "dataset_sha256_validation"}


@dataclass(frozen=True)
class SmartDSSource:
    dataset: SmartDSEpisodeDataset
    manifest: Path
    manifest_sha256: str

    def snapshot(self, spec):
        """训练准备时冻结全部分片，生成环境和进程共享的配置。"""
        _, master = self.dataset.series_source
        frozen = {
            **spec,
            "master": master,
            "days": self.dataset.day_indices,
            "split": self.dataset.split,
            "manifest_sha256": self.manifest_sha256,
        }
        for split, key in DIGEST_KEYS.items():
            digest = self.dataset.sha256_for_split(split)
            if spec.get(key) and spec[key] != digest:
                raise ValueError(f"SMART-DS {split} 摘要与训练快照不符")
            if split == "train" or self.dataset.day_indices[split]:
                frozen[key] = digest
        return frozen


def resolve_source(spec, *, locate_entry, manifest_path):
    """沿已登记的主文件定位模型。恢复时必须提供当前分片自己的摘要。"""
    case = spec["case"]
    folder, master = locate_entry(case, spec["entry"])
    layout = folder.parents[4]
    relative = str(folder.relative_to(layout)) + "/" + master
    manifest = Path(manifest_path(case))
    digest = sha256(manifest.read_bytes()).hexdigest()
    if spec.get("manifest_sha256") and spec["manifest_sha256"] != digest:
        raise ValueError("SMART-DS 外部清单摘要与训练快照不符")

    split = spec.get("split", "train")
    if split not in DIGEST_KEYS:
        raise ValueError(f"SMART-DS 不支持分片 {split}")
    key = DIGEST_KEYS[split]
    if any(spec.get(k) for k in DIGEST_KEYS.values()) and not spec.get(key):
        raise ValueError(f"SMART-DS 缺少当前 split 的冻结摘要：{key}")
    dataset = SmartDSEpisodeDataset(
        layout,
        relative,
        days={"train": spec["train_days"], "validation": spec.get("validation_days", [])},
        split=split,
        content_sha256=spec.get(key),
    )
    if not dataset.day_indices[split]:
        raise ValueError(f"smartds_series split={split} 没有可用天")
    if spec.get(key):
        # 首次访问会核对恢复摘要，绑定编译副本时再独立验证一次。
        _ = dataset.sha256
    return SmartDSSource(dataset, manifest, digest)
