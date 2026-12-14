"""独立于具体场景数据集的外生风速与空气密度供给器（纯 Python，无 DSS 依赖）。"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from envs.grid_common.components.protocol import WindSample

DEFAULT_AIR_DENSITY = 1.225


class SyntheticWindProvider:
    """可复现 AR(1) 平滑风速生成器，用于为不含风速数据的任意场景即插即用提供风况。"""

    def __init__(
        self,
        *,
        mean_ms: float = 8.0,
        std_ms: float = 2.0,
        correlation: float = 0.94,
        min_ms: float = 0.0,
        max_ms: float = 28.0,
        air_density_kg_m3: float = DEFAULT_AIR_DENSITY,
        seed: int = 0,
    ) -> None:
        if not math.isfinite(mean_ms) or mean_ms < 0:
            raise ValueError("synthetic 风速源 mean_ms 必须为非负有限值")
        if not math.isfinite(std_ms) or std_ms < 0:
            raise ValueError("synthetic 风速源 std_ms 必须为非负有限值")
        if not math.isfinite(correlation) or not 0.0 <= correlation < 1.0:
            raise ValueError("synthetic 风速源 correlation 必须位于 [0, 1)")
        if not (math.isfinite(min_ms) and math.isfinite(max_ms) and 0.0 <= min_ms <= max_ms):
            raise ValueError("synthetic 风速源 min_ms/max_ms 范围无效")
        if not math.isfinite(air_density_kg_m3) or air_density_kg_m3 <= 0:
            raise ValueError("synthetic 风速源 air_density_kg_m3 必须为正有限值")
        self.mean_ms = float(mean_ms)
        self.std_ms = float(std_ms)
        self.correlation = float(correlation)
        self.min_ms = float(min_ms)
        self.max_ms = float(max_ms)
        self.air_density_kg_m3 = float(air_density_kg_m3)
        self.base_seed = int(seed)
        self._rng = np.random.default_rng(self.base_seed)
        self._cache: dict[int, float] = {}
        self._last_step = -1
        self._last_speed = self.mean_ms

    def reset(self, episode_seed: int) -> None:
        seed_seq = np.random.SeedSequence([self.base_seed, int(episode_seed) & 0xFFFFFFFF])
        self._rng = np.random.default_rng(seed_seq)
        self._cache = {}
        self._last_step = -1
        init = self.mean_ms + float(self._rng.normal(0.0, self.std_ms))
        self._last_speed = float(np.clip(init, self.min_ms, self.max_ms))

    def sample(
        self,
        time_s: float,
        step_idx: int,
        context: Optional[Mapping[str, float]] = None,
    ) -> WindSample:
        idx = int(step_idx)
        if idx < 0:
            raise ValueError(f"step_idx 必须非负：{idx}")
        if idx not in self._cache:
            innovation_std = self.std_ms * math.sqrt(max(0.0, 1.0 - self.correlation**2))
            while self._last_step < idx:
                self._last_step += 1
                if self._last_step > 0:
                    diurnal = 0.6 * math.sin(2.0 * math.pi * (time_s / 86400.0))
                    target = self.mean_ms + diurnal
                    noise = float(self._rng.normal(0.0, innovation_std))
                    self._last_speed = float(
                        np.clip(
                            target + self.correlation * (self._last_speed - target) + noise,
                            self.min_ms,
                            self.max_ms,
                        )
                    )
                self._cache[self._last_step] = self._last_speed
        return WindSample(
            wind_speed_ms=self._cache[idx],
            air_density_kg_m3=self.air_density_kg_m3,
        )


class CsvWindProvider:
    """从独立 CSV 文件读取风速与可选空气密度，不改动任何场景原有数据集。"""

    def __init__(
        self,
        path: str | Path,
        *,
        speed_column: str = "wind_speed_ms",
        density_column: Optional[str] = "air_density_kg_m3",
        default_air_density: float = DEFAULT_AIR_DENSITY,
    ) -> None:
        csv_path = Path(path)
        if not csv_path.is_file():
            raise FileNotFoundError(f"风速 CSV 文件不存在：{csv_path}")
        if not math.isfinite(default_air_density) or default_air_density <= 0:
            raise ValueError("default_air_density 必须为正有限值")
        self.path = csv_path
        self.default_air_density = float(default_air_density)
        self._speeds: list[float] = []
        self._densities: list[float] = []
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or speed_column not in reader.fieldnames:
                raise ValueError(f"风速 CSV 缺少列 {speed_column!r}：{csv_path}")
            has_density = bool(density_column and density_column in reader.fieldnames)
            for row in reader:
                speed = float(row[speed_column])
                density = float(row[density_column]) if has_density and row[density_column] else self.default_air_density
                WindSample(wind_speed_ms=speed, air_density_kg_m3=density)
                self._speeds.append(speed)
                self._densities.append(density)
        if not self._speeds:
            raise ValueError(f"风速 CSV 无有效数据行：{csv_path}")

    def reset(self, episode_seed: int) -> None:
        _ = episode_seed

    def sample(
        self,
        time_s: float,
        step_idx: int,
        context: Optional[Mapping[str, float]] = None,
    ) -> WindSample:
        _ = time_s, context
        idx = int(step_idx) % len(self._speeds)
        return WindSample(
            wind_speed_ms=self._speeds[idx],
            air_density_kg_m3=self._densities[idx],
        )


class ScenarioWindProvider:
    """直接消费场景运行时上下文透传的风速字段。"""

    def __init__(
        self,
        *,
        speed_key: str = "wind_speed_ms",
        density_key: str = "air_density_kg_m3",
        default_air_density: float = DEFAULT_AIR_DENSITY,
    ) -> None:
        self.speed_key = speed_key
        self.density_key = density_key
        self.default_air_density = float(default_air_density)

    def reset(self, episode_seed: int) -> None:
        _ = episode_seed

    def sample(
        self,
        time_s: float,
        step_idx: int,
        context: Optional[Mapping[str, float]] = None,
    ) -> WindSample:
        _ = time_s, step_idx
        if not context or self.speed_key not in context:
            raise KeyError(
                f"scenario 风速源要求上下文提供 {self.speed_key!r} 字段"
            )
        speed = float(context[self.speed_key])
        density = float(context.get(self.density_key, self.default_air_density))
        return WindSample(wind_speed_ms=speed, air_density_kg_m3=density)


def build_wind_provider(config: Optional[Mapping[str, Any]]) -> Any:
    """根据声明构造独立风速供给器，缺省使用可复现合成风速源。"""
    cfg = dict(config or {})
    kind = str(cfg.pop("kind", "synthetic")).strip().lower()
    if kind == "synthetic":
        return SyntheticWindProvider(**cfg)
    if kind == "csv":
        return CsvWindProvider(**cfg)
    if kind == "scenario":
        return ScenarioWindProvider(**cfg)
    raise ValueError(f"未知风速供给类型：{kind!r}（支持 synthetic / csv / scenario）")
