"""潮流量测的单位和方向：设备注入为正，主网进口为正。"""

from dataclasses import dataclass
from functools import cached_property


@dataclass(frozen=True)
class GridState:
    time_s: float
    voltages_pu: dict[str, dict[int, float]]
    injections: dict[str, tuple[float, float]]  # kW/kvar，发出为正
    grid_import: tuple[float, float]  # kW/kvar
    losses: tuple[float, float]  # kW/kvar
    storage_soc: dict[str, float]
    branches: dict[str, dict] | None
    converged: bool | None = None

    @cached_property
    def injections_by_name(self):
        """按 OpenDSS 不区分大小写的元件名索引，保留原字典的名称与次序。"""
        return {name.lower(): power for name, power in self.injections.items()}

    @property
    def total_load_kw(self):
        if self.branches is None:
            return None
        return float(
            sum(
                -p[0] for name, p in self.injections_by_name.items() if name.startswith("load.")
            )
        )

    @property
    def active_balance_error_kw(self):
        if self.branches is None:
            return None  # light 读取不含全网明细，平衡校验走完整读取
        return (
            self.grid_import[0] + sum(p[0] for p in self.injections.values()) - self.losses[0]
        )
