"""OpenDSS 电气端口适配器：封装元件挂载、Model=1 安全校验与先 kW 后 kvar 写入铁律。"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

from envs.grid_common.components.protocol import AttachSpec


class GeneratorPort:
    """将发电/变流器类逻辑组件映射到 OpenDSS 原生 Generator 元件。

    工程约束（结合本机 DSS-Python 实测）：
    1. 固定 Status=Fixed，防止内置 Daily/Yearly 调度曲线覆盖外部物理内核算出的出力；
    2. 校验/使用 Model=1（恒定 P/Q 注入），规避本机 Model=7 在零有功工况下无功方向反向问题；
    3. 每次写入强制先写 kW 再写 kvar，避免 OpenDSS 内部 PF 联动覆盖无功设定。
    """

    def __init__(
        self,
        *,
        component_id: str,
        rated_kva: float,
        dss_element: Optional[str] = None,
        attach: Optional[AttachSpec] = None,
        vmin_pu: float = 0.90,
        vmax_pu: float = 1.10,
    ) -> None:
        if not math.isfinite(rated_kva) or rated_kva <= 0:
            raise ValueError("GeneratorPort 的 rated_kva 必须为正有限值")
        if (dss_element is None) == (attach is None):
            raise ValueError("GeneratorPort 须在 dss_element 与 attach 中二选一")
        if dss_element is not None:
            kind, sep, name = dss_element.partition(".")
            if not sep or kind != "Generator" or not name:
                raise ValueError(f"GeneratorPort 必须绑定 Generator 原生元件：{dss_element}")
            self._dss_element = dss_element
        else:
            self._dss_element = f"Generator.{component_id}"
        self._attach = attach
        self._rated_kva = float(rated_kva)
        self._vmin_pu = float(vmin_pu)
        self._vmax_pu = float(vmax_pu)
        self._bus = attach.bus.split(".")[0].lower() if attach is not None else ""

    @property
    def dss_element(self) -> str:
        return self._dss_element

    @property
    def bus(self) -> str:
        return self._bus

    def attach_or_bind(self, session: Any) -> None:
        """在 DSSSession 编译期挂载新 Generator 或校验并接管已有 Generator。"""
        if self._attach is not None:
            spec = self._attach
            base_bus = spec.bus.split(".")[0].lower()
            known_buses = {b.lower() for b in session.native.AllBusNames}
            if base_bus not in known_buses:
                raise ValueError(
                    f"{self._dss_element} 挂载失败：母线 {spec.bus!r} 不存在于当前电路"
                )
            if session.native.SetActiveElement(self._dss_element) >= 0:
                raise ValueError(
                    f"{self._dss_element} 已存在于原始电路中，请改用 dss_element 绑定或更换组件 id"
                )
            cmd = (
                f"New {self._dss_element} bus1={spec.bus} phases={spec.phases} "
                f"conn={spec.conn} kV={spec.kv:.12g} kW=0 kvar=0 "
                f"kVA={self._rated_kva:.12g} Model=1 Status=Fixed "
                f"Vminpu={self._vmin_pu:.12g} Vmaxpu={self._vmax_pu:.12g}"
            )
            session.command(cmd)
            session.require_element(self._dss_element)
            self._bus = base_bus
        else:
            session.require_element(self._dss_element)
            model = int(float(session.read_property(self._dss_element, "Model")))
            if model != 1:
                raise ValueError(
                    f"{self._dss_element} 需要 Model=1（本机 Model=7 存在零有功无功方向问题）"
                )
            session.command(
                f"Edit {self._dss_element} Status=Fixed kVA={self._rated_kva:.12g}"
            )
            obj = session.native.ActiveCktElement
            buses = list(obj.BusNames)
            if not buses:
                raise ValueError(f"{self._dss_element} 缺少有效母线连接")
            self._bus = buses[0].split(".")[0].lower()

    def build_commands(self, request: Mapping[str, float]) -> list[str]:
        """按先 kW 后 kvar 顺序构造 OpenDSS 命令，杜绝 PF 联动覆写无功。"""
        allowed = {"kw", "kvar"}
        if set(request) != allowed:
            raise ValueError(f"{self._dss_element} 端口写入必须同时指定 kw 与 kvar")
        kw = float(request["kw"])
        kvar = float(request["kvar"])
        if not (math.isfinite(kw) and math.isfinite(kvar)):
            raise ValueError(f"{self._dss_element} 端口指令必须为有限数值")
        return [
            f"Edit {self._dss_element} kW={kw:.12g}",
            f"Edit {self._dss_element} kvar={kvar:.12g}",
        ]
