"""外部物理组件与电气端口的公共协议与声明式规格（不依赖 OpenDSS 或具体场景）。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Mapping, Optional, Protocol, runtime_checkable

_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,47}$")


@dataclass(frozen=True)
class AttachSpec:
    """声明式动态挂载规格：将逻辑组件挂接到任意母线而无需修改原始 .dss 文件。"""

    bus: str
    kv: float
    phases: int = 3
    conn: str = "wye"

    def __post_init__(self) -> None:
        if not isinstance(self.bus, str) or not self.bus.strip():
            raise ValueError("attach.bus 必须为非空母线名")
        if self.phases not in (1, 3):
            raise ValueError("attach.phases 当前仅支持 1 或 3 相")
        if not math.isfinite(self.kv) or self.kv <= 0:
            raise ValueError("attach.kv 必须为正有限电压（kV）")
        if self.conn.lower() not in ("wye", "delta", "ln", "ll"):
            raise ValueError(f"attach.conn 不支持的接线方式：{self.conn!r}")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "AttachSpec":
        if not isinstance(raw, Mapping):
            raise ValueError("attach 必须是映射对象")
        allowed = {"bus", "kv", "phases", "conn"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"attach 包含未知字段：{sorted(unknown)}")
        return cls(
            bus=str(raw["bus"]),
            kv=float(raw["kv"]),
            phases=int(raw.get("phases", 3)),
            conn=str(raw.get("conn", "wye")),
        )


@dataclass(frozen=True)
class ComponentSpec:
    """独立于场景的外部物理组件声明，可从任意环境配置透传构造。"""

    id: str
    type: str
    dss_element: Optional[str] = None
    attach: Optional[AttachSpec] = None
    control_mode: str = "rl"
    action_mode: str = "pq"
    params: dict[str, Any] = field(default_factory=dict)
    exogenous: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not _ID_PATTERN.match(self.id):
            raise ValueError(
                f"组件 id 无效：{self.id!r}（须以字母开头，仅含字母/数字/下划线，长度 <= 48）"
            )
        if not isinstance(self.type, str) or not self.type.strip():
            raise ValueError("组件 type 必须为非空字符串")
        if (self.dss_element is None) == (self.attach is None):
            raise ValueError(
                f"组件 {self.id!r} 必须在 dss_element 与 attach 中二选一显式声明挂载方式"
            )
        if self.dss_element is not None:
            kind, sep, name = self.dss_element.partition(".")
            if not sep or not kind or not name:
                raise ValueError(
                    f"组件 {self.id!r} 的 dss_element 必须是 '类别.名称' 格式：{self.dss_element!r}"
                )
        if self.control_mode not in ("rl", "fixed"):
            raise ValueError(
                f"组件 {self.id!r} 的 control_mode 仅支持 'rl' 或 'fixed'：{self.control_mode!r}"
            )
        if self.action_mode not in ("pq", "q_only"):
            raise ValueError(
                f"组件 {self.id!r} 的 action_mode 仅支持 'pq' 或 'q_only'：{self.action_mode!r}"
            )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "ComponentSpec":
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping):
            raise ValueError("组件声明必须是映射对象")
        allowed = {
            "id",
            "type",
            "dss_element",
            "attach",
            "control_mode",
            "action_mode",
            "params",
            "exogenous",
        }
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"组件声明包含未知字段：{sorted(unknown)}")
        attach_raw = raw.get("attach")
        attach = (
            attach_raw
            if isinstance(attach_raw, AttachSpec)
            else AttachSpec.from_mapping(attach_raw)
            if attach_raw is not None
            else None
        )
        return cls(
            id=str(raw["id"]),
            type=str(raw["type"]).strip(),
            dss_element=str(raw["dss_element"]) if raw.get("dss_element") is not None else None,
            attach=attach,
            control_mode=str(raw.get("control_mode", "rl")),
            action_mode=str(raw.get("action_mode", "pq")),
            params=dict(raw.get("params") or {}),
            exogenous=dict(raw.get("exogenous") or {}),
        )


@dataclass(frozen=True)
class WindSample:
    """单步气象输入：轮毂/参考高度风速（m/s）与空气密度（kg/m³）。"""

    wind_speed_ms: float
    air_density_kg_m3: float = 1.225

    def __post_init__(self) -> None:
        if not math.isfinite(self.wind_speed_ms) or self.wind_speed_ms < 0:
            raise ValueError(f"风速必须为非负有限值：{self.wind_speed_ms}")
        if not math.isfinite(self.air_density_kg_m3) or self.air_density_kg_m3 <= 0:
            raise ValueError(f"空气密度必须为正有限值：{self.air_density_kg_m3}")


@runtime_checkable
class WindProvider(Protocol):
    """独立于场景数据集格式的风速与空气密度供给协议。"""

    def reset(self, episode_seed: int) -> None: ...

    def sample(
        self,
        time_s: float,
        step_idx: int,
        context: Optional[Mapping[str, float]] = None,
    ) -> WindSample: ...


@runtime_checkable
class ElectricalPort(Protocol):
    """OpenDSS 电气端口适配协议，隔离具体 DSS 语法与属性联动规则。"""

    @property
    def dss_element(self) -> str: ...

    @property
    def bus(self) -> str: ...

    def attach_or_bind(self, session: Any) -> None: ...

    def build_commands(self, request: Mapping[str, float]) -> list[str]: ...


@runtime_checkable
class ExternalComponent(Protocol):
    """独立于具体任务的外部物理组件协议，可挂载至任意 DSSSession 场景。"""

    @property
    def id(self) -> str: ...

    @property
    def kind(self) -> str: ...

    @property
    def control_mode(self) -> str: ...

    @property
    def dss_element(self) -> str: ...

    @property
    def bus(self) -> str: ...

    def attach_or_bind(self, session: Any) -> None: ...

    def reset(self, episode_seed: int = 0) -> None: ...

    def step_exogenous(
        self,
        time_s: float,
        step_idx: int,
        context: Optional[Mapping[str, float]] = None,
    ) -> dict[str, float]: ...

    def action_space(self) -> Any: ...

    def compute_request(self, action: Any = None) -> tuple[dict[str, float], float]: ...

    def build_commands(self, request: Mapping[str, float]) -> tuple[list[str], dict[str, float]]: ...

    def observe(self) -> list[float]: ...

    def state_dict(self) -> dict[str, Any]: ...
