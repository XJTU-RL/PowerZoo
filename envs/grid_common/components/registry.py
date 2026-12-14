"""外部物理组件工厂注册表：新增设备类型只需注册，无需修改主仿真循环。"""

from __future__ import annotations

from typing import Any, Callable, Mapping

from envs.grid_common.components.protocol import ComponentSpec, ExternalComponent
from envs.grid_common.components.wind import WindTurbineComponent

ComponentBuilder = Callable[[ComponentSpec], ExternalComponent]

_COMPONENT_REGISTRY: dict[str, ComponentBuilder] = {
    "wind_turbine": WindTurbineComponent,
}


def register_component(
    kind: str,
    builder: ComponentBuilder,
    *,
    override: bool = False,
) -> None:
    """注册新外部物理组件构造器。"""
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("组件类型名必须为非空字符串")
    key = kind.strip()
    if not callable(builder):
        raise TypeError("组件构造器必须可调用")
    if key in _COMPONENT_REGISTRY and not override:
        raise ValueError(f"组件类型 {key!r} 已存在；如需覆盖请显式传入 override=True")
    _COMPONENT_REGISTRY[key] = builder


def unregister_component(kind: str) -> None:
    if kind not in _COMPONENT_REGISTRY:
        raise KeyError(f"未注册的组件类型：{kind!r}")
    _COMPONENT_REGISTRY.pop(kind)


def list_component_types() -> tuple[str, ...]:
    return tuple(sorted(_COMPONENT_REGISTRY))


def build_component(raw: ComponentSpec | Mapping[str, Any]) -> ExternalComponent:
    spec = ComponentSpec.from_mapping(raw)
    builder = _COMPONENT_REGISTRY.get(spec.type)
    if builder is None:
        raise ValueError(
            f"未知外部组件类型 {spec.type!r}；已注册类型：{list_component_types()}"
        )
    return builder(spec)
