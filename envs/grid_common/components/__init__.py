"""独立于具体任务场景的可插拔外部物理组件库。"""

from envs.grid_common.components.exogenous import (
    CsvWindProvider,
    ScenarioWindProvider,
    SyntheticWindProvider,
    build_wind_provider,
)
from envs.grid_common.components.ports import GeneratorPort
from envs.grid_common.components.protocol import (
    AttachSpec,
    ComponentSpec,
    ElectricalPort,
    ExternalComponent,
    WindProvider,
    WindSample,
)
from envs.grid_common.components.registry import (
    build_component,
    list_component_types,
    register_component,
    unregister_component,
)
from envs.grid_common.components.wind import (
    BETZ_LIMIT,
    DEFAULT_HEIER_COEFFS,
    WindPhysicsParams,
    WindTurbineComponent,
    evaluate_aerodynamic,
    evaluate_available_kw,
    evaluate_power_curve,
    heier_cp,
    normalize_wind_speed_iec,
    wind_pq_request,
    wind_shear_speed,
)

__all__ = [
    "AttachSpec",
    "BETZ_LIMIT",
    "ComponentSpec",
    "CsvWindProvider",
    "DEFAULT_HEIER_COEFFS",
    "ElectricalPort",
    "ExternalComponent",
    "GeneratorPort",
    "ScenarioWindProvider",
    "SyntheticWindProvider",
    "WindPhysicsParams",
    "WindProvider",
    "WindSample",
    "WindTurbineComponent",
    "build_component",
    "build_wind_provider",
    "evaluate_aerodynamic",
    "evaluate_available_kw",
    "evaluate_power_curve",
    "heier_cp",
    "list_component_types",
    "normalize_wind_speed_iec",
    "register_component",
    "unregister_component",
    "wind_pq_request",
    "wind_shear_speed",
]
