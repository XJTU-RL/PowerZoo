"""风光与负荷响应。只在求解器边界写入物理输入。"""

from envs.grid_common.components.protocol import WindSample
from envs.grid_common.components.wind import WindPhysicsParams, evaluate_power_curve
from powerzoo.core.scenarios import (
    BOUNDS,
    PROFILES,
    Weather,
    factors,
    load_profile,
)

__all__ = [
    "PROFILES",
    "BOUNDS",
    "Weather",
    "factors",
    "load_profile",
    "wind_fraction",
    "WIND",
    "PV",
    "apply_generation",
]

WIND = "Generator.wind"
PV = "PVSystem.solar"


def wind_fraction(speed):
    # 保留沙盘 3 / 12 / 25 m/s 假设，复用平台统一的功率曲线与切出逻辑。
    params = WindPhysicsParams(rated_kw=1, rated_kva=1, rated_ms=12)
    return evaluate_power_curve(params, WindSample(speed))[0]


def apply_generation(session, weather, capacity=None, *, has_pv=True, has_wind=True):
    if has_pv:
        session.set_pv_conditions(weather["sun"] / 1000, weather["panel"])
    if not has_wind or capacity is None:
        return None
    kw = capacity * wind_fraction(weather["speed"])
    weather["wind_kw"] = kw
    return kw
