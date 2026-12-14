"""风光与负荷响应。只在求解器边界写入物理输入。"""

from studio.scenarios import (
    BOUNDS,
    PROFILES,
    Weather,
    factors,
    load_profile,
    wind_fraction,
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


def apply_generation(session, weather, capacity=None, *, has_pv=True, has_wind=True):
    if has_pv:
        session.set_pv_conditions(weather["sun"] / 1000, weather["panel"])
    if not has_wind or capacity is None:
        return None
    kw = capacity * wind_fraction(weather["speed"])
    weather["wind_kw"] = kw
    return kw
