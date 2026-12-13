"""旧导入路径，实际实现位于 Studio。"""

from studio.adapters.weather import (
    BOUNDS,
    PROFILES,
    PV,
    WIND,
    Weather,
    apply_generation,
    factors,
    load_profile,
    wind_fraction,
)

__all__ = [
    "BOUNDS",
    "PROFILES",
    "PV",
    "WIND",
    "Weather",
    "apply_generation",
    "factors",
    "load_profile",
    "wind_fraction",
]
