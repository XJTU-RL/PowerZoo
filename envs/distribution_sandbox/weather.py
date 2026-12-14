"""旧导入路径，实现由配电后端提供。"""

from powerzoo.backends.opendss.weather import (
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
