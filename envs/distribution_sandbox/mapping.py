"""旧导入路径，实现由配电后端提供。"""

from powerzoo.backends.opendss.mapping import (
    bus_id,
    bus_reading,
    capture,
    capture_state,
    catalog,
    element_reading,
    native_properties,
    phase_status,
)

__all__ = [
    "bus_id",
    "bus_reading",
    "capture",
    "capture_state",
    "catalog",
    "element_reading",
    "native_properties",
    "phase_status",
]
