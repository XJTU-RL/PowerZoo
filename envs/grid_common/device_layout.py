"""VVC 与 DerVVC 共享的设备顺序、观测字段和模型绑定。"""

import gymnasium as gym
import numpy as np

# 顺序同时决定本地智能体的类型独热编码和全局设备观测顺序。
DEVICE_FIELDS = {
    "capacitor": "cap_statuses",
    "regcontrol": "reg_statuses",
    "storage": "bat_statuses",
    "pvsystem": "pv_statuses",
    "generator": "svg_statuses",
}
VOLTAGE_FEATURES = (
    "min_pu",
    "max_pu",
    "mean_pu",
    "violation_low_ratio",
    "violation_high_ratio",
)
CONTEXT_FIELDS = (
    "irradiance_kw_m2",
    "temperature_c_div100",
    "load.residential",
    "load.commercial",
    "load.industrial",
    "episode_progress",
)


def action_layout(groups):
    """同一轮遍历绑定设备、智能体下标与空间，保留每个智能体独立的随机状态。"""
    devices, spaces = [], []
    for kind, names, size, dimension in groups:
        for name in names:
            devices.append((kind, name))
            if size == float("inf"):
                spaces.append(gym.spaces.Box(-1, 1, (dimension,), dtype=np.float32))
            else:
                spaces.append(gym.spaces.Discrete(int(size)))
    return tuple(devices), spaces


def action_schema(devices, spaces, regulators, components=None):
    result = []
    for (kind, name), space in zip(devices, spaces, strict=True):
        entry = {"element": f"{kind}.{name}", "space": str(space)}
        if kind == "RegControl":
            reg = regulators[name]
            entry["actuator"] = {
                "element": "Transformer." + reg.transformer,
                "winding": reg.tap_winding,
            }
        elif kind == "Component" and components and name in components:
            comp = components[name]
            entry["component_type"] = comp.kind
            entry["dss_element"] = comp.dss_element
        result.append(entry)
    return result


def observation_schema(voltages, obs, basis, buses, task_fields):
    fields = []
    pairs = {12: "ab", 23: "bc", 31: "ca"}
    for bus in voltages if buses is None else buses:
        for key in voltages[bus]:
            label = f"ll_{pairs[key]}" if basis == "line_to_line" else f"phase{key}"
            fields.append(f"bus.{bus}.{label}.voltage_pu")
    if buses is not None:
        fields.extend(f"bus.voltage_stat.{name}" for name in VOLTAGE_FEATURES)
    for key in DEVICE_FIELDS.values():
        for name, value in obs[key].items():
            fields.extend(f"{key}.{name}[{i}]" for i in range(np.size(value)))
    if obs.get("component_statuses"):
        for name, value in obs["component_statuses"].items():
            fields.extend(
                f"component_statuses.{name}[{i}]" for i in range(np.size(value))
            )
    return fields + list(CONTEXT_FIELDS) + task_fields
