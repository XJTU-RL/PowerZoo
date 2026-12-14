"""从同一已求解状态计算支路负载率与电压统计，不调用 OpenDSS。"""

from math import isfinite


def line_loading(info):
    """只计实际相导体，排除中性导体。未提供有效额定电流时保留缺测。"""
    if not isfinite(info["normal_amps"]) or info["normal_amps"] <= 0:
        return None
    currents = (
        value
        for value, node in zip(info["currents_a"], info["nodes"], strict=True)
        if node in (1, 2, 3)
    )
    peak = max(currents, default=None)
    return peak / info["normal_amps"] if peak is not None else None


def transformer_loading(info, rated_amps):
    """每绕组分别检查各相。任一绕组缺额定值时不宣称整台设备合规。"""
    if not rated_amps or any(not isfinite(amps) or amps <= 0 for amps in rated_amps):
        return None
    conductors, phases = info["conductors"], info["phases"]
    currents = info["currents_a"]
    return max(
        max(currents[start : start + phases]) / amps
        for start, amps in zip(range(0, len(currents), conductors), rated_amps, strict=True)
    )


def summarize_branch_stats(branches, *, tolerance=0.0):
    """支路过载统计的三态契约（复审 4d8af3b5：未采集曾被记成 0 过载）。

    - branches 为 None（light 读取未采集）：collected=False，最大值与
      计数均为 None——未采集不等于无过载；
    - 已采集但无可评级支路（loading_pu 全 None）：collected=True、
      计数为事实值（0 条可评级过载），unrated 记录未评级数——不得
      据此宣称整个网络没有过载。
    """
    if branches is None:
        return {
            "branch_stats_collected": False,
            "max_branch_loading_pu": None,
            "branch_overload_count": None,
            "unrated_branch_count": None,
        }
    loadings = [
        branch["loading_pu"] for branch in branches.values() if branch["loading_pu"] is not None
    ]
    return {
        "branch_stats_collected": True,
        "max_branch_loading_pu": max(loadings) if loadings else None,
        "branch_overload_count": sum(x > 1 + tolerance for x in loadings),
        "unrated_branch_count": len(branches) - len(loadings),
    }


def voltage_summary(bus_voltages, low, high):
    """越限率按有效量测计算，未观测到的相不参与分母。"""
    phases = [v for values in bus_voltages.values() for v in values]
    count = sum(v < low or v > high for v in phases)
    buses = sum(any(v < low or v > high for v in values) for values in bus_voltages.values())
    measured = sum(bool(values) for values in bus_voltages.values())
    return {
        "voltage_violation_count": count if phases else None,
        "voltage_violations_per_bus": buses / measured if measured else None,
        "voltage_violation_rate": count / len(phases) if phases else None,
        "voltage_min_pu": min(phases, default=None),
        "voltage_max_pu": max(phases, default=None),
    }
