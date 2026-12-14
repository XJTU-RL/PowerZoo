"""与求解器无关的实验参数和能量核算。所有功率均以 kW、能量以 kWh 表示。"""

from math import isclose, isfinite

WINDINGS = {
    "rated_kv": ("额定电压", "kV", 0.01, 1000),
    "rated_kva": ("额定容量", "kVA", 0.1, 1000000),
    "r_pct": ("绕组电阻", "%", 0, 25),
    "tap_pu": ("初始分接比", "pu", 0.5, 1.5),
}
SVG_FIELDS = {
    "kVA": ("额定容量", "kVA", 1, 50000),
    "maxkvar": ("无功发出上限", "kvar", 0.1, 50000),
    "minkvar": ("无功吸收下限", "kvar", -50000, -0.1),
}
SVG_DEFAULTS = {"kVA": 100, "maxkvar": 100, "minkvar": -100}
DEFAULT_LOAD_CURVE = [
    0.45, 0.42, 0.40, 0.38, 0.42, 0.55, 0.72, 0.90,
    1.05, 1.15, 1.20, 1.18, 1.12, 1.10, 1.15, 1.22,
    1.32, 1.48, 1.62, 1.70, 1.55, 1.25, 0.90, 0.62,
]


def check_load_curve(values):
    """校验 24 小时逐小时负荷倍率曲线（无量纲倍率，范围 0 至 3.0）。"""
    if (
        not isinstance(values, list)
        or len(values) != 24
        or any(
            type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 3.0
            for v in values
        )
    ):
        raise ValueError("24 小时负荷曲线需含 24 个 0 至 3.0 的有限倍率数值")


def check_svg_limits(kva, max_kvar, min_kvar):
    """校验 SVG 额定容量与双向无功边界（发出为正，吸收为负）。"""
    for value in (kva, max_kvar, min_kvar):
        if type(value) not in (int, float) or not isfinite(value):
            raise ValueError("SVG 参数必须为有限数值")
    if kva <= 0 or not (min_kvar < 0 < max_kvar):
        raise ValueError("SVG 需要正的额定容量与正负双向无功边界")
    if max_kvar > kva or -min_kvar > kva:
        raise ValueError("SVG 无功上下限不能超过额定容量 kVA，请联合修改")


def numbers(values, count, low, high):
    return (
        isinstance(values, list)
        and len(values) == count
        and all(type(v) in (int, float) and low <= v <= high for v in values)
    )


def check_windings(values, original, limits):
    count = len(original["rated_kv"])
    for key, (_, _, low, high) in WINDINGS.items():
        if not numbers(values[key], count, low, high):
            raise ValueError(f"{key} 需要 {count} 个 {low} 至 {high} 的数值")
    for i, (low, high, steps) in enumerate(limits):
        if not 0.8 <= values["rated_kv"][i] / original["rated_kv"][i] <= 1.2:
            raise ValueError("额定电压偏离原铭牌超过 20%，需要单独设计接线")
        tap = values["tap_pu"][i]
        if tap == original["tap_pu"][i]:
            continue
        if not steps or not low <= tap <= high or high <= low:
            raise ValueError("分接比超出可调范围")
        position = (tap - low) * steps / (high - low)
        if not isclose(position, round(position), abs_tol=1e-7):
            raise ValueError("分接比必须落在实际档位上")


def check_curve(points):
    if (
        not isinstance(points, list)
        or not 2 <= len(points) <= 16
        or any(not numbers(p, 2, 0, 1) or p[1] < 0.5 for p in points)
        or points[0][0] != 0
        or points[-1][0] != 1
    ):
        raise ValueError("逆变器曲线需 2–16 点，横轴覆盖 0–1，效率在 0.5–1")
    for (x, y), (u, v) in zip(points, points[1:]):
        # 限制斜率，使充电方向 Pdc / η(Pdc) 严格递增。
        if u - x < 1e-5 or v < y or (v - y) * u >= v * (u - x):
            raise ValueError("功率点须递增，效率须非递减，充电映射须可逆")


def discharge_limit(dc_kw, kva, points):
    """把可用直流功率映射到交流侧。曲线定义域之外不外推。"""
    x = min(1, max(0, dc_kw / kva))
    for (a, b), (c, d) in zip(points, points[1:]):
        if x <= c:
            return x * kva * (b + (d - b) * (x - a) / (c - a))
    raise ValueError("效率曲线范围不完整")


def balance(start, end, export_kw, losses_kw, hours):
    result = dict(
        start_kwh=start,
        end_kwh=end,
        ac_kwh=export_kw * hours,
        losses_kwh=None,
        residual_kwh=None,
    )
    if losses_kw is not None:
        result["losses_kwh"] = losses_kw * hours
        result["residual_kwh"] = end - start + (export_kw + losses_kw) * hours
    return result
