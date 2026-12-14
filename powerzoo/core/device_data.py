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
    0.45,
    0.42,
    0.40,
    0.38,
    0.42,
    0.55,
    0.72,
    0.90,
    1.05,
    1.15,
    1.20,
    1.18,
    1.12,
    1.10,
    1.15,
    1.22,
    1.32,
    1.48,
    1.62,
    1.70,
    1.55,
    1.25,
    0.90,
    0.62,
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


# 天气协议允许的组件温度与辐照范围。
PANEL_TEMPERATURES = (-50, 110)
IRRADIANCE_W_M2 = (0, 1200)
# OpenDSS 对光伏的温度、效率两条曲线都在定义域外按端段斜率线性外推，范围只能由输入保证。


def check_curve_shape(points):
    """2–16 个有限的 [横坐标, 纵坐标] 数值点，横坐标间距足以按 15 位有效数字区分。"""
    if not (
        isinstance(points, list)
        and 2 <= len(points) <= 16
        and all(numbers(p, 2, -1e9, 1e9) for p in points)
        and all(
            b[0] - a[0] >= 1e-9 * max(1.0, abs(a[0]), abs(b[0]))
            for a, b in zip(points, points[1:])
        )
    ):
        raise ValueError("曲线需 2–16 点，横坐标递增且间距不小于相对 1e-9，数值有限")


def check_temperature_curve(points):
    """组件温度 °C 对 Pmpp 倍率，倍率为 1 的温度即 Pmpp 的定义温度。"""
    check_curve_shape(points)
    if (
        any(p[1] <= 0 or p[1] > 2 for p in points)
        or points[0][0] > PANEL_TEMPERATURES[0]
        or points[-1][0] < PANEL_TEMPERATURES[1]
    ):
        raise ValueError("温度曲线需覆盖 -50 至 110 °C，倍率在 0 至 2 之间")
    factors = [p[1] for p in points]
    if not min(factors) <= 1 <= max(factors):
        raise ValueError("温度曲线须经过倍率 1.0，该温度即 Pmpp 的定义温度")


def interpolate(points, x):
    """按相邻点线性插值；定义域外用端段斜率线性外推，与 OpenDSS 的 XYCurve 一致。"""
    (a, b), (c, d) = next(
        ((p, q) for p, q in zip(points, points[1:]) if x <= q[0]), points[-2:]
    )
    return b + (d - b) * (x - a) / (c - a)


def peak_factor(points):
    """天气协议允许范围内的最高温度倍率；没有曲线时引擎不修正，记为 1。

    取允许范围内的控制点和两个温度边界上的取值。曲线没覆盖到的温度按引擎的做法外推：
    平台原始曲线从 0 °C 起，在 −50 °C 处为 1.6。范围外的控制点不可达，不计入。
    """
    if not points:
        return 1.0
    low, high = PANEL_TEMPERATURES
    return max(
        [interpolate(points, low), interpolate(points, high)]
        + [p[1] for p in points if low <= p[0] <= high]
    )


def max_dc_pu(pmpp_kw, kva, max_factor):
    """最大直流功率相对逆变器 kVA 的标幺值：Pmpp × 最高辐照 × 最高温度倍率。"""
    return pmpp_kw * IRRADIANCE_W_M2[1] / 1000 * max_factor / kva


def check_efficiency_cover(points, pmpp_kw, kva, max_factor):
    """效率曲线须覆盖最大直流，否则引擎外推出的效率可能超过 1。"""
    reach = max_dc_pu(pmpp_kw, kva, max_factor)
    if not points or points[-1][0] < reach - 1e-9:
        raise ValueError(
            f"效率曲线横坐标须覆盖到最大直流 {reach:.3f} pu，请联合修改曲线或额定量"
        )


def check_efficiency_curve(points, pmpp_kw, kva, max_factor):
    """直流功率 / 逆变器 kVA 对效率。"""
    check_curve_shape(points)
    if points[0][0] != 0 or any(p[1] < 0.5 or p[1] > 1 for p in points):
        raise ValueError("效率曲线横坐标须从 0 起，效率在 0.5–1")
    check_efficiency_cover(points, pmpp_kw, kva, max_factor)
    for (x, y), (u, v) in zip(points, points[1:]):
        # 引擎线性插值的是效率：效率下降段内 x·η(x) 的斜率在右端最小，为负则出力在区间内回落。
        if v < y and v * (2 * u - x) < y * u:
            raise ValueError(
                "效率下降过快会使交流出力在区间内回落，出力须随直流功率不递减"
            )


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
