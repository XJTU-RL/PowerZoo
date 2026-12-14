"""OpenDSS 绕组、逆变器和同帧诊断的薄适配。"""

from math import isfinite, sqrt
from powerzoo.core.device_data import (
    SVG_DEFAULTS,
    WINDINGS,
    check_curve,
    check_load_curve,
    check_windings,
)

ARRAYS = dict(rated_kv="kVs", rated_kva="kVAs", r_pct="%Rs", tap_pu="Taps")


def vector(values):
    return "[" + " ".join(f"{v:.15g}" for v in values) + "]"


def svg_template(key, bus, nodes, kv):
    """零有功 Model=1 稳态 SVG 教学模板（发出为正，吸收为负）。"""
    terminal = bus[4:] + "." + ".".join(map(str, nodes))
    initial = dict(SVG_DEFAULTS)
    cmd = (
        f"New {key} bus1={terminal} phases={len(nodes)} conn=wye kV={kv:.12g} "
        f"kW=0 kvar=0 model=1 vminpu=0.01 vmaxpu=2 status=fixed "
        f"kVA={initial['kVA']} maxkvar={initial['maxkvar']} minkvar={initial['minkvar']}"
    )
    return cmd, initial, terminal


def transformer_template(key, bus, primary_kv, count, devices):
    if type(count) is not int or count not in (2, 3):
        raise ValueError("模板只支持双绕组或三绕组")
    secondary = [key.split(".")[1] + suffix for suffix in ("_lv", "_aux")[: count - 1]]
    for name in secondary:
        if "Bus." + name in devices:
            raise ValueError("派生母线已存在，禁止并联接入")
        devices["Bus." + name] = dict(
            kind="Bus", nodes=[1, 2, 3], base_kv=0.48 / sqrt(3)
        )
    buses = " ".join([bus[4:], *secondary])
    conns = " ".join(["delta"] + ["wye"] * (count - 1))
    initial = dict(
        rated_kv=[primary_kv] + [0.48] * (count - 1),
        rated_kva=[500, 500] if count == 2 else [500, 350, 150],
        r_pct=[0.45] * count,
        tap_pu=[1] * count,
        tap_limits=[[0.9, 1.1, 32]] * count,
    )
    reactance = "XHL=3" if count == 2 else "XHL=3 XHT=4 XLT=4"
    cmd = f"New {key} phases=3 windings={count} buses=[{buses}] conns=[{conns}] {reactance} %noloadloss=0.2"
    return cmd + " " + winding_command(initial, initial), initial


def winding_command(values, original):
    check_windings(values, original, original["tap_limits"])
    return " ".join(f"{name}={vector(values[k])}" for k, name in ARRAYS.items())


def read_windings(circuit, key):
    t = circuit.Transformers
    t.Name = key.split(".")[1]
    values = {k: [] for k in WINDINGS}
    values.update(connections=[], tap_limits=[])
    for i in range(1, t.NumWindings + 1):
        t.Wdg = i
        for k, v in zip(ARRAYS, (t.kV, t.kVA, t.R, t.Tap)):
            values[k].append(v)
        values["tap_limits"].append([t.MinTap, t.MaxTap, t.NumTaps])
        values["connections"].append("Δ" if t.IsDelta else "Y")
    return values


def read_curve(session, key, prop="EffCurve", check=check_curve):
    """读取设备引用的 XYCurve 点；check 为 None 时只读不校验。"""
    name = session.read_property(key, prop).strip()
    if not name:
        return []
    curves = session.native.XYCurves
    curves.Name = name
    points = [
        list(pair) for pair in zip(curves.Xarray.tolist(), curves.Yarray.tolist())
    ]
    if check:
        check(points)
    return points


def load_curve_command(values, key, number):
    check_load_curve(values)
    name = f"studio_load_{key.split('.', 1)[1]}_{number}"
    return f"New LoadShape.{name} npts=24 interval=1 mult={vector(values)}", name


def read_load_curve(session, key):
    name = session.read_property(key, "daily").strip()
    if not name or not name.lower().startswith("studio_load_"):
        return None
    shapes = session.native.LoadShapes
    shapes.Name = name
    points = [float(v) for v in shapes.Pmult.tolist()]
    check_load_curve(points)
    return points


def curve_command(points, key, number, kind="eff", check=check_curve):
    check(points)
    x, y = zip(*points)
    name = f"studio_{kind}_{key.split('.')[1]}_{number}"
    return (
        f"New XYCurve.{name} npts={len(points)} xarray={vector(x)} yarray={vector(y)}",
        name,
    )


def transformer_metrics(circuit, key, row):
    t = circuit.Transformers
    t.Name = key.split(".")[1]
    raw = t.LossesByType
    result = {}
    if len(raw) == 6 and all(map(isfinite, raw)):
        result.update(load_loss_kw=raw[2] / 1000, no_load_loss_kw=raw[4] / 1000)
    windings = []
    for i, (p, q) in enumerate(row["powers"]):
        t.Wdg = i + 1
        start = i * row["conductors"]
        currents = row["currents_a"][start : start + row["phases"]]
        rated = row["winding_amps"][i] or None
        windings.append(
            dict(
                tap=t.Tap,
                kva=(p * p + q * q) ** 0.5,
                peak_a=max(currents),
                rated_a=rated,
                loading_pu=max(currents) / rated if rated else None,
            )
        )
    return dict(result, windings=windings)


def state_metrics(obj, fields):
    """从同一解的状态变量取值；缺失或非有限量记为 None，不填零。"""
    values = dict(zip(obj.AllVariableNames, obj.AllVariableValues))
    return {
        k: float(values[v]) if v in values and isfinite(values[v]) else None
        for k, v in fields.items()
    }


def storage_metrics(obj):
    return state_metrics(
        obj,
        dict(
            stored_kwh="kWh",
            dc_kw="DCkW",
            loss_kw="kWTotalLosses",
            inverter_kw="kWInvLosses",
            idle_kw="kWIdlingLosses",
            cell_kw="kWChDchLosses",
            efficiency="InvEff",
        ),
    )


def pv_metrics(obj):
    """光伏功率路径：组件直流、温度倍率、逆变效率与限幅前的期望交流输出。"""
    return state_metrics(
        obj,
        dict(
            dc_kw="PanelkW",
            temperature_factor="P_TFactor",
            efficiency="Efficiency",
            desired_kw="kW_out_desired",
        ),
    )
