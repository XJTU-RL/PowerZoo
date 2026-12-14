"""只接受结构化模型参数，编译文本仅由固定模板生成。"""

import math
import re
from functools import partial

from powerzoo.core.device_data import (
    DEFAULT_LOAD_CURVE,
    SVG_DEFAULTS,
    SVG_FIELDS,
    WINDINGS,
    check_curve_shape,
    check_efficiency_curve,
    check_efficiency_cover,
    check_svg_limits,
    check_temperature_curve,
    max_dc_pu,
    peak_factor,
)
from .equipment import (
    curve_command,
    load_curve_command,
    read_curve,
    read_load_curve,
    read_windings,
    svg_template,
    transformer_template,
    winding_command,
)
from .matrices import MATRICES, matrix_value, read_matrices

# 曲线参数 -> 回读失败时的名称。
CURVES = {
    "inverter_curve": "逆变器效率曲线",
    "temperature_curve": "温度曲线",
    "efficiency_curve": "效率曲线",
}
# 光伏曲线 -> 原生属性、曲线对象名前缀。
PV_CURVES = {
    "temperature_curve": ("P-TCurve", "pt"),
    "efficiency_curve": ("EffCurve", "eff"),
}

# 类型 -> 属性 -> 显示名称、单位、下限、上限。模型初值只在编译时读取。
FIELDS = {
    "Load": {
        "kW": ("额定有功", "kW", 0.01, 50000),
        "kvar": ("额定无功", "kvar", -50000, 50000),
        "Model": ("负荷模型", "编号", 1, 8),
    },
    "Storage": {
        "kWRated": ("额定功率", "kW", 0.1, 50000),
        "kWhRated": ("容量", "kWh", 0.1, 500000),
        "kVA": ("逆变器", "kVA", 0.1, 50000),
        "%reserve": ("保留比例", "%", 0, 100),
        "%stored": ("初始电量", "%", 0, 100),
        "%EffCharge": ("充电效率", "%", 1, 100),
        "%EffDischarge": ("放电效率", "%", 1, 100),
    },
    "Capacitor": {
        "kvar": ("总无功", "kvar", 0.01, 50000),
        "NumSteps": ("等容量组数", "组", 1, 12),
    },
    "Line": {
        "Length": ("线路长度", "原生单位", 1e-7, 1e7),
        "NormAmps": ("参考载流值", "A", 0.1, 1e6),
    },
    "Transformer": {
        "XHT": ("一三绕组电抗", "%", 1e-5, 100),
        "XLT": ("二三绕组电抗", "%", 1e-5, 100),
        "XHL": ("高低压绕组电抗", "%", 1e-5, 100),
        "%loadloss": ("负载损耗", "%", 0, 50),
        "%noloadloss": ("空载损耗", "%", 0, 50),
    },
    "RegControl": {
        "VReg": ("目标电压", "V", 1, 500),
        "Band": ("死区宽度", "V", 0.01, 100),
        "PTRatio": ("电压互感器变比", "倍", 0.1, 5000),
    },
    "Vsource": {
        "pu": ("电源电压", "pu", 0.8, 1.2),
        "Angle": ("初始相角", "°", -180, 180),
    },
    "Generator": {"kVA": ("额定容量", "kVA", 1, 50000)},
    "PVSystem": {
        "Pmpp": ("峰值功率", "kW", 1, 50000),
        "kVA": ("逆变器", "kVA", 1, 50000),
    },
}
TEMPLATES = {
    "Load": {"kW": 40, "kvar": 12, "Model": 1},
    "Storage": {
        "kWRated": 50,
        "kVA": 50,
        "kWhRated": 100,
        "%stored": 50,
        "%reserve": 10,
        "%EffCharge": 95,
        "%EffDischarge": 95,
        "%idlingkW": 0,
        "DispMode": "external",
        "state": "idling",
        "kvar": 0,
    },
    "Capacitor": {"kvar": 60},
    "Transformer": {},
    "SVG": dict(SVG_DEFAULTS),
    "VariableLoad": {"kW": 60, "kvar": 20, "Model": 1},
}
DEVICE_FIELDS = {"svg": SVG_FIELDS}


def _device_fields(device):
    return DEVICE_FIELDS.get(device.get("device_type")) or FIELDS.get(
        device["kind"], {}
    )


def read_fields(session, devices):
    result = {}
    for key, device in devices.items():
        fields = _device_fields(device)
        if not fields or not device["enabled"]:
            continue
        values = {}
        for name in fields:
            val = session.read_property(key, name).strip("[] ")
            try:
                number = (
                    sum(map(float, val.split()))
                    if key.startswith("Capacitor.") and name == "kvar"
                    else float(val)
                )
            except ValueError:
                continue
            if math.isfinite(number):
                values[name] = number
        if device["kind"] == "Line":
            values["units"] = session.read_property(key, "Units")
            values.update(read_matrices(session, key, device["phases"]))
        if device["kind"] == "Transformer":
            values.update(read_windings(session.native, key))
            if device["terminals"] < 3:
                values.pop("XHT", None)
                values.pop("XLT", None)
        if device["kind"] == "Storage":
            values["inverter_curve"] = read_curve(session, key)
        if device["kind"] == "PVSystem":
            # 只拦形状损坏的曲线：平台原始曲线可能不覆盖运行范围，由界面标注外推。
            values["temperature_curve"] = read_curve(
                session, key, "P-TCurve", check_curve_shape
            )
            values["efficiency_curve"] = read_curve(
                session, key, check=check_curve_shape
            )
            # 供界面说明效率曲线须覆盖的范围；只读派生量，不在可写属性内。
            values["max_dc_pu"] = max_dc_pu(
                values["Pmpp"], values["kVA"], peak_factor(values["temperature_curve"])
            )
        if device["kind"] == "Load":
            load_curve = read_load_curve(session, key)
            if load_curve is not None:
                values["load_curve"] = load_curve
        result[key] = values
    return result


def line_template(key, endpoints, nodes, devices, checks):
    """教学模板，长度单位 km，每公里各相独立，不模拟互阻或充电电流。"""
    terminals = []
    bases = []
    for endpoint in endpoints:
        if not re.fullmatch(r"Bus\.[a-z0-9_]+", endpoint):
            raise ValueError("线路母线标识无效")
        kv = devices[endpoint].get("base_kv")
        if type(kv) not in (int, float) or not math.isfinite(kv) or kv <= 0:
            raise ValueError("线路端点缺少有效相地电压基准")
        bases.append(kv)
        terminals.append(endpoint[4:] + "." + ".".join(map(str, nodes)))
    if endpoints[0] == endpoints[1]:
        raise ValueError("线路两端不能是同一母线")
    if not math.isclose(*bases, rel_tol=1e-9):
        raise ValueError("线路两端标称相地电压不匹配")

    n = len(nodes)
    parts = [f"New {key} phases={n} bus1={terminals[0]} bus2={terminals[1]}"]
    checks[key, "buses"] = terminals
    checks[key, "nodes"] = nodes * 2
    for field, value in (("Rmatrix", 0.4), ("Xmatrix", 0.3), ("Cmatrix", 0)):
        data = [value if i == j else 0 for i in range(n) for j in range(i + 1)]
        parts.append(f"{field}={matrix_value(field, data, n)}")
        checks[key, field] = data
    for field, value in (("units", "km"), ("Length", 0.25)):
        parts.append(f"{field}={value}")
        checks[key, field] = value
    return " ".join(parts)


def create_device(change, devices, parameters, checks):
    count = change.pop("windings", 2) if change.get("kind") == "Transformer" else None
    bus2 = change.pop("bus2", None) if change.get("kind") == "Line" else None
    if change.keys() != {"kind", "name", "bus", "phases"}:
        raise ValueError("新增设备参数不完整")
    kind, name, bus, nodes = (change[k] for k in ("kind", "name", "bus", "phases"))
    if (
        not isinstance(kind, str)
        or (kind != "Line" and kind not in TEMPLATES)
        or not isinstance(name, str)
        or not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", name)
    ):
        raise ValueError("模板不支持或名称无效，请用小写字母开头的英文、数字和下划线")
    native_kind = (
        "Generator" if kind == "SVG" else "Load" if kind == "VariableLoad" else kind
    )
    key = native_kind + "." + name
    endpoints = (bus, bus2) if kind == "Line" else (bus,)
    if key in devices or any(
        not isinstance(endpoint, str) or devices.get(endpoint, {}).get("kind") != "Bus"
        for endpoint in endpoints
    ):
        raise ValueError("设备重名或母线不存在")
    if (
        not isinstance(nodes, list)
        or len(nodes) not in (1, 3)
        or any(type(n) is not int or n not in (1, 2, 3) for n in nodes)
        or sorted(set(nodes)) != nodes
        or any(not set(nodes) <= set(devices[end]["nodes"]) for end in endpoints)
    ):
        raise ValueError("仅支持本母线已有的单相或 ABC 三相")
    if kind == "Line":
        return key, line_template(key, endpoints, nodes, devices, checks)
    kv = devices[bus]["base_kv"] * (math.sqrt(3) if len(nodes) == 3 else 1)
    if not kv > 0:
        raise ValueError("接入点缺少电压基准")
    if kind == "Transformer":
        if len(nodes) != 3:
            raise ValueError("变压器模板要求三相母线")
        cmd, initial = transformer_template(key, bus, kv, count, devices)
        parameters[key] = initial
        return key, cmd
    if kind == "SVG":
        if not re.fullmatch(r"Bus\.[a-z0-9_]+", bus):
            raise ValueError("SVG 母线标识无效")
        cmd, initial, terminal = svg_template(key, bus, nodes, kv)
        parameters[key] = initial
        checks[key, "buses"] = [terminal]
        checks[key, "nodes"] = [*nodes, 0]
        for field, value in initial.items():
            checks[key, field] = value
        return key, cmd
    defaults = " ".join(f"{k}={v}" for k, v in TEMPLATES[kind].items())
    terminal = bus[4:] + "." + ".".join(map(str, nodes))
    if kind == "VariableLoad":
        curve = list(DEFAULT_LOAD_CURVE)
        shape_cmd, shape_name = load_curve_command(curve, key, "init")
        checks[key, "load_curve"] = curve
        return (
            key,
            f"{shape_cmd}\nNew {key} bus1={terminal} phases={len(nodes)} conn=wye kV={kv:.12g} {defaults} daily={shape_name}",
        )
    return (
        key,
        f"New {key} bus1={terminal} phases={len(nodes)} conn=wye kV={kv:.12g} {defaults}",
    )


def edit_windings(key, initial, values, checks):
    merged = {k: values.get(k, checks.get((key, k), initial[k])) for k in WINDINGS}
    if "%loadloss" in values:
        if "r_pct" in values:
            raise ValueError("总负载损耗与绕组电阻不能同时指定")
        merged["r_pct"] = [values["%loadloss"] / 2] * 2 + merged["r_pct"][2:]
    # %Rs 与 %loadloss 联动，后者总是由前两个绕组派生。
    command = winding_command(merged, initial)
    for field, v in merged.items():
        checks[key, field] = v
    checks[key, "%loadloss"] = sum(merged["r_pct"][:2])
    return command


def edit_pv_curves(key, values, current, checks, number):
    """校验并生成光伏两条曲线的命令；额定量与温度倍率取前序及本条修改后的生效值。"""

    def effective(name):
        return values.get(name, checks.get((key, name), current[name]))

    commands, refs = [], []
    # PV_CURVES 先列温度曲线：它若在本条修改中，会先经校验，再供效率曲线取峰值。
    for name, (prop, prefix) in PV_CURVES.items():
        if name not in values:
            continue
        check = check_temperature_curve
        if name == "efficiency_curve":
            check = partial(
                check_efficiency_curve,
                pmpp_kw=effective("Pmpp"),
                kva=effective("kVA"),
                max_factor=peak_factor(effective("temperature_curve")),
            )
        command, curve = curve_command(
            values[name], key, number + len(commands), prefix, check
        )
        commands.append(command)
        refs.append(f"{prop}={curve}")
        checks[key, name] = values[name]
    return commands, refs


def compile_plan(plan, base):
    if (
        not isinstance(plan, dict)
        or plan.keys() != {"schema", "base", "changes"}
        or type(plan["schema"]) is not int
        or plan["schema"] != 1
        or plan["base"] != base.session.model_sha256
        or not isinstance(plan["changes"], list)
        or len(plan["changes"]) > 64
    ):
        raise ValueError("建模文件版本、原始模型摘要或修改数无效")
    parameters = base.parameters.copy()
    devices = base.devices.copy()
    commands = []
    checks = {}
    svg_elements = list(base.session.svg_elements)
    for change in plan["changes"]:
        if not isinstance(change, dict):
            raise ValueError("模型修改必须是对象")
        change = change.copy()
        change.pop("evidence", None)
        if "kind" in change:
            device = change.copy()
            values = device.pop("values", None)
            key, cmd = create_device(device, devices, parameters, checks)
            if device["kind"] == "SVG":
                devices[key] = dict(kind="Generator", device_type="svg")
                svg_elements.append(key)
            elif device["kind"] == "VariableLoad":
                devices[key] = dict(kind="Load", device_type="variable_load")
                parameters[key] = dict(
                    TEMPLATES["VariableLoad"], load_curve=list(DEFAULT_LOAD_CURVE)
                )
            else:
                devices[key] = dict(kind=device["kind"])
            commands.append(cmd)
            if "values" not in change:
                continue
            change = {"id": key, "values": values}
        if (
            change.keys() != {"id", "values"}
            or change["id"] not in devices
            or not isinstance(change["values"], dict)
            or not change["values"]
        ):
            raise ValueError("未知设备或属性为空")
        key = change["id"]
        fields = _device_fields(devices[key])
        values = change["values"]
        matrix_keys = set(MATRICES).intersection(base.parameters.get(key, {}))
        extra = set()
        if key.startswith("Transformer."):
            extra = set(WINDINGS)
            if len(parameters[key]["rated_kv"]) < 3 and values.keys() & {"XHT", "XLT"}:
                raise ValueError("没有第三绕组")
        if key.startswith("Storage."):
            extra = {"inverter_curve"}
        if devices[key]["kind"] == "PVSystem":
            extra = set(PV_CURVES)
        if key.startswith("Load."):
            extra = {"load_curve"}
        if not values.keys() <= fields.keys() | matrix_keys | extra:
            raise ValueError("属性未开放建模")
        if key.startswith("Load.") and "kW" in values and "kvar" not in values:
            original = parameters.get(key, TEMPLATES["Load"])
            values = dict(values, kvar=checks.get((key, "kvar"), original["kvar"]))
        if key.startswith("Storage.") and ("kWRated" in values or "kWhRated" in values):
            # DSS 重设额定量时会隐式充满电池并重设逆变器，保留原方案中未改的值。
            original = base.parameters.get(key, TEMPLATES["Storage"])
            values = values.copy()
            for name in ("kVA", "kWhRated", "%stored"):
                values.setdefault(name, checks.get((key, name), original[name]))
        parts = []
        for name, (_, _, low, high) in fields.items():
            if name not in values:
                continue
            value = values[name]
            if (
                type(value) not in (int, float)
                or not low <= value <= high
                or (name in ("Model", "NumSteps") and int(value) != value)
            ):
                raise ValueError(
                    f"{key} {name} 需在 {low} 至 {high} 范围内并符合参数类型"
                )
            parts.append(f"{name}={value:.15g}")
            checks[key, name] = value
        if key.startswith("Capacitor.") and (
            "NumSteps" in values or parameters.get(key, {}).get("NumSteps", 1) > 1
        ):
            n = int(values.get("NumSteps", parameters.get(key, {}).get("NumSteps", 1)))
            total = values.get(
                "kvar", parameters.get(key, TEMPLATES["Capacitor"])["kvar"]
            )
            parts = [
                f"NumSteps={n}",
                "kvar=[" + " ".join([format(total / n, ".15g")] * n) + "]",
                "states=[" + " ".join(["1"] * n) + "]",
            ]
        if devices[key].get("device_type") == "svg":
            merged = {
                name: checks.get((key, name), parameters[key][name])
                for name in SVG_FIELDS
            }
            check_svg_limits(merged["kVA"], merged["maxkvar"], merged["minkvar"])
        if "inverter_curve" in values:
            points = values["inverter_curve"]
            cmd, curve = curve_command(points, key, len(commands))
            commands.append(cmd)
            parts.append(f"EffCurve={curve}")
            checks[key, "inverter_curve"] = points
        if devices[key]["kind"] == "PVSystem":
            new, refs = edit_pv_curves(
                key, values, parameters[key], checks, len(commands)
            )
            commands.extend(new)
            parts.extend(refs)
            # 额定量与曲线互相约束，编译后按回读值核对；未改动的光伏不追溯。
            checks[key, "efficiency_cover"] = True
        if "load_curve" in values:
            curve_points = values["load_curve"]
            cmd, shape = load_curve_command(curve_points, key, len(commands))
            commands.append(cmd)
            parts.append(f"daily={shape}")
            checks[key, "load_curve"] = curve_points
        if key.startswith("Transformer.") and (
            values.keys() & WINDINGS.keys() or "%loadloss" in values
        ):
            parts.append(edit_windings(key, parameters[key], values, checks))
        if matrix_keys.intersection(values):
            # 分离 LineCode 会重置单位并恢复其他矩阵的原始量纲，必须同组写回。
            original = base.parameters[key]
            if matrix_keys != set(MATRICES):
                raise ValueError("矩阵组不完整，不能分离 LineCode")
            for name in MATRICES:
                value = values.get(name, checks.get((key, name), original[name]))
                raw = matrix_value(name, value, devices[key]["phases"])
                parts.append(f"{name}={raw}")
                checks[key, name] = value
            unit = original["units"]
            if unit not in {"none", "mi", "kft", "km", "m", "ft", "in", "cm", "mm"}:
                raise ValueError("无法识别线路长度单位")
            parts.append("units=" + unit)
            checks[key, "units"] = unit
        commands.append(f"Edit {key} " + " ".join(parts))
    return commands, checks, devices.keys(), tuple(svg_elements)


def verify_model(box, checks, ids, svg_elements=()):
    if box.devices.keys() != ids:
        raise ValueError("编译后设备清单与预期不一致")
    if tuple(box.session.svg_elements) != tuple(svg_elements):
        raise ValueError("编译后 SVG 绑定清单与预期不一致")
    for key in svg_elements:
        name = key.split(".", 1)[1]
        if box.devices[key].get("device_type") != "svg" or name not in box.session.svgs:
            raise ValueError(f"{key} 未完成 SVG 原生绑定")
    for (key, name), value in checks.items():
        if name == "efficiency_cover":
            params = box.parameters[key]
            if params["efficiency_curve"]:
                check_efficiency_cover(
                    params["efficiency_curve"],
                    params["Pmpp"],
                    params["kVA"],
                    peak_factor(params["temperature_curve"]),
                )
            continue
        if name in ("buses", "nodes"):
            if box.devices[key][name] != value:
                raise ValueError(f"{key} 接线或相序回读不一致")
            continue
        actual = box.parameters[key].get(name)
        if name == "units":
            if actual != value:
                raise ValueError(f"{key} 线路长度单位被重置")
        elif name in CURVES:
            if (
                not actual
                or len(actual) != len(value)
                or any(
                    not math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12)
                    for a, b in zip(actual, value)
                    for x, y in zip(a, b)
                )
            ):
                raise ValueError(f"{key} {CURVES[name]}回读不一致")
        elif name == "load_curve":
            if (
                not actual
                or len(actual) != len(value)
                or any(
                    not math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-12)
                    for x, y in zip(value, actual)
                )
            ):
                raise ValueError(f"{key} 24 小时负荷曲线回读不一致")
        elif name in MATRICES or name in WINDINGS:
            if (
                not isinstance(actual, list)
                or len(actual) != len(value)
                or any(
                    not math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-12)
                    for x, y in zip(value, actual)
                )
            ):
                raise ValueError(f"{key} {name} 矩阵回读不一致")
        elif actual is None or not math.isclose(
            actual, value, rel_tol=1e-7, abs_tol=1e-8
        ):
            raise ValueError(f"{key} {name} 被原生关联参数改写，请联合调整")
    for key, values in box.parameters.items():
        if key.startswith("Storage.") and values["kWRated"] > values["kVA"]:
            raise ValueError("储能额定功率不能超过逆变器容量，请联合修改")
        if box.devices[key].get("device_type") == "svg":
            check_svg_limits(values["kVA"], values["maxkvar"], values["minkvar"])
