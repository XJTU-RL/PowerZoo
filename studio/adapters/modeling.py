"""只接受结构化模型参数，编译文本仅由固定模板生成。"""

import math
import re

from .matrices import MATRICES, matrix_value, read_matrices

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
    "Capacitor": {"kvar": ("单组无功", "kvar", 0.01, 50000)},
    "Line": {
        "Length": ("线路长度", "原生单位", 1e-7, 1e7),
        "NormAmps": ("参考载流值", "A", 0.1, 1e6),
    },
    "Transformer": {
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
}


def read_fields(session, devices):
    result = {}
    for key, device in devices.items():
        fields = FIELDS.get(device["kind"])
        if not fields or not device["enabled"]:
            continue
        values = {}
        for name in fields:
            val = session.read_property(key, name).strip("[] ")
            try:
                number = float(val)
            except ValueError:
                continue
            if math.isfinite(number):
                values[name] = number
        if device["kind"] == "Line":
            values["units"] = session.read_property(key, "Units")
            values.update(read_matrices(session, key, device["phases"]))
        result[key] = values
    return result


def create_device(change, devices):
    if change.keys() != {"kind", "name", "bus", "phases"}:
        raise ValueError("新增设备参数不完整")
    kind, name, bus, nodes = (change[k] for k in ("kind", "name", "bus", "phases"))
    if (
        kind not in TEMPLATES
        or not isinstance(name, str)
        or not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", name)
    ):
        raise ValueError("模板不支持或名称无效，请用小写字母开头的英文、数字和下划线")
    key = kind + "." + name
    if key in devices or devices.get(bus, {}).get("kind") != "Bus":
        raise ValueError("设备重名或母线不存在")
    if (
        not isinstance(nodes, list)
        or len(nodes) not in (1, 3)
        or any(type(n) is not int or n not in (1, 2, 3) for n in nodes)
        or sorted(set(nodes)) != nodes
        or not set(nodes) <= set(devices[bus]["nodes"])
    ):
        raise ValueError("仅支持本母线已有的单相或 ABC 三相")
    kv = devices[bus]["base_kv"] * (math.sqrt(3) if len(nodes) == 3 else 1)
    if not kv > 0:
        raise ValueError("接入点缺少电压基准")
    defaults = " ".join(f"{k}={v}" for k, v in TEMPLATES[kind].items())
    terminal = bus[4:] + "." + ".".join(map(str, nodes))
    return (
        key,
        f"New {key} bus1={terminal} phases={len(nodes)} conn=wye kV={kv:.12g} {defaults}",
    )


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
    devices = base.devices.copy()
    commands = []
    checks = {}
    for change in plan["changes"]:
        if not isinstance(change, dict):
            raise ValueError("模型修改必须是对象")
        if "kind" in change:
            device = change.copy()
            values = device.pop("values", None)
            key, cmd = create_device(device, devices)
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
        fields = FIELDS.get(devices[key]["kind"], {})
        values = change["values"]
        matrix_keys = set(MATRICES).intersection(base.parameters.get(key, {}))
        if not values.keys() <= fields.keys() | matrix_keys:
            raise ValueError("属性未开放建模")
        if key.startswith("Load.") and "kW" in values and "kvar" not in values:
            original = base.parameters.get(key, TEMPLATES["Load"])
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
                or (name == "Model" and int(value) != value)
            ):
                raise ValueError(
                    f"{key} {name} 需在 {low} 至 {high} 范围内并符合参数类型"
                )
            parts.append(f"{name}={value:.15g}")
            checks[key, name] = value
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
    return commands, checks, devices.keys()


def verify_model(box, checks, ids):
    if box.devices.keys() != ids:
        raise ValueError("编译后设备清单与预期不一致")
    for (key, name), value in checks.items():
        actual = box.parameters[key].get(name)
        if name == "units":
            if actual != value:
                raise ValueError(f"{key} 线路长度单位被重置")
        elif name in MATRICES:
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
