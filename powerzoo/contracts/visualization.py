"""面向研究回放的只读可视化协议。仅校验结构和计量边界，不求解潮流。"""

from math import isfinite

SCHEMA = "powerzoo.visualization.v1"
_PORTS = {
    "Bus": 0,
    "Line": 2,
    "Transformer": 2,
    "Load": 1,
    "Vsource": 1,
    "Storage": 1,
    "PVSystem": 1,
    "Generator": 1,
    "Capacitor": 1,
}
_WEATHER = {
    "cloud_pct": (0, 100),
    "wind_deg": (0, 360),
    "wind_mps": (0, None),
    "temp_c": (None, None),
    "poa_wm2": (0, None),
    "pv_kw": (0, None),
    "wind_kw": (0, None),
}


def _check(ok, path):
    if not ok:
        raise ValueError(f"可视化协议字段无效：{path}")


def _record(value, path):
    _check(isinstance(value, dict), path)
    return value


def _identifier(value, path):
    _check(
        isinstance(value, str)
        and value.strip()
        and value not in ("__proto__", "prototype", "constructor"),
        path,
    )


def _number(value, path, lower=None, upper=None):
    if value is None:
        return
    try:
        finite = type(value) in (float, int) and isfinite(value)
    except OverflowError:
        finite = False
    _check(finite, path)
    _check(lower is None or value >= lower, path)
    _check(upper is None or value <= upper, path)


def _topology(network, name):
    devices = _record(network.get("devices"), f"{name}.devices")
    _check(1 <= len(devices) <= 1024, f"{name}.devices")
    ports = {}
    buses = set()
    folded = set()
    for key, device in devices.items():
        path = f"{name}.{key}"
        _identifier(key, path)
        _check(key.lower() not in folded, path)
        folded.add(key.lower())
        kind = _record(device, path).get("kind")
        _check(isinstance(kind, str) and kind in _PORTS, path)
        _check(key.startswith(kind + ".") and key[len(kind) + 1 :].strip(), path)
        for field in ("max_kw", "max_kwh", "ramp_kw_s"):
            _number(device.get(field), f"{path}.{field}", 0)
        ports[key] = _PORTS[kind]
        if kind == "Bus":
            buses.add(key)
    _check(1 <= len(buses) <= 256, f"{name}.Bus")
    for key, device in devices.items():
        parents = device.get("parents", [])
        _check(
            isinstance(parents, list)
            and len(parents) == ports[key]
            and all(isinstance(bus, str) and bus in buses for bus in parents)
            and len(set(parents)) == len(parents),
            f"{name}.{key}.parents",
        )
    return ports


def _reading(row, count, path):
    # powers 按 parents 顺序，端口正值为流入元件的 kW 和 kvar。
    powers = row.get("powers")
    if powers is not None:
        _check(isinstance(powers, list) and len(powers) == count, f"{path}.powers")
        for i, pair in enumerate(powers):
            port = f"{path}.powers[{i}]"
            _check(isinstance(pair, list) and len(pair) == 2, port)
            for value in pair:
                _number(value, port)
    for key in ("target_kw", "set_kw", "set_kvar"):
        _number(row.get(key), f"{path}.{key}")
    _number(row.get("loading_pu"), f"{path}.loading_pu", 0)
    _number(row.get("available_kw"), f"{path}.available_kw", 0)
    _number(row.get("soc"), f"{path}.soc", 0, 1)
    for key in ("active", "closed", "enabled", "state"):
        if row.get(key) is not None:
            _check(type(row[key]) is bool, f"{path}.{key}")
    if row.get("agent_id") is not None:
        _identifier(row["agent_id"], f"{path}.agent_id")
    if row.get("voltage_pu") is not None:
        for phase, value in _record(row["voltage_pu"], f"{path}.voltage_pu").items():
            _identifier(phase, path)
            _number(value, f"{path}.voltage_pu.{phase}", 0)


def _network_frame(network, ports, path):
    readings = _record(network.get("readings"), f"{path}.readings")
    for key, row in readings.items():
        device = f"{path}.readings.{key}"
        _check(key in ports, device)
        _reading(_record(row, device), ports[key], device)
    if network.get("weather") is not None:
        weather = _record(network["weather"], f"{path}.weather")
        for field, bounds in _WEATHER.items():
            _number(weather.get(field), f"{path}.weather.{field}", *bounds)
    for key, row in _record(network.get("agents", {}), f"{path}.agents").items():
        agent = f"{path}.agents.{key}"
        _identifier(key, agent)
        _record(row, agent)
        for field in ("reward", "credit"):
            _number(row.get(field), f"{agent}.{field}")
        for field in ("observation", "action"):
            value = row.get(field)
            for item in value if isinstance(value, list) else [value]:
                _number(item, f"{agent}.{field}")


def validate_visualization(doc: dict) -> dict:
    """校验拓扑、执行时钟和稀疏量测。原样返回输入，保留缺省、null、零。"""
    _check(_record(doc, "doc").get("schema") == SCHEMA, "schema")
    networks = _record(doc.get("networks"), "networks")
    _check(1 <= len(networks) <= 32, "networks")
    topology = {}
    for name, network in networks.items():
        _identifier(name, "networks")
        topology[name] = _topology(_record(network, name), name)
    runs = doc.get("runs")
    _check(isinstance(runs, list) and 1 <= len(runs) <= 4, "runs")
    seen = set()
    clock = []
    for i, run in enumerate(runs):
        path = f"runs[{i}]"
        key = _record(run, path).get("id")
        _identifier(key, f"{path}.id")
        _check(key not in seen, f"{path}.id")
        seen.add(key)
        _check(
            run.get("source") in ("simulation", "observed", "synthetic"),
            f"{path}.source",
        )
        frames = run.get("frames")
        _check(isinstance(frames, list) and frames, f"{path}.frames")
        _check(not i or len(frames) == len(clock), f"{path}.frames")
        for j, frame in enumerate(frames):
            pos = f"{path}.frames[{j}]"
            t = _record(frame, pos).get("t_s")
            _check(t is not None, f"{pos}.t_s")
            _number(t, f"{pos}.t_s", 0)
            if i == 0:
                _check(not clock or t > clock[-1], f"{pos}.t_s")
                clock.append(t)
            else:
                _check(t == clock[j], f"{pos}.t_s")
            _number(frame.get("issued_s"), f"{pos}.issued_s", upper=t)
            _number(frame.get("received_s"), f"{pos}.received_s", lower=t)
            states = _record(frame.get("networks"), f"{pos}.networks")
            _check(states.keys() == topology.keys(), f"{pos}.networks")
            for name, state in states.items():
                _network_frame(_record(state, name), topology[name], f"{pos}.{name}")
    return doc
