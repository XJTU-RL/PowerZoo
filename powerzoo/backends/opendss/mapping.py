"""把编译清单和单次完整 GridState 投影为沙盘的静态描述与动态帧。"""

from math import isfinite, hypot

from .equipment import pv_metrics, storage_metrics, transformer_metrics
from envs.grid_common.topology import is_closed, reachable_phases, source_nodes


def bus_id(terminal):
    return "Bus." + terminal.partition(".")[0].lower()


def catalog(session):
    circuit = session.native
    devices = {}
    for name in session.bus_names:
        circuit.SetActiveBus(name)
        bus = circuit.ActiveBus
        devices[bus_id(name)] = dict(
            kind="Bus",
            nodes=session.bus_phase_nodes[name],
            xy=[bus.x, bus.y] if bus.Coorddefined else None,
            base_kv=bus.kVBase,
        )
    for key in circuit.AllElementNames:
        kind, name = key.split(".", 1)
        conn = session.connection(key)
        devices[key] = dict(
            kind=kind, parents=list(dict.fromkeys(map(bus_id, conn["buses"]))), **conn
        )
        if kind == "Line":
            devices[key].update(
                normal_a=circuit.ActiveCktElement.NormalAmps,
                rating_source="OpenDSS NormalAmps，铭牌未核实",
                switch=session.read_property(key, "Switch").lower() in ("yes", "true"),
            )
        if kind == "Transformer":
            devices[key]["kvas"] = session.read_property(key, "kVAs")
    for name, reg in session.regulators.items():
        key = "RegControl." + name
        transformer = "Transformer." + reg.transformer
        devices[key].update(link=transformer, **vars(reg))
        devices[transformer]["link"] = key
    for name, svg in session.svgs.items():
        key = "Generator." + name
        devices[key].update(
            device_type="svg",
            kva=svg.kva,
            kvar_max=svg.kvar_max,
            kvar_max_abs=svg.kvar_max_abs,
            rated_current_a=svg.rated_current_a,
        )
    return devices


def native_properties(session, key):
    """仅在已发布帧上按需读取。下一次操作从 reset 开始，绝不依赖活动游标。"""
    session.require_element(key)
    circuit = session.native
    result = {}
    for name in circuit.ActiveCktElement.AllPropertyNames:
        try:
            prop = circuit.ActiveDSSElement.Properties(name)
            result[name] = [prop.Val, prop.Description]
        except Exception as exc:
            result[name] = [None, f"不可读 · {exc}"]
    return result


def phase_status(value, connected, limits):
    if value is None or not isfinite(value):
        return "缺测"
    if not connected:
        return "断开"
    if value <= 1e-6:
        return "失电"
    if value < limits[0]:
        return "低压"
    if value > limits[1]:
        return "高压"
    return "正常"


def voltage_unbalance(session, name, phases):
    """从同一解的 OpenDSS 对称分量取负序/正序，缺相时不推定为零。"""
    if set(phases) != {1, 2, 3} or any(
        v in {"缺测", "断开", "失电"} for v in phases.values()
    ):
        return None
    if session.native.SetActiveBus(name) < 0:
        return None
    seq = session.native.ActiveBus.CplxSeqVoltages
    if len(seq) != 6 or not all(map(isfinite, seq)):
        return None
    positive = hypot(*seq[2:4])
    return 100 * hypot(*seq[4:]) / positive if positive > 1e-6 else None


def bus_reading(session, name, volts, live, limits):
    phases = {
        n: phase_status(volts.get(n), (name, n) in live, limits)
        for n in session.bus_phase_nodes[name]
    }
    return dict(
        voltage=volts,
        status=phases,
        vuf_pct=voltage_unbalance(session, name, phases),
        line_voltage=session.line_to_line_voltages(name) if len(volts) > 1 else {},
    )


def element_reading(session, key, desc, state):
    kind, name = key.split(".", 1)
    if kind == "RegControl":
        return {"tap": session.regulator_tap(name)}
    if not desc["enabled"]:
        return {"enabled": False}
    branch = state.branches.get(key)
    if branch:
        data = dict(branch, closed=is_closed(branch))
        session.require_element(key)
    else:
        session.require_element(key)
        obj = session.native.ActiveCktElement
        # 单端元件的总端口功率在 GridState 中已有，避免重复读取。
        if key in state.injections:
            p, q = state.injections[key]
            ports = [[-p, -q]]
        else:
            ports = obj.TotalPowers.reshape(-1, 2).tolist()
        data = dict(powers=ports, currents_a=obj.CurrentsMagAng[::2].tolist())
    obj = session.native.ActiveCktElement
    data["conductor_pq"] = obj.Powers.reshape(-1, 2).tolist()
    if kind == "Storage":
        data["soc"] = state.storage_soc[name]
        data["storage"] = storage_metrics(obj)
    if kind == "PVSystem":
        data["pv"] = pv_metrics(obj)
    if kind == "Transformer" and branch:
        data.update(transformer_metrics(session.native, key, data))
    if kind == "Capacitor":
        data["state"] = int(sum(session.capacitor_state(name)))
    return data


def capture(session, devices, limits):
    return capture_state(session, devices, limits, session.read_state())


def capture_state(session, devices, limits, state):
    live = reachable_phases(source_nodes(session), state.branches)
    readings = {
        bus_id(name): bus_reading(session, name, volts, live, limits)
        for name, volts in state.voltages_pu.items()
    }
    for key, desc in devices.items():
        if desc["kind"] != "Bus":
            readings[key] = element_reading(session, key, desc, state)
    return dict(
        seconds=state.time_s,
        converged=state.converged,
        grid=state.grid_import,
        losses=state.losses,
        load=state.total_load_kw,
        readings=readings,
    )
