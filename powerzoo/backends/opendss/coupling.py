"""将外部环境和区间初态转换为求解器输入，不改写训练会话。"""

from powerzoo.core.physics import climate, resistance
from .matrices import MATRICES, matrix_value
from .weather import PV, WIND


def couple(session, point, devices, requests, weather):
    c = point.physics
    if not c:
        return {}, weather
    if weather is None:
        raise ValueError("耦合需要气象输入")
    field = climate(c, weather, point.seconds, devices)
    hour = weather["hour"]
    for key, local in field.items():
        d = devices[key]
        old = point.memory.get(key, {})
        if d["kind"] == "Line" and d.get("thermal_input"):
            params = d["thermal_input"]
            ratio = resistance(old.get("temperature_c", local["ambient"]))
            pieces = []
            for name in MATRICES:
                vals = params[name]
                if name == "Rmatrix":
                    vals = [v * ratio for v in vals]
                pieces.append(name + "=" + matrix_value(name, vals, d["phases"]))
            session.command(
                f"Edit {key} " + " ".join(pieces) + " units=" + params["units"]
            )
            local["resistance_ratio"] = ratio
        if key not in requests:
            continue
        if d["kind"] == "Load" and d["profile"] == "工厂":
            # 静态感应电机近似，有功恒功率分量与无功阻抗分量。其余按 ZIP。
            m = c["motor_pct"] * 0.01
            z, i = 0.3 * (1 - m), 0.2 * (1 - m)
            zipv = [z, i, 1 - z - i, z + m, i, 1 - z - i - m, 0.7]
            session.command(
                f"Edit {key} Model=8 ZIPV=[" + " ".join(f"{x:.12g}" for x in zipv) + "]"
            )
            local["zipv"] = zipv
        elif d["kind"] == "Load":
            from powerzoo.core.physics import cooling

            hvac = cooling(
                c,
                local["ambient"],
                old.get("indoor_c", c["hvac_target"]),
                local["humidity"],
            )
            local["hvac_pu"] = hvac
            requests[key]["kw"] += d["kw"] * hvac
        if key == c["ev"]:
            connected = (hour - c["arrival"]) % 24 < (
                c["departure"] - c["arrival"]
            ) % 24
            local["connected"] = connected
            requests[key]["kw"] = (
                max(-d["max_kw"], min(d["max_kw"], c["v2g_kw"])) if connected else 0
            )
    source = weather.copy()
    if PV in field:
        source.update(sun=field[PV]["sun"], panel=field[PV]["panel"])
    if WIND in field:
        source["speed"] = field[WIND]["speed"]
    return field, source


def capacitor_steps(session, requests):
    trace = {}
    for name, states in session.capacitors.items():
        key = "Capacitor." + name
        if len(states) == 1 or key not in requests:
            continue
        req = requests.pop(key)
        steps = int(req["state"])
        if not 0 <= steps <= len(states):
            raise ValueError("电容步数越界")
        session.command(
            f"Edit {key} states=["
            + " ".join(str(int(i < steps)) for i in range(len(states)))
            + "]"
        )
        trace[key] = dict(
            requested=req,
            applied=req,
            measured=dict(state=int(sum(session.capacitor_state(name)))),
        )
    return trace
