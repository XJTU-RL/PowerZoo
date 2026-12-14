"""控制权和控制前后同一时刻的物理对照。"""

from dataclasses import replace
from hashlib import sha256
import json


def owned(mode, keys):
    if mode == "manual":
        return []
    prefixes = ("RegControl.", "Capacitor.", "Storage.")
    return [k for k in keys if k.startswith(prefixes)]


def indicators(frame):
    phases = [
        (r["voltage"].get(n), state)
        for r in frame["readings"].values()
        for n, state in r.get("status", {}).items()
    ]
    volts = [v for v, state in phases if state in ("低压", "高压", "正常")]
    return dict(
        min_pu=min(volts, default=None),
        max_pu=max(volts, default=None),
        violations=sum(state in ("低压", "高压") for _, state in phases),
        missing=sum(state == "缺测" for _, state in phases),
        loss_kw=frame["losses"][0],
    )


def decide(box, point, before):
    if point.mode == "native":
        session = box.session
        session.solve(native_controls=True)
        actions = {}
        for name, reg in session.regulators.items():
            ratio = (session.regulator_tap(name) - reg.mintap) / (
                reg.maxtap - reg.mintap
            )
            actions["RegControl." + name] = round(ratio * reg.numtaps)
        for name, states in session.capacitors.items():
            if len(states) == 1:
                actions["Capacitor." + name] = int(session.capacitor_state(name)[0])
        info = dict(commands=actions)
    else:
        info = box.policies[point.mode].decide(before)
    commands = info["commands"]
    if not commands.keys() <= set(owned(point.mode, box.specs)):
        raise ValueError("控制器输出了不属于该模式的设备")
    info.update(
        before=indicators(before), previous={k: point.values[k] for k in commands}
    )
    return replace(point, values={**point.values, **commands}, decision=info)


def annotate(box, point, frame):
    loads = [
        key for key, d in box.devices.items() if d["kind"] == "Load" and d["enabled"]
    ]
    demand = sum(frame["trace"][k]["requested"]["kw"] for k in loads)
    ports = [
        r["powers"][0][0]
        for k, r in frame["readings"].items()
        if k.startswith(("Load.", "Generator.", "Capacitor.", "Storage.", "PVSystem."))
        and r.get("enabled", True)
    ]
    frame["balance_kw"] = frame["grid"][0] - frame["losses"][0] - sum(ports)
    signature = dict(
        model=box.session.model_sha256,
        edition=box.edition,
        mode=point.mode,
        weights=(point.decision or {}).get("weights"),
        seconds=point.seconds,
        soc=point.soc,
        values=point.values,
        weather=frame["weather"],
        step=box.session.step_seconds,
        limits=box.limits,
    )
    fingerprint = sha256(
        json.dumps(signature, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    frame.update(
        mode=point.mode,
        locked=owned(point.mode, box.specs),
        decision=point.decision,
        case_hash=fingerprint,
        indicators=indicators(frame),
        nominal_kw=sum(box.devices[k]["kw"] for k in loads),
        demand_kw=demand,
    )
