"""同刻运行校验，仅使用帧和静态清单。"""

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


def annotate(devices, model_sha, edition, step, limits, point, frame, *, plan=None):
    loads = [key for key, d in devices.items() if d["kind"] == "Load" and d["enabled"]]
    demand = sum(frame["trace"][k]["requested"]["kw"] for k in loads)
    ports = [
        r["powers"][0][0]
        for k, r in frame["readings"].items()
        if k.startswith(("Load.", "Generator.", "Capacitor.", "Storage.", "PVSystem."))
        and r.get("enabled", True)
    ]
    frame["balance_kw"] = frame["grid"][0] - frame["losses"][0] - sum(ports)
    signature = dict(
        model=model_sha,
        plan=plan,
        edition=edition,
        mode=point.mode,
        weights=(point.decision or {}).get("weights"),
        seconds=point.seconds,
        soc=point.soc,
        values=point.values,
        weather=frame["weather"],
        step=step,
        limits=limits,
        events=point.events,
        physics=point.physics,
        memory=point.memory,
        acted=point.acted,
    )
    fingerprint = sha256(
        json.dumps(signature, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    frame.update(
        mode=point.mode,
        locked=owned(point.mode, point.values),
        decision=point.decision,
        case_hash=fingerprint,
        indicators=indicators(frame),
        nominal_kw=sum(devices[k]["kw"] for k in loads),
        demand_kw=demand,
    )
