"""单变量反事实。只依赖已发布帧、设备描述和零时间求解函数。"""

from dataclasses import asdict, dataclass
from math import isclose, isfinite


@dataclass(frozen=True)
class Trial:
    device: str
    field: str
    before: float
    after: float
    unit: str


def compare_values(a, b, tolerance):
    if isinstance(a, (list, tuple)):
        return (
            isinstance(b, (list, tuple))
            and len(a) == len(b)
            and all(compare_values(x, y, tolerance) for x, y in zip(a, b))
        )
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(compare_values(v, b[k], tolerance) for k, v in a.items())
        )
    if a is None or b is None:
        return a is b
    return isclose(a, b, abs_tol=tolerance, rel_tol=0)


def check_baseline(base, copy):
    if not base["converged"] or not copy["converged"]:
        raise ValueError("基线未收敛")
    for name in ("seconds", "weather", "values"):
        if base[name] != copy[name]:
            raise ValueError(f"基线输入不一致 · {name}")
    if base["readings"].keys() != copy["readings"].keys():
        raise ValueError("复现设备清单不一致")
    for k in ("grid", "losses"):
        if not compare_values(base[k], copy[k], 1e-4):
            raise ValueError(f"基线复现超差 · {k}")
    for key, row in base["readings"].items():
        other = copy["readings"][key]
        if row.get("status") != other.get("status"):
            raise ValueError(f"基线状态不一致 · {key}")
        for k in ("soc", "tap", "state", "voltage", "closed", "currents_a", "powers"):
            tol = 1e-4 if k in ("powers", "currents_a") else 1e-7
            if k in row and not compare_values(row[k], other.get(k), tol):
                raise ValueError(f"基线复现超差 · {key} {k}")


def violation(v, limits):
    return max(0, limits[0] - v, v - limits[1])


def violations(readings):
    return {
        f"{key}.{n}:{s}"
        for key, row in readings.items()
        for n, s in row.get("status", {}).items()
        if s in ("高压", "低压")
    }


def voltage(row, phase):
    v = row.get("voltage", {}).get(phase)
    if (
        row.get("status", {}).get(phase) not in ("高压", "低压", "正常")
        or v is None
        or not isfinite(v)
    ):
        raise ValueError("目标相断开、失电或缺测，不能评估电压影响")
    return v


def branch_response(before, after):
    """逐支路取相导体电流幅值变化的最大绝对值。保留端口、导体和符号。"""
    result = []
    for key, row in before.items():
        if not row.get("closed") or not after[key].get("closed"):
            continue
        new = after[key]
        peaks = []
        for port in range(row["terminals"]):
            start = port * row["conductors"]
            points = []
            for i in range(start, start + row["phases"]):
                a, b = row["currents_a"][i], new["currents_a"][i]
                if (
                    row["nodes"][i]
                    and a is not None
                    and b is not None
                    and isfinite(a)
                    and isfinite(b)
                ):
                    points.append((b - a, row["nodes"][i]))
            if points:
                delta, node = max(points, key=lambda p: abs(p[0]))
                peaks.append(dict(port=port, phase=node, delta_a=delta))
        if row["terminals"] == 2 and peaks:
            peaks = [max(peaks, key=lambda p: abs(p["delta_a"]))]
        for item in peaks:
            if abs(item["delta_a"]) >= 0.01:
                result.append(dict(id=key, **item))
    return sorted(result, key=lambda p: -abs(p["delta_a"]))


def evaluate(base, variant, bus, phase, limits, trial, original):
    if not variant["converged"] or variant["seconds"] != base["seconds"]:
        raise ValueError("试验未收敛或物理时间改变")
    readings = variant["readings"]
    before = base["readings"]
    for key, row in before.items():
        new = readings[key]
        if row.get("soc") != new.get("soc"):
            raise ValueError("储能状态被推进")
        for n, state in row.get("status", {}).items():
            if state in ("正常", "低压", "高压"):
                voltage(new, n)
    v0 = voltage(before[bus], phase)
    v1 = voltage(readings[bus], phase)
    current = violations(readings)
    trace = variant.get("trace", {}).get(trial.device)
    power = None
    if trial.field in {"scale", "curve", "kw", "kvar", "wind", "Pmpp", "state"}:
        axis = int(trial.field in ("state", "kvar"))
        sign = 1 if trial.field in ("scale", "curve") else -1
        power = dict(
            before=sign * before[trial.device]["powers"][0][axis],
            after=sign * readings[trial.device]["powers"][0][axis],
            unit="kvar" if axis else "kW",
        )
    return dict(
        v=v1,
        delta_v=v1 - v0,
        relief=violation(v0, limits) - violation(v1, limits),
        grid_delta_kw=variant["grid"][0] - base["grid"][0],
        loss_delta_kw=variant["losses"][0] - base["losses"][0],
        resolved=sorted(original - current),
        added=sorted(current - original),
        trace=trace,
        power=power,
        response=branch_response(before, readings),
    )


def scan(model, base, bus, phase, trials, solve):
    """solve(None) 复现当前帧。每个 solve(trial) 均须从同一输入独立起算。"""
    if type(phase) is not int or phase not in (1, 2, 3) or not isinstance(bus, str):
        raise ValueError("请选择有效母线和相别")
    row = base["readings"].get(bus, {})
    v0 = voltage(row, phase)
    limits = model["limits"]
    check_baseline(base, solve(None))
    original = violations(base["readings"])
    results = []
    for trial in trials:
        item = asdict(trial)
        try:
            variant = solve(trial)
            item.update(evaluate(base, variant, bus, phase, limits, trial, original))
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            item["error"] = str(exc)
        results.append(item)
    ok = [r for r in results if "error" not in r]
    ok.sort(key=lambda r: -abs(r["delta_v"]))
    return dict(
        schema="powerzoo.diagnosis/1",
        model_sha=model["sha"],
        seconds=base["seconds"],
        version=base["version"],
        bus=bus,
        phase=phase,
        baseline=dict(
            grid=base["grid"],
            losses=base["losses"],
            weather=base["weather"],
            values=base["values"],
            soc={k: r["soc"] for k, r in base["readings"].items() if "soc" in r},
        ),
        limits=limits,
        v=v0,
        violation=violation(v0, limits),
        results=ok,
        failed=[r for r in results if "error" in r],
    )
