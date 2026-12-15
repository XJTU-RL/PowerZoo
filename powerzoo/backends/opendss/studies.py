"""隔离潮流研究。候选域、基线和未满足约束均随结果交付。"""

from contextlib import closing
from dataclasses import replace
from itertools import product
from random import Random
from powerzoo.core.assessment import indicators
from .simulation import change
from .diagnosis import simulate, freeze_loads


def evaluation(devices, frame):
    rows = frame["readings"]
    thermal = {}
    unknown = []
    for key, d in devices.items():
        if d["kind"] != "Line" or not d["enabled"]:
            continue
        pu = rows[key].get("loading_pu")
        if pu is None or d["rating_grade"] not in ("A", "B"):
            unknown.append(key)
        if pu is not None and pu > 1:
            thermal[key] = dict(pu=pu, grade=d["rating_grade"])
    result = indicators(frame)
    disconnected = sum(
        status in ("断开", "失电")
        for r in rows.values()
        for status in r.get("status", {}).values()
    )
    breached = sum(r["grade"] in ("A", "B") for r in thermal.values())
    return dict(
        **result,
        disconnected=disconnected,
        exceeded=thermal,
        unverified=unknown,
        feasible=not (
            disconnected
            or breached
            or result["missing"]
            or result["violations"]
            or unknown
        ),
        grid_kw=frame["grid"][0],
        load_kw=frame["load"]
    )


def gradients(box, point, load, bus, phase, line):
    if not (
        load in point.values
        and load.startswith("Load.")
        and bus in box.devices
        and type(phase) is int
        and phase in box.frame["readings"][bus].get("voltage", {})
        and line in box.devices
        and line.startswith("Line.")
        and box.devices[line]["enabled"]
    ):
        raise ValueError("请选择在运负荷、母线相别和支路")

    def response(field, delta):
        def perturb(session, trace):
            req = trace[load]["applied"].copy()
            req[field] += delta
            trace.update(session.apply({load: req}))

        box.restore(point)
        rows = box.sample(point, intervention=perturb)["readings"]
        if (
            rows[bus]["status"][phase] not in ("正常", "低压", "高压")
            or not rows[line]["closed"]
        ):
            raise ValueError("目标支路或相别不可达")
        return [rows[bus]["voltage"][phase], *rows[line]["currents_a"]]

    result = {}
    for field in ("kw", "kvar"):
        hi = response(field, 1)
        lo = response(field, -1)
        diff = [(a - b) / 2 for a, b in zip(hi, lo)]
        result[field] = dict(voltage_pu=diff[0], currents_a=diff[1:])
    return dict(
        load=load, bus=bus, phase=phase, line=line, half_width=1, derivative=result
    )


def interventions(copy, point, changes):
    if not isinstance(changes, dict) or not 1 <= len(changes) <= 16:
        raise ValueError("请选择 1 至 16 台设备")
    for key, v in changes.items():
        point = change(point, copy.specs, key, v)
    return point


def optimize(box, point, keys, price):
    if (
        not isinstance(keys, list)
        or not 1 <= len(keys) <= 4
        or len(set(keys)) != len(keys)
        or type(price) not in (int, float)
        or not 0 <= price <= 1000
    ):
        raise ValueError("需 1 至 4 台设备及非负动作代价")
    domains = {}
    for key in keys:
        if key not in point.values or not key.startswith(("RegControl.", "Capacitor.")):
            raise ValueError("局部离散优化仅允许调压器和电容")
        i = point.values[key]
        domains[key] = list(range(max(0, i - 1), min(i + 1, box.specs[key]["max"]) + 1))
    best = None
    failures = []
    count = 0
    for values in product(*domains.values()):
        changes = dict(zip(keys, values))
        trial = interventions(box, point, changes)
        try:
            metrics = evaluation(box.devices, simulate(box, trial, None))
        except (ValueError, RuntimeError) as exc:
            failures.append(dict(commands=changes, error=str(exc)))
            continue
        cost = sum(abs(point.values[k] - v) for k, v in changes.items()) * price
        count += 1
        # 先约束、后经济性。未知定额不能据此判为可行。
        rank = (
            metrics["missing"] + metrics["disconnected"],
            metrics["violations"]
            + sum(d["grade"] in ("A", "B") for d in metrics["exceeded"].values()),
            metrics["loss_kw"] + cost,
        )
        if best is None or rank < best[0]:
            best = (
                rank,
                dict(
                    commands=changes,
                    action_cost_kw=cost,
                    objective=rank[-1],
                    result=metrics,
                ),
            )
    if not best:
        raise ValueError("没有收敛的候选")
    return dict(domains=domains, solved=count, failed=failures, best=best[1])


def risk(box, point, seed=34, count=12):
    if type(seed) is not int or type(count) is not int or not 2 <= count <= 48:
        raise ValueError("风险样本须为 2–48 组")
    rng = Random(seed)
    samples = []
    for i in range(count):
        scale = rng.uniform(0.85, 1.15)
        weather = point.weather
        if hasattr(weather, "spread"):
            weather = replace(
                weather, seed=rng.randrange(1000000), spread=max(weather.spread, 30)
            )
        trial = replace(
            point,
            weather=weather,
            values={
                k: (min(2, v * scale) if k.startswith("Load.") else v)
                for k, v in point.values.items()
            },
        )
        try:
            f = simulate(box, trial, None)
            samples.append(
                dict(
                    scale=scale,
                    **indicators(f),
                    sun=(f["weather"] or {}).get("sun"),
                    wind=(f["weather"] or {}).get("speed")
                )
            )
        except (ValueError, RuntimeError) as exc:
            samples.append(dict(scale=scale, error=str(exc)))
    valid = [r for r in samples if "violations" in r and not r["missing"]]
    return dict(
        seed=seed,
        samples=samples,
        valid=len(valid),
        fraction=(
            sum(r["violations"] > 0 for r in valid) / len(valid) if valid else None
        ),
    )


def outage(box, point, line):
    if (
        line not in box.devices
        or not line.startswith("Line.")
        or not box.frame["readings"][line].get("closed")
    ):
        raise ValueError("须选择在运闭合线路")

    def disconnect(session, trace):
        session.require_element(line)
        session.native.ActiveCktElement.Open(1, 0)
        if not session.native.ActiveCktElement.IsOpen(1, 0):
            raise ValueError("线路未断开")

    box.restore(point)
    frame = box.sample(point, intervention=disconnect)
    return dict(line=line, result=evaluation(box.devices, frame))


def analyze(factory, source, kind, **args):
    if kind == "timeline" and args.keys() == {"line"}:
        line = args["line"]
        if line not in source.timeline[-1]["lines"]:
            raise ValueError("未找到线路")
        return dict(
            points=[
                dict(
                    seconds=row["seconds"],
                    p_kw=row["lines"].get(line),
                    actions=row["actions"],
                    settled=(
                        {k: v for k, v in row["settled"].items() if k != "devices"}
                        if row["settled"]
                        else None
                    ),
                )
                for row in source.timeline
            ]
        )
    point = source.history[-1]
    report = dict(
        case_hash=source.frame["case_hash"],
        kind=kind,
        baseline=evaluation(source.devices, source.frame),
    )

    def stats(frame):
        return evaluation(source.devices, frame)

    if kind == "compare" and not args:
        arms = {}
        # 以决策前同一份输入分叉，储能在保持组设为待机。
        for mode in source.modes:
            if point.physics and mode in source.policies:
                continue
            with closing(source.fork(factory, len(source.history) - 1)) as box:
                trial = hold(point)
                f = box._solve(replace(trial, mode=mode), False)[1]
                arms[mode] = dict(
                    result=stats(f), commands=(f["decision"] or {}).get("commands", {})
                )
        return dict(report, arms=arms)
    with closing(source.fork(factory, len(source.history) - 1)) as box:
        frozen = replace(freeze_loads(point), mode="manual", decision=None)
        if kind == "joint" and args.keys() == {"changes"}:
            trial = interventions(box, frozen, **args)
            f = simulate(box, trial, None)
            return dict(
                report,
                result=stats(f),
                trace={k: f["trace"].get(k) for k in args["changes"]},
            )
        if kind == "ablate" and args.keys() <= {"key"}:
            trial = hold(point, args.get("key"))
            result = stats(simulate(box, trial, None))
            return dict(
                report,
                held=result,
                reduced_violations=result["violations"]
                - report["baseline"]["violations"],
                saved_loss_kw=result["loss_kw"] - report["baseline"]["loss_kw"],
            )
        method = {
            "sensitivity": gradients,
            "outage": outage,
            "risk": risk,
            "opf": optimize,
        }.get(kind)
        if method is None:
            raise ValueError("未知研究方法")
        return dict(report, **method(box, frozen, **args))


def hold(point, key=None):
    decision = point.decision or {}
    previous = decision.get("previous", {})
    previous_acted = decision.get("previous_acted")
    acted = point.acted.copy()
    if key is not None and key not in previous:
        raise ValueError("当前决策没有该设备")
    values = point.values.copy()
    for name in values:
        if key is None or key == name:
            # 撤回当前动作的闭锁时间，不影响未消融设备及历史动作。
            if name in previous and previous_acted is not None:
                if name in previous_acted:
                    acted[name] = previous_acted[name]
                else:
                    acted.pop(name, None)
            values[name] = (
                0 if name.startswith("Storage.") else previous.get(name, values[name])
            )
    return replace(point, mode="manual", values=values, acted=acted, decision=None)
