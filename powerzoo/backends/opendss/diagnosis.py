"""OpenDSS 隔离试验工厂。网页只指定目标、相别和试验组。"""

from contextlib import closing
from dataclasses import replace
from functools import partial
from math import isclose

from powerzoo.core.diagnosis import Trial, scan
from .simulation import change
from .weather import PV, WIND


def controls(box):
    for key, spec in box.specs.items():
        kind = key.split(".")[0]
        svg = box.devices.get(key, {}).get("device_type") == "svg"
        if not svg and kind not in ("RegControl", "Capacitor", "Storage"):
            continue
        before = box.frame["values"][key]
        if kind == "Capacitor":
            for after in (before - 1, before + 1):
                if 0 <= after <= spec["max"]:
                    yield Trial(key, "state", before, after, "投切")
            continue
        field, unit = (
            ("kvar", "kvar")
            if svg
            else ("kw", "kW") if kind == "Storage" else ("tap", "档")
        )
        step = spec["step"]
        delta = (
            step * max(1, round(spec["max"] * 0.25 / step)) if field != "tap" else step
        )
        for direction in (1, -1):
            after = max(spec["min"], min(spec["max"], before + direction * delta))
            if field == "kw":
                after = round(after / step) * step
            if not isclose(before, after, abs_tol=1e-10):
                yield Trial(
                    key,
                    field,
                    before,
                    after,
                    unit,
                )
    if box.devices.get(PV, {}).get("enabled") and "pmpp" in box.devices[PV]:
        pmpp = box.devices[PV]["pmpp"]
        yield Trial(PV, "Pmpp", pmpp, pmpp * 0.8, "kW")
    if WIND in box.frame["trace"] and "kw" in box.frame["trace"][WIND]["applied"]:
        kw = box.frame["trace"][WIND]["applied"]["kw"]
        if kw > 0:
            yield Trial(WIND, "wind", kw, kw * 0.8, "kW")


def loads(box):
    for key, row in box.frame["readings"].items():
        before = row.get("variable_load", {}).get("multiplier")
        if before and before > 0:
            yield Trial(key, "curve", before, before * 0.9, "×")
    for key, before in box.frame["values"].items():
        if key.startswith("Load.") and before > 0:
            yield Trial(
                key, "scale", before, min(before - 0.01, round(before * 0.9, 2)), "×"
            )


def branches(box):
    for key, params in box.parameters.items():
        d = box.devices[key]
        if not box.frame["readings"][key].get("closed"):
            continue
        if d["kind"] == "Line" and not d["switch"]:
            length = params["Length"]
            yield Trial(key, "Length", length, length * 0.9, params["units"])
        elif d["kind"] == "Transformer" and not d.get("link"):
            x = params["XHL"]
            yield Trial(key, "XHL", x, x * 0.9, "%")


GROUPS = {"controls": controls, "loads": loads, "branches": branches}


def override(trial, session, trace):
    # 字段、设备 ID 和数值全部来自服务端的已编译清单和试验模板。
    key = trial.device
    if trial.field == "curve":
        load = session.loads[key.split(".", 1)[1]]
        trace.update(
            session.apply(
                {key: dict(kw=load.kw * trial.after, kvar=load.kvar * trial.after)}
            )
        )
        return
    field = {"wind": "kW", "Pmpp": "Pmpp", "XHL": "XHL", "Length": "Length"}[
        trial.field
    ]
    session.command(f"Edit {key} {field}={trial.after:.15g}")
    actual = float(session.read_property(key, field))
    if not isclose(actual, trial.after, rel_tol=1e-7, abs_tol=1e-10):
        raise ValueError(f"{key} {field} 未按请求应用")
    if trial.field == "wind":
        trace[key] = dict(requested={"kw": trial.after}, applied={"kw": actual})


def freeze_loads(origin):
    from powerzoo.core.operations import active_events, effective_values

    return replace(
        origin,
        values=effective_values(origin, active_events(origin)),
        events=tuple(e for e in origin.events if not e["key"].startswith("Load.")),
    )


def simulate(copy, origin, trial):
    # 副本冻结在线控制器，只改变本次试验的设备。
    point = replace(freeze_loads(origin), mode="manual", decision=None)
    edit = None
    if trial:
        if trial.field in {"scale", "kw", "kvar", "tap", "state"}:
            point = change(point, copy.specs, trial.device, trial.after)
        else:
            edit = partial(override, trial)
    copy.restore(point)
    return copy.sample(point, intervention=edit)


def diagnose(factory, box, *, bus, phase, group):
    if not isinstance(group, str) or group not in GROUPS:
        raise ValueError("未知诊断组")
    model = box.description()
    preset = model["preset"]
    with closing(
        factory(
            network=model["network"],
            weather=preset == "hybrid",
            wind=preset == "wind",
            plan=box.plan,
            **({"step_s": int(model["step"])} if model["step"] != 3600 else {}),
            **(
                {"edition": model["edition"]}
                if model.get("edition") == "reference"
                else {}
            ),
        )
    ) as copy:
        if (
            copy.session.model_sha256 != model["sha"]
            or copy.session.step_seconds != model["step"]
            or copy.limits != box.limits
        ):
            raise ValueError("隔离副本与当前模型不一致")
        result = scan(
            model,
            box.frame,
            bus,
            phase,
            GROUPS[group](box),
            partial(simulate, copy, box.history[-1]),
        )
        return dict(
            result,
            group=group,
            solver=model["solver"],
            network=model["network"],
            preset=preset,
            plan=box.plan,
            **({"step_s": int(model["step"])} if model["step"] != 3600 else {}),
            step_seconds=model["step"],
        )
