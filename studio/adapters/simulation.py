"""独立沙盘。保留两套馈线手动工况的可重建输入。"""

from dataclasses import dataclass, replace
import math
import json

from .mapping import capture, catalog, native_properties
from .matrices import MATRICES
from .modeling import FIELDS, TEMPLATES, read_fields
from .weather import BOUNDS, PV, WIND, Weather, apply_generation, factors, load_profile

ALL = "Load.*"


def control(low, high, step, value, label):
    return dict(min=low, max=high, step=step, initial=value, label=label)


def controls(session, devices):
    scale = control(0, 2, 0.01, 1, "负荷倍率 ×")
    result = {ALL: scale}
    peak_kw = max(load.kw for load in session.loads.values())
    for name, load in session.loads.items():
        key = "Load." + name
        devices[key].update(
            kw=load.kw,
            kvar=load.kvar,
            profile=load_profile(load.kw, peak_kw),
            load_model=session.read_property(key, "model"),
        )
        result[key] = scale
    for name, reg in session.regulators.items():
        index = round(
            (reg.initial - reg.mintap) / (reg.maxtap - reg.mintap) * reg.numtaps
        )
        result["RegControl." + name] = control(0, reg.numtaps, 1, index, "档位索引")
    for name, states in session.capacitors.items():
        if len(states) == 1:
            result["Capacitor." + name] = control(
                0, 1, 1, int(states[0]), "切除 0 / 投入 1"
            )
    for name, battery in session.batteries.items():
        key = "Storage." + name
        devices[key].update(
            max_kw=battery.max_kw, max_kwh=battery.max_kwh, reserve=battery.reserve
        )
        result[key] = control(-battery.max_kw, battery.max_kw, 1, 0, "充 − / 放 + · kW")
    if WIND in devices:
        kva = float(session.read_property(WIND, "kVA"))
        devices[WIND]["kva"] = kva
        if PV in devices:
            solar = session.pvs["solar"]
            devices[PV].update(kva=solar.kva, pmpp=solar.pmpp)
        else:
            result[WIND] = control(0, kva, 1, 0, "假设风电 · kW")
    return {
        key: spec
        for key, spec in result.items()
        if key == ALL or devices[key]["enabled"]
    }


@dataclass(frozen=True)
class Point:
    values: dict
    seconds: float
    soc: dict
    weather: Weather | None


def change(point, specs, key, value, group=None):
    if not isinstance(key, str) or key not in specs:
        raise ValueError("设备只读或不存在")
    spec = specs[key]
    if type(value) not in (float, int) or not spec["min"] <= value <= spec["max"]:
        raise ValueError(f'{key} 只接受 {spec["min"]} 至 {spec["max"]} 的数值')
    steps = (value - spec["min"]) / spec["step"]
    if not math.isclose(steps, round(steps), rel_tol=0, abs_tol=1e-8):
        raise ValueError(f'调整粒度为 {spec["step"]}')
    values = point.values.copy()
    if key == ALL:
        values.update(
            {
                k: value
                for k in values
                if k.startswith("Load.") and (group is None or k in group)
            }
        )
    else:
        values[key] = value
    return replace(point, values=values)


def device_request(session, key, value):
    kind, name = key.split(".", 1)
    if kind == "RegControl":
        reg = session.regulators[name]
        return dict(tap=reg.mintap + (reg.maxtap - reg.mintap) * value / reg.numtaps)
    if kind == "Capacitor":
        return dict(state=value)
    if kind == "Storage":
        return dict(kw=value)
    raise ValueError("设备不支持独立调节")


def dispatch(session, point, devices):
    values = point.values
    weather = (
        point.weather.sample(round(point.seconds / session.step_seconds))
        if point.weather
        else None
    )
    multipliers = factors(weather)
    requests = {}
    for key, value in values.items():
        kind, name = key.split(".", 1)
        if kind == "Load":
            load = session.loads[name]
            scale = value * multipliers.get(devices[key]["profile"], 1)
            requests[key] = dict(kw=scale * load.kw, kvar=scale * load.kvar)
        elif kind in {"RegControl", "Capacitor", "Storage"}:
            requests[key] = device_request(session, key, value)
    trace = session.apply(requests)
    if weather or WIND in values:
        # 仅此处允许向独立 overlay 的普通 Generator 写入经过白名单验证的数值。
        kw = (
            apply_generation(session, weather, devices[WIND]["kva"])
            if weather
            else values[WIND]
        )
        session.command(f"Edit Generator.wind kW={kw:.12g} kvar=0")
        trace[WIND] = dict(requested=dict(kw=kw), applied=dict(kw=kw))
    return trace, weather, multipliers


def measured(trace, readings):
    for key, entry in trace.items():
        data = readings[key]
        if "powers" in data and "kw" in entry["requested"]:
            sign = 1 if key.startswith("Load.") else -1
            p, q = data["powers"][0]
            entry["measured"] = dict(kw=sign * p, kvar=sign * q)
        else:
            entry["measured"] = {k: data[k] for k in entry["requested"]}
        if entry["requested"] != entry["applied"]:
            entry["limit_reason"] = "储能 SOC 与区间能量限制"


def describe(session, devices, limits, network, specs):
    return dict(
        devices=devices,
        controls=specs,
        limits=limits,
        step=session.step_seconds,
        sha=session.model_sha256,
        master=session.master,
        wind=WIND in devices,
        network=network,
        weather_bounds=BOUNDS if PV in devices else None,
        overlays=session.overlays,
    )


class Sandbox:
    def __init__(self, session, limits, network="13Bus"):
        self.network = network
        self.session = session
        self.limits = limits
        self.devices = catalog(session)
        self.specs = controls(session, self.devices)
        self.parameters = read_fields(session, self.devices)
        self.plan = dict(schema=1, base=session.model_sha256, changes=[])
        self.initial = Point(
            {k: v["initial"] for k, v in self.specs.items() if k != ALL},
            0,
            {k: d.initial_soc for k, d in session.batteries.items()},
            Weather() if PV in self.devices else None,
        )
        self.history = []
        self.version = 0
        self.valid = False
        self.run("reset")

    def close(self):
        self.session.close()

    def description(self):
        return dict(
            describe(self.session, self.devices, self.limits, self.network, self.specs),
            plan=self.plan,
            parameters=self.parameters,
            fields=FIELDS,
            matrices=MATRICES,
            templates=list(TEMPLATES),
        )

    def restore(self, point):
        s = self.session
        s.reset(point.seconds)
        for name, soc in point.soc.items():
            s.command(f"Edit Storage.{name} %stored={soc*100:.15g}")
            s.batteries[name].soc = soc

    def properties(self, key):
        if key not in self.devices or self.devices[key]["kind"] == "Bus":
            raise ValueError("未找到原生元件")
        if not self.valid:
            self._solve(self.history[-1], False)
        return native_properties(self.session, key)

    def _solve(self, point, advance):
        self.valid = False
        s = self.session
        self.restore(point)
        interval = None
        if advance:
            s.begin_interval(point.seconds)
            interval, _, _ = dispatch(s, point, self.devices)
            s.solve()
            if WIND in interval:
                interval[WIND]["measured"] = dict(zip(("kw", "kvar"), -s.powers(WIND)))
            s.finish_interval()
            point = replace(
                point, seconds=s.time_s, soc={k: d.soc for k, d in s.batteries.items()}
            )
            self.restore(point)
        trace, weather, multipliers = dispatch(s, point, self.devices)
        s.solve()
        data = capture(s, self.devices, self.limits)
        measured(trace, data["readings"])
        frame = dict(
            data,
            values=point.values,
            trace=trace,
            interval=interval,
            weather=weather,
            multipliers=multipliers,
        )
        # 不可序列化（包括 NaN/Inf）的解也不能提交版本，否则浏览器无法再撤销。
        json.dumps(frame, allow_nan=False)
        self.valid = True
        return point, frame

    def run(self, op, **args):
        history = self.history.copy()
        if op == "preview" and args.keys() == {"key", "value"}:
            history.append(change(history[-1], self.specs, **args))
        elif (
            op == "weather"
            and self.initial.weather
            and args.keys() - {"cycle", "start_hour"} == (BOUNDS.keys() | {"schedule"})
        ):
            history.append(replace(history[-1], weather=Weather(**args)))
        elif op == "group" and args.keys() == {"profile", "value"}:
            group = {
                k
                for k, d in self.devices.items()
                if d["kind"] == "Load" and d["profile"] == args["profile"]
            }
            if not group:
                raise ValueError("未知负荷类别")
            history.append(change(history[-1], self.specs, ALL, args["value"], group))
        elif op == "reset" and not args:
            history = [self.initial]
        elif op == "undo" and len(history) > 1 and not args:
            history.pop()
        elif op == "step" and not args:
            history.append(history[-1])
        else:
            raise ValueError("操作不可用或参数不匹配")
        history[-1], frame = self._solve(history[-1], op == "step")
        self.history = history[-101:]
        self.version += 1
        self.frame = dict(frame, version=self.version, undo=len(self.history) > 1)
        return self.frame
