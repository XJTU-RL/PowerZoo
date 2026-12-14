"""独立沙盘。保留两套馈线手动工况的可重建输入。"""

from dataclasses import asdict, dataclass, replace, field
import math
import json

from powerzoo.core.device_data import WINDINGS, balance, discharge_limit
from powerzoo.core.assessment import annotate, owned
from .dispatch_control import decide
from .coupling import couple, capacitor_steps
from powerzoo.core.physics import LIMITS, settings, evolve
from powerzoo.core.operations import (
    active_events,
    effective_values,
    inputs,
    record,
    schedule,
)
from .equipment import storage_metrics
from .mapping import capture, catalog, native_properties
from .matrices import MATRICES
from .modeling import DEVICE_FIELDS, FIELDS, TEMPLATES, read_fields
from powerzoo.core.scenarios import BOUNDS, OPTIONAL, Weather, WeatherSeries, generate
from powerzoo.core.weather_csv import parse_weather_csv
from .weather import PV, WIND, apply_generation, factors, load_profile

ALL = "Load.*"


def without_station(config):
    return {k: v for k, v in config.items() if k != "humidity_series"}


def control(low, high, step, value, label):
    return dict(min=low, max=high, step=step, initial=value, label=label)


def _svg_step(low_abs, high):
    for step in (1, 0.1, 0.01, 0.001):
        if all(
            math.isclose(v / step, round(v / step), rel_tol=0, abs_tol=1e-7)
            for v in (low_abs, high)
        ):
            return step
    return 0.001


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
        if states:
            devices["Capacitor." + name]["steps"] = len(states)
            result["Capacitor." + name] = control(
                0,
                len(states),
                1,
                int(sum(states)),
                "切除 0 / 投入 1" if len(states) == 1 else "电容投入组数",
            )
    for name, battery in session.batteries.items():
        key = "Storage." + name
        devices[key].update(
            max_kw=battery.max_kw, max_kwh=battery.max_kwh, reserve=battery.reserve
        )
        step = battery.max_kw / math.ceil(battery.max_kw)
        result[key] = control(
            -battery.max_kw, battery.max_kw, step, 0, "充 − / 放 + · kW"
        )
    for name, svg in session.svgs.items():
        key = "Generator." + name
        step = _svg_step(svg.kvar_max_abs, svg.kvar_max)
        result[key] = control(
            -svg.kvar_max_abs,
            svg.kvar_max,
            step,
            0,
            "吸收 − / 发出 + · kvar",
        )
    if WIND in devices and "wind" not in session.svgs:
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
    weather: Weather | WeatherSeries | None
    mode: str = "manual"
    decision: dict | None = None
    events: tuple = ()
    acted: dict = field(default_factory=dict)
    violation_s: float = 0
    physics: dict = field(default_factory=dict)
    memory: dict = field(default_factory=dict)


def change(point, specs, key, value, group=None):
    if not isinstance(key, str) or key not in specs:
        raise ValueError("设备只读或不存在")
    if key in owned(point.mode, specs) or key == point.physics.get("ev"):
        raise ValueError("设备由当前控制器管理，请先切换手动接管")
    if key.startswith("Load.") and (
        key in active_events(point) or ALL in active_events(point)
    ):
        raise ValueError("区间事件生效中，请先移除负荷事件")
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
    if kind == "Generator" and name in session.svgs:
        return dict(kvar=value)
    raise ValueError("设备不支持独立调节")


def limit_discharge(batteries, step_seconds, devices, requests):
    limited = {}
    for name, battery in batteries.items():
        key = "Storage." + name
        curve = devices[key].get("inverter_curve")
        if not curve or requests[key]["kw"] <= 0:
            continue
        available = (
            (battery.soc - battery.reserve) * battery.max_kwh * battery.eta_discharge
        )
        upper = discharge_limit(
            available * 3600 / step_seconds, devices[key]["kva"], curve
        )
        if requests[key]["kw"] > upper:
            limited[key] = requests[key]
            requests[key] = dict(kw=upper)
    return limited


def settle_energy(s, devices, soc, interval):
    """先取区间损耗，再由原生引擎结算一次并审计能量。"""
    losses = {}
    for name in s.batteries:
        key = "Storage." + name
        s.require_element(key)
        losses[key] = storage_metrics(s.native.ActiveCktElement)["loss_kw"]
    s.finish_interval()
    for name, battery in s.batteries.items():
        key = "Storage." + name
        entry = interval[key]
        energy = balance(
            soc[name] * battery.max_kwh,
            battery.soc * battery.max_kwh,
            entry["measured"]["kw"],
            losses[key],
            s.step_seconds / 3600,
        )
        entry["energy"] = energy
        if devices[key].get("inverter_curve") and (
            energy["residual_kwh"] is None
            or abs(energy["residual_kwh"]) > max(1e-5, 1e-7 * battery.max_kwh)
        ):
            raise ValueError(f"{key} 区间能量不平衡，请检查曲线、端电压或降低功率")


def dispatch(session, point, devices):
    values, weather = inputs(point)
    multipliers = factors(weather)
    requests = {}
    for key, value in values.items():
        kind, name = key.split(".", 1)
        if kind == "Load":
            load = session.loads[name]
            scale = value * multipliers.get(devices[key]["profile"], 1)
            requests[key] = dict(kw=scale * load.kw, kvar=scale * load.kvar)
        elif kind in {"RegControl", "Capacitor", "Storage"} or (
            kind == "Generator" and name in session.svgs
        ):
            requests[key] = device_request(session, key, value)
    for key, dev in devices.items():
        if dev.get("device_type") == "variable_load" and dev.get("enabled"):
            name = key.split(".", 1)[1]
            load = session.loads[name]
            hour = int(point.seconds // 3600) % 24
            mult = dev["load_curve"][hour]
            requests[key] = dict(kw=mult * load.kw, kvar=mult * load.kvar)
    field, source = couple(session, point, devices, requests, weather)
    bank = capacitor_steps(session, requests)
    limited = limit_discharge(
        session.batteries, session.step_seconds, devices, requests
    )
    trace = session.apply(requests)
    trace.update(bank)
    for key, requested in limited.items():
        trace[key].update(requested=requested, limit_reason="逆变器效率与可用放电能量")
    has_pv = PV in devices and devices[PV].get("enabled", True)
    has_wind = (
        WIND in devices
        and "wind" not in session.svgs
        and devices[WIND].get("enabled", True)
    )
    if weather:
        kw = apply_generation(
            session,
            source,
            devices[WIND]["kva"] if has_wind else None,
            has_pv=has_pv,
            has_wind=has_wind,
        )
        if kw is not None:
            weather["wind_kw"] = kw
            session.command(f"Edit Generator.wind kW={kw:.12g} kvar=0")
            trace[WIND] = dict(requested=dict(kw=kw), applied=dict(kw=kw))
    elif WIND in values and has_wind:
        # 仅此处允许向独立 overlay 的普通 Generator 写入经过白名单验证的数值。
        kw = values[WIND]
        session.command(f"Edit Generator.wind kW={kw:.12g} kvar=0")
        trace[WIND] = dict(requested=dict(kw=kw), applied=dict(kw=kw))
    return trace, weather, multipliers, field


LIMIT_REASONS = {"phase_current": "SVG 额定相电流限幅"}


def measured(trace, readings):
    for key, entry in trace.items():
        data = readings[key]
        if "powers" in data and (
            "kw" in entry["requested"] or "kvar" in entry["requested"]
        ):
            sign = 1 if key.startswith("Load.") else -1
            p, q = data["powers"][0]
            entry["measured"] = dict(kw=sign * p, kvar=sign * q)
        else:
            entry["measured"] = {k: data[k] for k in entry["requested"]}
        if entry.get("limit_reason") in LIMIT_REASONS:
            entry["limit_reason"] = LIMIT_REASONS[entry["limit_reason"]]
        elif entry["requested"] != entry["applied"]:
            if key.startswith("Storage."):
                entry.setdefault("limit_reason", "储能 SOC 与区间能量限制")
            elif key.startswith("Generator.") and "kvar" in entry["requested"]:
                entry.setdefault("limit_reason", "SVG 无功容量限幅")


def describe(session, devices, limits, network, specs):
    has_wind = WIND in devices and "wind" not in session.svgs
    has_pv = PV in devices
    preset = "hybrid" if (has_pv and has_wind) else "wind" if has_wind else "base"
    return dict(
        devices=devices,
        controls=specs,
        limits=limits,
        step=session.step_seconds,
        sha=session.model_sha256,
        master=session.master,
        wind=has_wind,
        pv=has_pv,
        preset=preset,
        network=network,
        weather_bounds=BOUNDS,
        overlays=session.overlays,
    )


class Sandbox:
    def __init__(
        self,
        session,
        limits,
        network="13Bus",
        *,
        edition="research",
        mode="manual",
        policies=None,
        climate=None,
        environment=None,
        initial_version=0,
        plan=None,
    ):
        self.edition = edition
        self.policies = {
            (k[1] if isinstance(k, tuple) else k): v
            for k, v in (policies or {}).items()
            if v.network_sha == session.model_sha256
            and network == getattr(v, "network", "13Bus")
            and session.step_seconds == 3600
            and edition == "research"
            and not session.overlays
        }
        self.modes = ["manual", "native", "rule", *self.policies]
        self.provenance = []
        if mode not in self.modes:
            raise ValueError("此模型未绑定该控制器")
        self.network = network
        self.session = session
        self.limits = limits
        self.devices = catalog(session)
        self.specs = controls(session, self.devices)
        self.parameters = read_fields(session, self.devices)
        for key, params in self.parameters.items():
            if (
                key.startswith("Line.")
                and not self.devices[key].get("switch")
                and MATRICES.keys() <= params.keys()
                and params["units"]
                in ("none", "mi", "kft", "km", "m", "ft", "in", "cm", "mm")
            ):
                self.devices[key]["thermal_input"] = {
                    k: params[k] for k in (*MATRICES, "units")
                }
            if params.get("inverter_curve"):
                self.devices[key].update(
                    inverter_curve=params["inverter_curve"], kva=params["kVA"]
                )
            if params.get("load_curve"):
                self.devices[key].update(
                    device_type="variable_load",
                    load_curve=params["load_curve"],
                    load_curve_meta=dict(
                        rule="multiplier",
                        interval_s=3600,
                        points=24,
                        q_mode="fixed_pf",
                        base_kw=self.devices[key]["kw"],
                        base_kvar=self.devices[key]["kvar"],
                    ),
                )
                self.specs.pop(key, None)
        self.plan = plan or dict(schema=1, base=session.model_sha256, changes=[])
        if climate is not None:
            climate = (
                WeatherSeries(climate, 3600)
                if "schema" in climate
                else Weather(**climate)
            )
        self.initial = Point(
            {k: v["initial"] for k, v in self.specs.items() if k != ALL},
            0,
            {k: d.initial_soc for k, d in session.batteries.items()},
            climate or (Weather() if PV in self.devices else None),
            mode,
            physics=settings(environment, self.devices) if environment else {},
        )
        self.history = []
        self.timeline = []
        self.version = initial_version
        self.valid = False
        self.run("reset")

    def close(self):
        self.session.close()

    def description(self):
        return dict(
            describe(self.session, self.devices, self.limits, self.network, self.specs),
            solver=dict(name="OpenDSS", version=self.session.dss.Version),
            plan=self.plan,
            edition=self.edition,
            modes=self.modes,
            provenance=self.provenance,
            physics_limits=LIMITS,
            capabilities=["fork", "study", "events", "physics", "step_s"],
            parameters=self.parameters,
            fields=FIELDS,
            device_fields=DEVICE_FIELDS,
            matrices=MATRICES,
            winding_fields=WINDINGS,
            templates=TEMPLATES,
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
        if point.physics and point.mode in self.policies:
            raise ValueError("策略模型不适用耦合工况")
        if not point.weather and any(
            not e["key"].startswith("Load.") for e in point.events
        ):
            raise ValueError("请先清除天气事件")
        self.valid = False
        s = self.session
        self.restore(point)
        interval = None
        settled = None
        if advance:
            if isinstance(point.weather, WeatherSeries):
                if (
                    point.seconds + s.step_seconds
                    > (len(point.weather.data["samples"]) - 1) * 3600
                ):
                    raise ValueError("已到天气序列终点，请撤销、复位或更换序列")
            s.begin_interval(point.seconds)
            interval, _, _, _ = dispatch(s, point, self.devices)
            s.solve()
            if WIND in interval:
                interval[WIND]["measured"] = dict(zip(("kw", "kvar"), -s.powers(WIND)))
            settle_energy(s, self.devices, point.soc, interval)
            for entry in interval.values():
                if entry.get("limit_reason") in LIMIT_REASONS:
                    entry["limit_reason"] = LIMIT_REASONS[entry["limit_reason"]]
            soc = {k: d.soc for k, d in s.batteries.items()}
            last = self.frame
            violated = last["indicators"]["violations"] > 0
            # 原生 dblHour 已在 finish_interval 验证。用整秒时标避免边界浮差吞掉事件。
            boundary = point.seconds + int(s.step_seconds)
            settled = dict(
                start=point.seconds,
                end=boundary,
                mode=point.mode,
                violations=last["indicators"]["violations"],
                case_hash=last["case_hash"],
                devices={
                    k: v for k, v in interval.items() if not k.startswith("Load.")
                },
            )
            if point.mode in self.policies:
                settled["reward"] = self.policies[point.mode].score(
                    point.decision["prior_status"], last, settled_soc=soc
                )
            point = replace(
                point,
                seconds=boundary,
                soc=soc,
                decision=None,
                memory=evolve(point, last, self.devices, s.step_seconds),
                violation_s=point.violation_s + (s.step_seconds if violated else 0),
            )
            self.restore(point)
        frame = self.sample(point, interval)
        if point.mode != "manual" and point.decision is None:
            before = frame
            point = decide(self, point, before)
            self.restore(point)
            frame = self.sample(point, interval)
            if point.mode in self.policies:
                point.decision["score"] = self.policies[point.mode].score(before, frame)
        frame.update(
            settled=settled,
            events=point.events,
            violation_s=point.violation_s,
            physics=point.physics,
        )
        annotate(
            self.devices,
            s.model_sha256,
            self.edition,
            s.step_seconds,
            self.limits,
            point,
            frame,
            plan=self.plan,
        )
        active = active_events(point)
        frame["active_events"] = active
        frame["locked"].extend(
            k
            for k in self.specs
            if k.startswith("Load.") and (k in active or ALL in active)
        )
        if point.physics.get("ev") and point.physics["ev"] not in frame["locked"]:
            frame["locked"].append(point.physics["ev"])
        json.dumps(frame, allow_nan=False)
        self.valid = True
        return point, frame

    def sample(self, point, interval=None, intervention=None):
        """读取已恢复的工作点。可选单变量试验仅由隔离副本调用。"""
        s = self.session
        trace, weather, multipliers, field = dispatch(s, point, self.devices)
        if intervention:
            intervention(s, trace)
        s.solve()
        data = capture(s, self.devices, self.limits)
        if not math.isclose(data["seconds"], point.seconds, rel_tol=0, abs_tol=1e-6):
            raise ValueError("原生时间与当前工作点不符")
        data["seconds"] = point.seconds
        measured(trace, data["readings"])
        for key, dev in self.devices.items():
            if dev.get("device_type") == "variable_load" and dev.get("enabled"):
                hour = int(point.seconds // 3600) % 24
                mult = dev["load_curve"][hour]
                load = s.loads[key.split(".", 1)[1]]
                data["readings"][key]["variable_load"] = dict(
                    hour=hour,
                    seconds=point.seconds,
                    multiplier=mult,
                    scheduled_kw=mult * load.kw,
                    scheduled_kvar=mult * load.kvar,
                )
        frame = dict(
            data,
            values=effective_values(point, active_events(point)),
            trace=trace,
            interval=interval,
            weather=weather,
            multipliers=multipliers,
            field=field,
        )
        if point.physics:
            frame["physical"] = evolve(point, frame, self.devices, 0)
        # 不可序列化（包括 NaN/Inf）的解也不能提交版本，否则浏览器无法再撤销。
        json.dumps(frame, allow_nan=False)
        return frame

    def environment_input(self):
        # 空间站点和天气可跨网，设备选择与热记忆只属于原馈线。
        return {
            k: v
            for k, v in self.history[-1].physics.items()
            if k not in ("ev", "cable")
        }

    def climate_input(self):
        source = self.history[-1].weather
        if isinstance(source, WeatherSeries):
            return source.data
        return asdict(source) if source is not None else None

    def export_weather(self):
        source = self.history[-1].weather
        if not source:
            raise ValueError("请先启用风光天气")
        return source.data if isinstance(source, WeatherSeries) else generate(source)

    def run(self, op, **args):
        history = self.history.copy()
        report = None
        if op == "station" and args.keys() == {"settings", "series"}:
            point = history[-1]
            if point.mode in self.policies or point.seconds:
                raise ValueError("请在非策略零时刻导入站点")
            climate = WeatherSeries(args["series"], 3600)
            config = settings(args["settings"], self.devices)
            if len(config.get("humidity_series", [])) != len(climate.data["samples"]):
                raise ValueError("站点湿度时间轴不一致")
            history.append(replace(point, physics=config, weather=climate, memory={}))
        elif op == "physics" and args.keys() == {"settings"}:
            config = args["settings"]
            point = history[-1]
            if config is not None:
                if point.mode in self.policies:
                    raise ValueError("策略模型不适用耦合工况")
                config = settings(config, self.devices)
            history.append(
                replace(
                    point,
                    physics=config or {},
                    weather=point.weather or (Weather() if config else None),
                    memory=point.memory if config else {},
                )
            )
        elif op == "events" and args.keys() == {"events"}:
            events = schedule(
                args["events"], self.specs, self.session.step_seconds, BOUNDS
            )
            if history[-1].weather is None and any(
                not e["key"].startswith("Load.") for e in events
            ):
                raise ValueError("请先启用天气")
            history.append(replace(history[-1], events=events))
        elif op == "preview" and args.keys() == {"key", "value"}:
            history.append(change(history[-1], self.specs, **args))
        elif op == "weather" and args.keys() - {
            "cycle",
            "start_hour",
        } - OPTIONAL.keys() == ((BOUNDS.keys() - OPTIONAL.keys()) | {"schedule"}):
            history.append(
                replace(
                    history[-1],
                    weather=Weather(**args),
                    physics=without_station(history[-1].physics),
                )
            )
        elif op == "weather_off" and not args:
            history.append(replace(history[-1], weather=None, physics={}, memory={}))
        elif op == "scenario" and args.keys() == {"series"}:
            source = WeatherSeries(args["series"], 3600)
            history.append(
                replace(
                    history[-1],
                    weather=source,
                    physics=without_station(history[-1].physics),
                )
            )
        elif op == "scenario_csv" and {
            "csv_text",
            "site",
            "source",
            "kind",
        } <= args.keys() <= {
            "csv_text",
            "site",
            "source",
            "kind",
            "tz_offset",
            "missing",
            "settings",
        }:
            series, report = parse_weather_csv(**args)
            source = WeatherSeries(series, 3600)
            history.append(
                replace(
                    history[-1],
                    weather=source,
                    physics=without_station(history[-1].physics),
                )
            )
        elif op == "group" and args.keys() == {"profile", "value"}:
            group = {
                k
                for k, d in self.devices.items()
                if d["kind"] == "Load" and d["profile"] == args["profile"]
            }
            if not group:
                raise ValueError("未知负荷类别")
            history.append(change(history[-1], self.specs, ALL, args["value"], group))
        elif (
            op == "controller"
            and args.keys() == {"mode"}
            and args["mode"] in self.modes
        ):
            if history[-1].physics and args["mode"] in self.policies:
                raise ValueError("请先关闭物理耦合")
            values = history[-1].values.copy()
            if args["mode"] in ("native", "rule"):
                for key in values:
                    if key.startswith("Storage."):
                        values[key] = 0
            history.append(replace(history[-1], mode=args["mode"], values=values))
        elif op == "reset" and not args:
            history = [
                (
                    replace(self.initial, mode=history[-1].mode)
                    if history
                    else self.initial
                )
            ]
        elif op == "undo" and len(history) > 1 and not args:
            history.pop()
        elif op == "step" and not args:
            history.append(history[-1])
        else:
            raise ValueError("操作不可用或参数不匹配")
        if op not in ("undo", "step"):
            history[-1] = replace(history[-1], decision=None)
        history[-1], frame = self._solve(history[-1], op == "step")
        timeline = self.timeline.copy()
        if op == "reset":
            timeline = []
        elif op == "undo":
            timeline = timeline[:-2]
        if op == "undo":
            timeline.append(self.timeline[-2])
            frame["settled"] = timeline[-1]["settled"]
        else:
            timeline.append(record(frame, history[-1], op, frame["settled"]))
        self.timeline = timeline[-2048:]
        self.history = history[-2048:]
        frame["timeline"] = [
            {k: v for k, v in row.items() if k not in ("lines", "actions", "settled")}
            for row in self.timeline
        ]
        self.version += 1
        self.frame = dict(frame, version=self.version, undo=len(self.history) > 1)
        if report is not None:
            return dict(self.frame, import_report=report)
        return self.frame

    def fork(self, factory, index):
        if type(index) is not int or not 0 <= index < len(self.history):
            raise ValueError("历史索引无效")
        spec = self.description()
        child = factory(
            network=self.network,
            weather=spec["preset"] == "hybrid",
            wind=spec["preset"] == "wind",
            plan=self.plan,
            edition=self.edition,
            step_s=int(spec["step"]),
        )
        try:
            if child.session.model_sha256 != spec["sha"] or child.modes != self.modes:
                raise ValueError("分支模型不一致")
            child.initial = self.initial
            child.history = [self.history[index]]
            child.timeline = [self.timeline[index]]
            _, frame = child._solve(child.history[0], False)
            if frame["case_hash"] != child.timeline[0]["case_hash"]:
                raise ValueError("历史输入无法复现")
            child.frame = dict(
                frame,
                timeline=[self.frame["timeline"][index]],
                version=1,
                undo=False,
                settled=child.timeline[0]["settled"],
            )
            return child
        except Exception:
            child.close()
            raise

    def study(self, factory, kind, **args):
        from .studies import analyze

        return analyze(factory, self, kind, **args)
