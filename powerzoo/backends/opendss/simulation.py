"""独立沙盘。保留两套馈线手动工况的可重建输入。"""

from dataclasses import asdict, dataclass, replace
import math
import json

from powerzoo.core.device_data import WINDINGS, balance, discharge_limit
from powerzoo.core.assessment import annotate, owned
from .dispatch_control import decide
from .equipment import storage_metrics
from .mapping import capture, catalog, native_properties
from .matrices import MATRICES
from .modeling import DEVICE_FIELDS, FIELDS, TEMPLATES, read_fields
from powerzoo.core.scenarios import BOUNDS, OPTIONAL, Weather, WeatherSeries, generate
from powerzoo.core.weather_csv import parse_weather_csv
from .weather import PV, WIND, apply_generation, factors, load_profile

ALL = "Load.*"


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
        if len(states) == 1:
            result["Capacitor." + name] = control(
                0, 1, 1, int(states[0]), "切除 0 / 投入 1"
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


def change(point, specs, key, value, group=None):
    if not isinstance(key, str) or key not in specs:
        raise ValueError("设备只读或不存在")
    if key in owned(point.mode, specs):
        raise ValueError("设备由当前控制器管理，请先切换手动接管")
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
        elif kind in {"RegControl", "Capacitor", "Storage"} or (
            kind == "Generator" and name in session.svgs
        ):
            requests[key] = device_request(session, key, value)
    for key, dev in devices.items():
        if dev.get("device_type") == "variable_load" and dev.get("enabled"):
            name = key.split(".", 1)[1]
            load = session.loads[name]
            hour = round(point.seconds / session.step_seconds) % 24
            mult = dev["load_curve"][hour]
            requests[key] = dict(kw=mult * load.kw, kvar=mult * load.kvar)
    limited = limit_discharge(
        session.batteries, session.step_seconds, devices, requests
    )
    trace = session.apply(requests)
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
            weather,
            devices[WIND]["kva"] if has_wind else None,
            has_pv=has_pv,
            has_wind=has_wind,
        )
        if kw is not None:
            session.command(f"Edit Generator.wind kW={kw:.12g} kvar=0")
            trace[WIND] = dict(requested=dict(kw=kw), applied=dict(kw=kw))
    elif WIND in values and has_wind:
        # 仅此处允许向独立 overlay 的普通 Generator 写入经过白名单验证的数值。
        kw = values[WIND]
        session.command(f"Edit Generator.wind kW={kw:.12g} kvar=0")
        trace[WIND] = dict(requested=dict(kw=kw), applied=dict(kw=kw))
    return trace, weather, multipliers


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
        initial_version=0,
    ):
        self.edition = edition
        self.policies = {
            k: v
            for k, v in (policies or {}).items()
            if v.network_sha == session.model_sha256
            and network == "13Bus"
            and edition == "research"
            and not session.overlays
        }
        self.modes = ["manual", "native", *self.policies]
        if mode not in self.modes:
            raise ValueError("此模型未绑定该控制器")
        self.network = network
        self.session = session
        self.limits = limits
        self.devices = catalog(session)
        self.specs = controls(session, self.devices)
        self.parameters = read_fields(session, self.devices)
        for key, params in self.parameters.items():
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
        self.plan = dict(schema=1, base=session.model_sha256, changes=[])
        if climate is not None:
            climate = (
                WeatherSeries(climate, session.step_seconds)
                if "schema" in climate
                else Weather(**climate)
            )
        self.initial = Point(
            {k: v["initial"] for k, v in self.specs.items() if k != ALL},
            0,
            {k: d.initial_soc for k, d in session.batteries.items()},
            climate or (Weather() if PV in self.devices else None),
            mode,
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
        self.valid = False
        s = self.session
        self.restore(point)
        interval = None
        if advance:
            if isinstance(point.weather, WeatherSeries):
                point.weather.sample(round(point.seconds / s.step_seconds) + 1)
            s.begin_interval(point.seconds)
            interval, _, _ = dispatch(s, point, self.devices)
            s.solve()
            if WIND in interval:
                interval[WIND]["measured"] = dict(zip(("kw", "kvar"), -s.powers(WIND)))
            settle_energy(s, self.devices, point.soc, interval)
            for entry in interval.values():
                if entry.get("limit_reason") in LIMIT_REASONS:
                    entry["limit_reason"] = LIMIT_REASONS[entry["limit_reason"]]
            point = replace(
                point, seconds=s.time_s, soc={k: d.soc for k, d in s.batteries.items()}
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
        annotate(
            self.devices,
            s.model_sha256,
            self.edition,
            s.step_seconds,
            self.limits,
            point,
            frame,
        )
        json.dumps(frame, allow_nan=False)
        self.valid = True
        return point, frame

    def sample(self, point, interval=None, intervention=None):
        """读取已恢复的工作点。可选单变量试验仅由隔离副本调用。"""
        s = self.session
        trace, weather, multipliers = dispatch(s, point, self.devices)
        if intervention:
            intervention(s, trace)
        s.solve()
        data = capture(s, self.devices, self.limits)
        measured(trace, data["readings"])
        for key, dev in self.devices.items():
            if dev.get("device_type") == "variable_load" and dev.get("enabled"):
                hour = round(point.seconds / s.step_seconds) % 24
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
            values=point.values,
            trace=trace,
            interval=interval,
            weather=weather,
            multipliers=multipliers,
        )
        # 不可序列化（包括 NaN/Inf）的解也不能提交版本，否则浏览器无法再撤销。
        json.dumps(frame, allow_nan=False)
        return frame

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
        if op == "preview" and args.keys() == {"key", "value"}:
            history.append(change(history[-1], self.specs, **args))
        elif op == "weather" and args.keys() - {
            "cycle",
            "start_hour",
        } - OPTIONAL.keys() == ((BOUNDS.keys() - OPTIONAL.keys()) | {"schedule"}):
            history.append(replace(history[-1], weather=Weather(**args)))
        elif op == "weather_off" and not args:
            history.append(replace(history[-1], weather=None))
        elif op == "scenario" and args.keys() == {"series"}:
            source = WeatherSeries(args["series"], self.session.step_seconds)
            history.append(replace(history[-1], weather=source))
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
            source = WeatherSeries(series, self.session.step_seconds)
            history.append(replace(history[-1], weather=source))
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
            values = history[-1].values.copy()
            if args["mode"] == "native":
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
        if op != "undo":
            history[-1] = replace(history[-1], decision=None)
        history[-1], frame = self._solve(history[-1], op == "step")
        timeline = self.timeline.copy()
        if op == "reset":
            timeline = []
        elif op == "undo":
            timeline = timeline[:-2]
        timeline.append(
            dict(
                seconds=frame["seconds"],
                mode=frame["mode"],
                grid_kw=frame["grid"][0],
                **frame["indicators"],
                soc=history[-1].soc,
                operation=op,
            )
        )
        self.timeline = timeline[-101:]
        frame["timeline"] = self.timeline
        self.history = history[-101:]
        self.version += 1
        self.frame = dict(frame, version=self.version, undo=len(self.history) > 1)
        if report is not None:
            return dict(self.frame, import_report=report)
        return self.frame
