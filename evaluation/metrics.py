"""逐步消费已经求解的状态。无引擎访问，无策略或训练器依赖。"""

from math import fsum, isfinite


# 只累加实际发布的逐区间量，缺一个区间就不宣称是完整回合总量。
INTERVAL_TOTALS = (
    "unserved_kwh",
    "weighted_service_unserved_kwh",
    "operations",
    "invalid_actions",
    "total_cost_yuan",
    "retail_revenue_yuan",
    "wholesale_cost_yuan",
    "network_cost_yuan",
)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _finite(value):
    if value is None:
        return None
    if not isfinite(value):
        raise ValueError("评估收到非有限量测")
    return float(value)


def _extreme(fn, values):
    return fn((v for v in values if v is not None), default=None)


class EpisodeMetrics:
    """在同步、集中、顺序策略之间共用一套统计口径，内存与回合长度无关。"""

    def __init__(self, core, index, seed):
        entry = core.entry
        origin = getattr(core.dataset, "manifest", {}).get("origin")
        self.identity = {
            "episode": index,
            "seed": seed,
            "scenario_id": entry["id"],
            "scenario": entry.get("scenario"),
            "split": entry.get("split", getattr(core.dataset, "split", None)),
            "scenario_sha256": entry.get("sha256"),
            "dataset_sha256": core.dataset.sha256,
            "data_origin": getattr(core.dataset, "origin", origin),
            "horizon": core.horizon,
            "step_seconds": core.config.data.step_seconds,
            "voltage_basis": getattr(core, "voltage_basis", "phase_to_neutral"),
        }
        self.low = core.config.voltage_min
        self.high = core.config.voltage_max
        self.steps = self.known = self.converged = self.failures = 0
        self.voltage_steps = self.violation_steps = 0
        self.points = self.violations = self.loss_steps = self.balance_steps = 0
        self.sum_voltage = self.sum_loss = 0.0
        self.minimum = self.maximum = self.max_deviation = None
        self.worst_point = None
        self.soc_min = self.soc_max = self.final_soc = self.balance = None
        self.failure_reason = None
        self.totals = {}
        self.counts = {}

    def _add(self, name, value):
        if value is not None:
            self.totals[name] = self.totals.get(name, 0.0) + _finite(value)
            self.counts[name] = self.counts.get(name, 0) + 1

    def record(self, core, info, reward):
        self.steps += 1
        self._add("episode_reward", reward)
        ok = False if info.get("physical_failure") else info.get("dss_converged")
        self.known += int(ok is not None)
        self.final_soc = None
        if ok is None:
            return
        if not ok:
            # 发散路径的观测可能冻结在上一步，不能复用。
            self.failures += 1
            self.failure_reason = info.get("failure_reason") or "not_converged"
            return
        self.converged += 1
        # 顺序市场在 respond 返回前已经准备下一时刻，state 才是刚结算的帧。
        state = getattr(core, "physical_state", None)
        if state is None:
            state = getattr(core, "state", None)
        if state is None:
            return
        if (
            info.get("voltage_basis", self.identity["voltage_basis"])
            != self.identity["voltage_basis"]
        ):
            raise ValueError("物理状态与回放电压口径不一致")

        self._record_voltages(state.voltages_pu, getattr(core, "energized", None))
        self._record_power(state)
        self._record_task(core, info, bool(state.storage_soc))

    def _record_voltages(self, voltages, live):
        values = [
            float(v)
            for bus, phases in voltages.items()
            for phase, v in phases.items()
            if v is not None and (live is None or (bus, phase) in live)
        ]
        if values:
            if not all(map(isfinite, values)):
                raise ValueError("电压含非有限量测")
            low, high = min(values), max(values)
            count = sum(v < self.low or v > self.high for v in values)
            self.minimum = _extreme(min, (self.minimum, low))
            self.maximum = _extreme(max, (self.maximum, high))
            self._track_worst(voltages, live, low, high)
            self.voltage_steps += 1
            self.violation_steps += int(count > 0)
            self.points += len(values)
            self.violations += count
            self.sum_voltage += fsum(values)

    def _record_power(self, state):
        loss = _finite(state.losses[0])
        if loss is not None:
            self.sum_loss += loss
            self.loss_steps += 1
        error = _finite(state.active_balance_error_kw)
        if error is not None:
            self.balance_steps += 1
            self.balance = _extreme(max, (self.balance, abs(error)))
        if state.storage_soc:
            soc = [_finite(v) for v in state.storage_soc.values()]
            if None not in soc:
                self.soc_min = _extreme(min, (self.soc_min, min(soc)))
                self.soc_max = _extreme(max, (self.soc_max, max(soc)))
                self.final_soc = fsum(soc) / len(soc)

    def _record_task(self, core, info, has_storage):
        for key in INTERVAL_TOTALS:
            self._add(key, info.get(key))
        hours = self.identity["step_seconds"] / 3600
        if "restored_ratio" in info:
            self._add("delivered_kwh", info["delivered_kw"] * hours)
            self._add("qualified_served_kwh", info["qualified_served_kw"] * hours)
            self._add("requested_kwh", info["requested_kw"] * hours)
        if getattr(core, "controlled_caps", None):
            self._add("capacitor_switches", info.get("capacitor_ctrl"))
        if getattr(core, "controlled_regs", None):
            self._add("tap_steps", info.get("regulator_ctrl"))
        if getattr(core, "pv_names", None) and info.get("pv_power_kw") is not None:
            self._add("pv_output_kwh", info["pv_power_kw"] * hours)
        if has_storage and info.get("battery_charge_kw") is not None:
            self._add(
                "storage_throughput_kwh",
                (info["battery_charge_kw"] + info["battery_discharge_kw"]) * hours,
            )

    def _track_worst(self, voltages, live, low, high):
        under, over = self.low - low, high - self.high
        deviation = max(0.0, under, over)
        if self.max_deviation is not None and deviation <= self.max_deviation:
            return
        self.max_deviation = deviation
        if deviation:
            target = low if under > over else high
            bus, phase = next(
                (b, p)
                for b, phases in voltages.items()
                for p, v in phases.items()
                if v == target and (live is None or (b, p) in live)
            )
            self.worst_point = f"{bus}.{phase}"

    def finish(self):
        n = self.steps
        complete = n == self.identity["horizon"] and self.converged == n
        row = {
            **self.identity,
            "steps": n,
            "complete": complete,
            "failure_reason": self.failure_reason,
            "failed_steps": self.failures if self.known else None,
            "convergence_known_steps": self.known,
            "converged_steps": self.converged if self.known else None,
            "balance_valid_steps": self.balance_steps,
            "max_abs_balance_error_kw": self.balance,
            "voltage_valid_steps": self.voltage_steps,
            "voltage_violation_steps": self.violation_steps if self.voltage_steps else None,
            "voltage_violation_seconds": (
                self.violation_steps * self.identity["step_seconds"]
                if complete and self.voltage_steps == n
                else None
            ),
            "voltage_points": self.points,
            "violated_points": self.violations if self.points else None,
            "v_min_pu": self.minimum,
            "v_max_pu": self.maximum,
            "v_mean_pu": _ratio(self.sum_voltage, self.points),
            "max_voltage_violation_pu": self.max_deviation,
            "worst_voltage_point": self.worst_point,
            "loss_valid_steps": self.loss_steps,
            "mean_loss_kw": _ratio(self.sum_loss, self.loss_steps),
            "loss_kwh": (
                self.sum_loss * self.identity["step_seconds"] / 3600
                if complete and self.loss_steps == n
                else None
            ),
            "soc_min": self.soc_min,
            "soc_max": self.soc_max,
            "terminal_soc_mean": self.final_soc if complete else None,
            "episode_reward": (
                self.totals.get("episode_reward")
                if self.counts.get("episode_reward") == n
                else None
            ),
        }
        for key in TASK_TOTALS:
            row[key] = self.totals.get(key) if complete and self.counts.get(key) == n else None
        return row


TASK_TOTALS = INTERVAL_TOTALS + (
    "capacitor_switches",
    "tap_steps",
    "pv_output_kwh",
    "storage_throughput_kwh",
    "delivered_kwh",
    "qualified_served_kwh",
    "requested_kwh",
)


def summarize(rows):
    """按实际有效样本加权。全程总量要求每个回合均有完整计量。"""
    if not rows:
        raise ValueError("评估至少需要一个回合")

    def total(key):
        return sum(row[key] for row in rows if row[key] is not None)

    def complete_sum(key):
        return fsum(row[key] for row in rows) if all(row[key] is not None for row in rows) else None

    def weighted(key, count):
        return _ratio(fsum(row[key] * row[count] for row in rows if row[count]), total(count))

    def mean(key):
        value = complete_sum(key)
        return value / len(rows) if value is not None else None

    known = total("convergence_known_steps")
    summary = {
        "episodes": len(rows),
        "complete_episodes": total("complete"),
        "total_steps": total("steps"),
        "planned_steps": total("horizon"),
        "failed_steps": total("failed_steps") if known else None,
        "convergence_known_steps": known,
        "converged_steps": total("converged_steps") if known else None,
        "convergence_rate": _ratio(total("converged_steps"), known),
        "balance_valid_steps": total("balance_valid_steps"),
        "voltage_valid_steps": total("voltage_valid_steps"),
        "voltage_points": total("voltage_points"),
        "voltage_violation_step_rate": _ratio(
            total("voltage_violation_steps"), total("voltage_valid_steps")
        ),
        "voltage_violation_point_rate": _ratio(total("violated_points"), total("voltage_points")),
        "voltage_violation_seconds": (
            complete_sum("voltage_violation_seconds")
            if total("voltage_valid_steps") == total("horizon")
            else None
        ),
        "v_mean_pu": weighted("v_mean_pu", "voltage_points"),
        "loss_valid_steps": total("loss_valid_steps"),
        "mean_loss_kw": weighted("mean_loss_kw", "loss_valid_steps"),
        "loss_kwh": complete_sum("loss_kwh"),
        "terminal_soc_mean": mean("terminal_soc_mean"),
        "episode_reward_mean": mean("episode_reward"),
        **{key: complete_sum(key) for key in TASK_TOTALS},
    }
    for key in (
        "v_min_pu",
        "v_max_pu",
        "soc_min",
        "soc_max",
        "max_abs_balance_error_kw",
        "max_voltage_violation_pu",
    ):
        fn = min if key in ("v_min_pu", "soc_min") else max
        summary[key] = _extreme(fn, (row[key] for row in rows))
    return summary


def paired_comparison(rows, controls, name):
    """不对齐或缺帧时不能把汇总差值当作完整工况的收益。"""
    for left, right in zip(rows, controls, strict=True):
        for key in (
            "episode",
            "seed",
            "split",
            "scenario_id",
            "scenario_sha256",
            "dataset_sha256",
            "horizon",
            "step_seconds",
            "voltage_basis",
        ):
            if left[key] != right[key]:
                raise ValueError(f"配对场景的 {key} 不一致")
    a, b = summarize(rows), summarize(controls)
    delta, comparable = _difference(a, b)
    pairs = []
    for left, right in zip(rows, controls, strict=True):
        diff, valid = _difference(summarize([left]), summarize([right]))
        pairs.append({"scenario_id": left["scenario_id"], "comparable": valid, "delta": diff})
    return {
        "name": name,
        "summary": b,
        "episodes": controls,
        "comparable": comparable,
        "pairs": pairs,
    }, delta


def _difference(a, b):
    comparable = all(
        s["complete_episodes"] == s["episodes"]
        and s["voltage_valid_steps"] == s["loss_valid_steps"] == s["planned_steps"]
        for s in (a, b)
    )
    keys = (
        "v_min_pu",
        "v_max_pu",
        "v_mean_pu",
        "mean_loss_kw",
        "loss_kwh",
        "voltage_violation_step_rate",
        "voltage_violation_point_rate",
        "max_voltage_violation_pu",
        "episode_reward_mean",
        "terminal_soc_mean",
        *TASK_TOTALS,
    )
    delta = {
        key
        + "_diff": (
            a[key] - b[key] if comparable and a[key] is not None and b[key] is not None else None
        )
        for key in keys
    }
    return delta, comparable
