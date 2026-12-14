"""Causal one-second exchange for the IEEE34, IEEE13 and IEEE37 feeders."""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import mean

from envs.lfc.receiver_123 import read_causal
from scripts.check_lfc_123_coupling import _validate_pause
from scripts.lfc_bus8_receiver import _verify_prefixes

from .scenario import SITES, validate, verify_topology
from .transmission import open_grid


@dataclass(frozen=True)
class Decision:
    """Only already-arrived reports and a strictly prior frequency reach the slow layer."""

    slot: int
    now_s: float
    frequency_sample_s: float
    frequency_hz: float
    error_hz: float
    reports: dict | None
    report_slot: int | None
    slow_due: bool


def _local_report(actual, plant):
    storage = plant.storage
    soc = plant.soc()
    return dict(
        y=actual["delivered_kw"],
        energy=sum(max(0.0, v - storage["reserve"]) * storage["kwh"] for v in soc),
        ramp=plant.ramp if hasattr(plant, "ramp") else plant.cfg["ramp_up"][plant.site],
        soc=min(soc, default=None),
        min_v=min(actual["voltage"].values()),
        max_v=max(actual["voltage"].values()),
    )


def _ignore(_):
    pass


class MultiFeederEnv:
    """One episode per reset; share cfg with the coordinator for scheduled limits.

    reset() returns a Decision. step(request, actions) takes the effective kW
    request and fast action index for each site and returns (next_decision,
    settled_frame, done). The frame is an audit record, not a slow observation.
    run(coordinator, emit) uses the same exchange loop and closes on exit.
    """

    def __init__(self, cfg, event, reference, ieee37, *, plant_factory=None, grid_factory=None):
        validate(cfg, event)
        if plant_factory is None:
            from envs.lfc.feeders import open_plants

            plant_factory = open_plants
        self.cfg = cfg
        self.event = dict(event)
        self.reference = Path(reference)
        self.ieee37 = Path(ieee37)
        self._plant_factory = plant_factory
        self._grid_factory = grid_factory or open_grid
        self._stack = None
        self._result = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        stack, self._stack = self._stack, None
        if stack is not None:
            stack.close()

    def reset(self, *, coordinator=None, emit=_ignore) -> Decision:
        """Open fresh plants and a private transmission session; never reuse partial history."""
        self.close()
        self._result = None
        validate(self.cfg, self.event)
        self._clock = self.cfg["clock"].copy()
        self._ports = verify_topology()["ports"]
        self._coordinator = coordinator
        self._emit = emit
        self._frames = []
        self._prefixes = []
        self._reference_hz = None
        with ExitStack() as stack:
            self._plants = stack.enter_context(
                self._plant_factory(self.cfg, self.reference, self.ieee37)
            )
            if tuple(self._plants) != SITES:
                raise ValueError("absent or misordered feeder contexts")
            self._base = {site: p.base[:] for site, p in self._plants.items()}
            if coordinator is not None:
                coordinator.initialize(self._plants, emit)
            self._grid = stack.enter_context(self._grid_factory(self._ports, self._clock))
            first = self._clock["first_hold_s"]
            start = self._grid.start()
            eps = self._clock["timestamp_epsilon_s"]
            if not first - eps <= start <= first + self._clock["max_pause_lag_s"] + eps:
                raise ValueError("initial transmission pause outside clock bounds")
            self._decision = self._observe(first, start - 1, start)
            self._stack = stack.pop_all()
        return self._decision

    def _observe(self, slot, previous, now):
        raw = self._grid.frequency()
        self._prefixes.append(raw)
        obs = read_causal(lambda: raw, previous, now, self._clock)
        slots = self.cfg["window_slots"]
        if slot == slots[0]:
            self._reference_hz = mean(item.hz for item in raw if now - 2 < item.time_s < now)
        reference = obs.hz if self._reference_hz is None else self._reference_hz
        self._used = next((f for f in reversed(self._frames) if f["arrival_s"] < now), None)
        used_slot = self._used["slot"] if self._used else None
        if slot >= self._clock["first_hold_s"] + 2 and used_slot != slot - 2:
            raise RuntimeError("misaligned PCC report")
        reports = deepcopy(self._used["reports"]) if self._used else None
        return Decision(
            slot, now, obs.time_s, obs.hz, reference - obs.hz, reports, used_slot, slot in slots
        )

    def _targets(self, pulse):
        site_of_event = self.cfg["disturbance_site"]
        targets = {}
        for site, port in self._ports.items():
            targets[site] = [
                anchor
                + (self._used["pcc"][site][j] - self._base[site][j] if self._used else 0.0)
                + (pulse if site == site_of_event and j == 0 else 0.0)
                for j, anchor in enumerate(port["anchor_kw_kvar"])
            ]
        return targets

    def _exchange(self, request, actions):
        if set(request) != set(SITES) or set(actions) != set(SITES):
            raise ValueError("all and only configured sites must be present")
        size = len(self.cfg["actions_battery_pv_kw"])
        if any(type(a) is not int or not 0 <= a < size for a in actions.values()):
            raise ValueError("invalid device action index")
        if any(not isfinite(r) or r < 0 for r in request.values()):
            raise ValueError("invalid upward request")
        d = self._decision
        pulse = self.event["kw"] if self.event["start"] <= d.slot < self.event["stop"] else 0.0
        targets = self._targets(pulse)
        if hasattr(self._coordinator, "meter_probe"):
            # Calibration may inject a signed Q pulse into the actual command.
            self._coordinator.meter_probe(d.slot, targets)
            if set(targets) != set(SITES) or any(
                len(pq) != 2 or not all(map(isfinite, pq)) for pq in targets.values()
            ):
                raise ValueError("invalid calibration target")
            targets = deepcopy(targets)
        # The current device response must never enter the same transmission hold.
        end = self._grid.advance(d.now_s, d.slot + 1, targets)
        _validate_pause(d.slot + 1, end, d.now_s, 1, self._clock["max_pause_lag_s"])
        actual = {site: p.execute(actions[site]) for site, p in self._plants.items()}
        frame = dict(
            slot=d.slot,
            write_s=d.now_s,
            end_s=end,
            arrival_s=end + self._clock["report_latency_s"],
            used_slot=d.report_slot,
            received_s=self._used["arrival_s"] if self._used else None,
            frequency=[d.frequency_sample_s, d.frequency_hz],
            event_kw=pulse,
            pcc={s: r["pcc"] for s, r in actual.items()},
            reports={s: _local_report(actual[s], p) for s, p in self._plants.items()},
            target=targets,
            request=dict(request),
            actions=dict(actions),
            delivered={s: r["delivered_kw"] for s, r in actual.items()},
            actual=actual,
        )
        self._frames.append(frame)
        if self._coordinator is not None:
            self._coordinator.receive(frame, self._plants)
        self._emit({"phase": "hold", **frame})
        if d.slot + 1 == self._clock["stop_s"]:
            self._finish()
            self.close()
            self._decision = None
        else:
            self._decision = self._observe(d.slot + 1, d.now_s, end)
        return self._decision, deepcopy(frame), self._decision is None

    def step(self, request, actions):
        if self._stack is None:
            raise RuntimeError("reset required before step")
        try:
            return self._exchange(request, actions)
        except BaseException:
            self.close()
            raise

    def _finish(self):
        stopped = self._grid.stop()
        _verify_prefixes(self._prefixes, stopped)
        trace = [(s.time_s, s.hz) for s in stopped]
        period = self._clock["native_frequency_period_s"]
        eps = self._clock["timestamp_epsilon_s"]
        if (
            trace[-1][0] < self._clock["stop_s"] - period - 1e-6
            or any(not isfinite(t) or not isfinite(hz) for t, hz in trace)
            or any(abs(b[0] - a[0] - period) > eps for a, b in zip(trace, trace[1:]))
        ):
            raise ValueError("frequency cadence or coverage")
        self._emit(dict(phase="native_frequency", reference_hz=self._reference_hz, samples=trace))
        sensors = self._grid.measure(self._frames, trace, self._emit)
        if set(sensors) != set(SITES) or any(len(x) != len(self._frames) for x in sensors.values()):
            raise ValueError("incomplete PCC measurements")
        self._result = self._frames, trace, sensors, self._reference_hz

    def result(self):
        if self._result is None:
            raise RuntimeError("no completed episode")
        return self._result

    def run(self, coordinator, emit=_ignore):
        """Drive a fresh episode with initialize/dispatch/receive callbacks."""
        with self:
            obs = self.reset(coordinator=coordinator, emit=emit)
            while obs is not None:
                request, actions = coordinator.dispatch(
                    obs.slot,
                    obs.now_s,
                    obs.frequency_sample_s,
                    obs.error_hz,
                    self._plants,
                )
                obs, _, _ = self.step(request, actions)
        return self.result()
