"""Real SLX wiring inspection and injected clock/plant protocol tests (no MATLAB)."""

from contextlib import contextmanager
from copy import deepcopy

import pytest

from envs.lfc.multifeeder import MultiFeederEnv, SITES, load_scenario, verify_topology
from envs.lfc.multifeeder.transmission import _Grid
from envs.lfc.receiver_123 import Frequency


def test_native_drawing_and_scenario():
    ports = verify_topology()["ports"]
    assert tuple(ports) == SITES
    assert [v["bus"] for v in ports.values()] == [8, 6, 5]
    cfg = load_scenario()
    cfg["storage_action_limit_kw"]["IEEE34"] = 0
    assert load_scenario()["storage_action_limit_kw"]["IEEE34"] == 4


class PlantStub:
    storage = dict(reserve=0.1, kwh=8)
    ramp = 6

    def __init__(self, index):
        self.base = [100 + index, 20]

    def soc(self):
        return [0.5]

    def execute(self, action):
        return dict(
            action=action,
            delivered_kw=action,
            voltage={"1.1": 1.0},
            pcc=[self.base[0] - action, self.base[1] + action / 2],
        )


class GridStub:
    """Only a protocol fixture. Never presented as measured performance."""

    now = 20
    failure = None

    def start(self):
        self.targets = []
        return self.now

    def frequency(self):
        hz = tuple(
            Frequency(i / 5, 60.0 if i <= 110 else 59.9) for i in range(90, self.now * 5 + 1)
        )
        if self.failure == "future":
            return hz + (Frequency(self.now + 0.2, 60.0),)
        return hz

    def advance(self, start, until, target):
        assert self.now == start
        self.targets.append(deepcopy(target))
        self.now = until
        return until + 0.1 if self.failure == "late" else until

    def stop(self):
        data = self.frequency()
        if self.failure == "prefix":
            return (Frequency(18.0, 59.9),) + data[1:]
        return data

    def measure(self, frames, trace, emit):
        if self.failure == "meters":
            return {}
        return {s: [[-1.0, -1.0] for _ in frames] for s in SITES}


def fixture_env(failure=None):
    released = []
    grid = GridStub()
    grid.failure = failure

    @contextmanager
    def plants(cfg, reference, ieee37):
        try:
            yield {site: PlantStub(i) for i, site in enumerate(SITES)}
        finally:
            released.append("plants")

    @contextmanager
    def transmission(ports, clock):
        try:
            yield grid
        finally:
            released.append("grid")

    cfg = load_scenario()
    cfg["disturbance_site"] = "IEEE13"
    env = MultiFeederEnv(
        cfg,
        cfg["events"]["development"],
        "ref.json",
        "master.dss",
        plant_factory=plants,
        grid_factory=transmission,
    )
    return env, grid, released


def test_delayed_return_and_one_causal_frequency_per_decision():
    env, grid, released = fixture_env()
    with env:
        decision = env.reset()
        slow_slots = []
        for slot in range(20, 44):
            assert decision.slot == slot
            assert decision.frequency_sample_s == slot - 0.2
            if decision.slow_due:
                slow_slots.append(slot)
            assert decision.error_hz == pytest.approx(0 if slot <= 22 else 0.1)
            assert decision.report_slot == (slot - 2 if slot >= 22 else None)
            assert (decision.reports is None) == (slot < 22)
            decision, frame, done = env.step(dict.fromkeys(SITES, 4.0), dict.fromkeys(SITES, 2))
            assert frame["received_s"] == (slot - 0.9 if slot >= 22 else None)
            assert done == (slot == 43)
            # The caller must not be able to rewrite the next delayed PCC import.
            frame["pcc"]["IEEE34"][0] = 999
        assert slow_slots == list(range(22, 38, 2))
        assert decision is None
        frames, trace, sensors, reference = env.result()
        assert len(frames) == 24 and trace[-1][0] == 44 and reference == 60
        assert len(sensors["IEEE34"]) == 24
        assert grid.targets[0] == grid.targets[1]
        assert grid.targets[2]["IEEE13"] == [90000 + 32 - 2, 30001]
        assert grid.targets[2]["IEEE34"][0] == grid.targets[0]["IEEE34"][0] - 2
        assert grid.targets[2]["IEEE37"] == [18.0, 21.0]
        assert grid.targets[14]["IEEE13"] == [89998, 30001]
        with pytest.raises(RuntimeError, match="reset"):
            env.step({}, {})
    assert released == ["grid", "plants"]


class CoordinatorStub:
    def initialize(self, plants, emit):
        self.emit = emit
        self.probes = []

    def dispatch(self, slot, now, freq_time, error, plants):
        assert freq_time < now
        return dict.fromkeys(SITES, 4.0), dict.fromkeys(SITES, 2)

    def meter_probe(self, slot, targets):
        self.probes.append((slot, targets))

    def receive(self, frame, plants):
        self.emit(dict(phase="telemetry", slot=frame["slot"]))


def test_coordinator_and_step_are_equivalent():
    coordinator = CoordinatorStub()
    logs = []
    env, grid, released = fixture_env()
    result = env.run(coordinator, logs.append)
    manual, _, _ = fixture_env()
    manual.reset()
    for _ in range(24):
        manual.step(dict.fromkeys(SITES, 4.0), dict.fromkeys(SITES, 2))
    assert result == manual.result()
    assert [r["phase"] for r in logs] == ["telemetry", "hold"] * 24 + ["native_frequency"]
    assert [item[1] for item in coordinator.probes] == grid.targets
    assert released == ["grid", "plants"]


@pytest.mark.parametrize("failure", ["future", "late", "prefix", "meters"])
def test_error_closes_resources_and_prevents_partial_result(failure):
    env, _, released = fixture_env(failure)
    with pytest.raises((ValueError, RuntimeError)):
        env.run(CoordinatorStub())
    assert released == ["grid", "plants"]
    with pytest.raises(RuntimeError, match="no completed"):
        env.result()


def test_invalid_index_rejected_before_advancing():
    env, grid, released = fixture_env()
    env.reset()
    with pytest.raises(ValueError, match="action index"):
        env.step(dict.fromkeys(SITES, 0.0), dict.fromkeys(SITES, -1))
    assert not grid.targets and released == ["grid", "plants"]


def test_failed_command_readback_prevents_clock_advance():
    class Engine:
        writes = []

        def set_param(self, block, key, value, nargout):
            self.writes.append((block, key, value))

        def get_param(self, block, key):
            return "-1000"

    e = Engine()
    grid = _Grid(e, "test", {}, verify_topology()["ports"], {})
    with pytest.raises(RuntimeError, match="readback"):
        grid.advance(20.0, 21.0, dict.fromkeys(SITES, [200.0, 5.0]))
    assert len(e.writes) == 6
    assert e.writes[0] == ("test/load1p", "Value", "200000")


def test_calibration_probe_changes_the_written_and_measured_target():
    class Probe(CoordinatorStub):
        def meter_probe(self, slot, targets):
            if 34 <= slot < 36:
                targets["IEEE34"][1] += 4.0

    env, grid, _ = fixture_env()
    frames, *_ = env.run(Probe())
    for index, row in enumerate(frames):
        expected = 12942.530488711882 + 1.0 if index >= 2 else 12942.530488711882
        if 34 <= row["slot"] < 36:
            expected += 4.0
        assert row["target"]["IEEE34"][1] == grid.targets[index]["IEEE34"][1] == expected
