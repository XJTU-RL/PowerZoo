"""S100–112，公共协议兼容、物理时间、隔离仿真与溯源。"""

from contextlib import closing
import json
import pytest

from powerzoo.api import open_distribution
from powerzoo.contracts.distribution import DistributionBackend, check_session
from powerzoo.core.physics import field, settings
from powerzoo.core.scenarios import Weather, generate
from studio.backend import Sessions
from studio.workspace import Workspace


@pytest.fixture
def backend():
    with closing(open_distribution()) as backend:
        yield backend


@pytest.mark.parametrize("network", ["13Bus", "34Bus", "123Bus"])
@pytest.mark.parametrize("mode", ["manual", "native"])
def test_every_port(backend, network, mode):
    with closing(backend.create(network=network, mode=mode)) as box:
        check_session(box)
        s = box.session
        for key, device in box.devices.items():
            if not device.get("enabled") or device["kind"] == "RegControl":
                continue
            row = box.frame["readings"][key]
            s.require_element(key)
            element = s.native.ActiveCktElement
            assert row["currents_a"] == pytest.approx(
                element.CurrentsMagAng[::2], abs=1e-8
            )
            assert len(row["powers"]) == device["terminals"]
            for i, port in enumerate(row["powers"]):
                assert port == pytest.approx(
                    element.TotalPowers[2 * i : 2 * i + 2], abs=1e-8
                )


@pytest.mark.parametrize("step", [60, 300, 900, 3600])
def test_clock_ledger_and_events(backend, step):
    with closing(backend.create(step_s=step)) as box:
        first = box.frame
        plan = [dict(start=step, end=2 * step, key="Load.*", value=0.7)]
        if step != 60:
            with pytest.raises(ValueError):
                box.run("events", events=[dict(plan[0], start=60)])
        with pytest.raises(ValueError):
            box.run("events", events=plan + plan)
        assert box.frame is first
        f = box.run("events", events=plan)
        assert f["seconds"] == 0 and f["demand_kw"] == first["demand_kw"]
        box.run("preview", key="Storage.batt1", value=10)
        f = box.run("step")
        assert f["seconds"] == step and f["violation_s"] == step
        assert f["demand_kw"] == pytest.approx(0.7 * first["demand_kw"])
        energy = f["interval"]["Storage.batt1"]["energy"]
        assert energy["ac_kwh"] == pytest.approx(10 * step / 3600, abs=1e-6)
        assert abs(energy["residual_kwh"]) < 1e-6
        assert box.run("step")["demand_kw"] == first["demand_kw"]
        assert box.run("undo")["case_hash"] == f["case_hash"]
        assert box.frame["settled"] == f["settled"]


def test_no_extrapolation(backend):
    with closing(backend.create(step_s=900)) as box:
        box.run("scenario", series=generate(Weather(), 1))
        box.run("events", events=[dict(start=900, end=1800, key="speed", value=21)])
        f = box.run("step")
        assert f["weather"]["speed"] == 21 and f["weather"]["quality"] == "scenario"
        for _ in range(3):
            last = box.run("step")
        with pytest.raises(ValueError, match="终点"):
            box.run("step")
        assert box.frame is last
        assert box.run("undo")["seconds"] == 2700


def test_fork_and_stale_guard(backend, tmp_path):
    s = Sessions(backend.create, backend.networks, workspace=Workspace(tmp_path))
    try:
        d = s.handle("open", wind=False, step_s=60)
        token = d["token"]
        f = s.handle("step", token, 1)["frame"]
        assert (
            s.handle("history", token, 2, index=0)["frame"]["readings"]
            == d["frame"]["readings"]
        )
        child = s.handle("fork", token, 2, index=0)
        assert child["token"] != token and child["model"]["branch"]
        for op in ("defaults", "reload"):
            with pytest.raises(ValueError):
                s.handle(op, child["token"], 1)
        s.handle("preview", child["token"], 1, key="Load.*", value=0.5)
        with pytest.raises(ValueError):
            s.handle("study", token, 1, kind="compare")
        assert s.handle("resume", token, 2)["frame"] == f
        assert (
            s.handle("study", token, 2, kind="timeline", line="Line.650632")["report"][
                "points"
            ][-1]["settled"]["end"]
            == 60
        )
    finally:
        s.expire(0)


def test_audit_and_revert(backend, tmp_path):
    s = Sessions(backend.create, backend.networks, workspace=Workspace(tmp_path))
    try:
        a = s.handle("open", wind=False)
        key = "Line.650632"
        item = dict(
            id=key,
            values={"NormAmps": 560},
            evidence=dict(grade="B", document="算例文档 1", reviewer=""),
        )
        plan = dict(a["model"]["plan"], changes=[item])
        with pytest.raises(ValueError):
            s.handle("model", a["token"], 1, plan=plan)
        item["evidence"]["reviewer"] = "测试核验者"
        model = s.handle("model", a["token"], 1, plan=plan)["model"]
        assert model["devices"][key]["rating_grade"] == "B"
        assert model["provenance"][0]["old"] == dict(NormAmps=400)
        s.handle("defaults", a["token"], 2)
        assert (
            json.loads(
                next((tmp_path / "history").glob("*.json")).read_text(encoding="utf8")
            )
            == plan
        )
    finally:
        s.expire(0)


def test_rule_holds_deadtime_and_multistage(backend):
    with closing(backend.create(step_s=60, mode="rule")) as b:
        key = "RegControl.reg1"
        assert b.frame["values"][key] == 17
        with pytest.raises(ValueError):
            b.run("preview", key=key, value=18)
        assert b.run("step")["values"][key] == 17
        assert b.run("step")["values"][key] == 18
        plan = dict(
            b.plan, changes=[dict(id="Capacitor.cap1", values=dict(NumSteps=3))]
        )
    with closing(backend.create(plan=plan)) as b:
        powers = []
        for n in range(4):
            f = b.run("preview", key="Capacitor.cap1", value=n)
            assert f["readings"]["Capacitor.cap1"]["state"] == n
            powers.append(-f["readings"]["Capacitor.cap1"]["powers"][0][1])
        assert powers == sorted(powers) and powers[-1] > 500
        with pytest.raises(ValueError):
            b.run("preview", key="Capacitor.cap1", value=1.5)


def test_field_independent_of_electrical_identity():
    c = settings(dict(cloud_x=0, cloud_y=0, radius_m=25, advection=1), {})
    w = Weather(speed=10, direction=270).sample(0)
    for x in (0, 100, 200):
        a = field(c, w, x / 10, x, 0)
        b = field(c, w, x / 10 + 60, x, 0)
        assert a["shadow_pct"] == pytest.approx(50)
        assert a["sun"] < b["sun"] and a["panel"] < b["panel"]
    assert field(c, dict(w, rain=10), 0, 0, 0)["sun"] < field(c, w, 0, 0, 0)["sun"]
    assert field(dict(c, longitude=30), w, 0, 0, 0)["sun"] == 0


@pytest.mark.parametrize("network", ["13Bus", "34Bus", "123Bus"])
def test_environment_thermal_and_undo(backend, network):
    with closing(backend.create(network=network, weather=True, step_s=300)) as b:
        base = b.frame
        f = b.run("physics", settings=dict(humidity=95))
        assert (
            f["readings"]["PVSystem.solar"]["powers"]
            != base["readings"]["PVSystem.solar"]["powers"]
        )
        assert f["field"]["Generator.wind"]["speed"] != f["weather"]["speed"]
        assert any(d.get("zipv") for d in f["field"].values())
        assert any(d.get("hvac_pu", 0) > 0 for d in f["field"].values())
        assert f["demand_kw"] > base["demand_kw"]
        next_frame = b.run("step")
        assert abs(next_frame["balance_kw"]) < 0.001
        line = next(k for k, r in f["physical"].items() if "sag_m" in r)
        assert (
            next_frame["physical"][line]["temperature_c"]
            != f["physical"][line]["temperature_c"]
        )
        assert any(
            v.get("equivalent_age_h", 0) > 0 for v in next_frame["physical"].values()
        )
        assert b.run("undo")["physical"] == f["physical"]
        assert b.run("step")["case_hash"] == next_frame["case_hash"]


def test_v2g_cable_and_clipping(backend):
    with closing(backend.create(weather=True, step_s=300)) as b:
        ev = "Storage.batt1"
        line = "Line.650632"
        config = dict(ev=ev, v2g_kw=10, arrival=6, departure=20, cable=line)
        f = b.run("physics", settings=config)
        assert "sag_m" not in f["physical"][line]
        assert f["trace"][ev]["applied"]["kw"] == 10
        with pytest.raises(ValueError):
            b.run("preview", key=ev, value=-5)
        assert b.run("step")["physical"][ev]["soh"] < 1
        f = b.run("physics", settings=dict(config, arrival=18, departure=7))
        assert f["trace"][ev]["applied"]["kw"] == 0


def test_isolated_methods(backend):
    with closing(backend.create(mode="native")) as b:
        f = b.frame

        def method(k, **kw):
            report = b.study(backend.create, k, **kw)
            assert b.frame is f and b.version == 1
            return report

        line = "Line.650632"
        a = method("sensitivity", line=line, load="Load.671", bus="Bus.671", phase=1)
        for z in a["derivative"].values():
            assert z["voltage_pu"] < 0 and len(z["currents_a"]) == 6
        assert method("outage", line=line)["result"]["disconnected"] > 0
        with pytest.raises(ValueError):
            method("outage", line="Line.650632 enabled=yes")
        assert method("ablate")["reduced_violations"] == 18
        assert method("compare")["arms"]["native"]["result"]["violations"] == 2
        assert method("risk", seed=7) == method("risk", seed=7)
        joint = method("joint", changes={"RegControl.reg1": 24, "RegControl.reg3": 24})
        assert joint["result"]["violations"] == 0
        best = method("opf", keys=["RegControl.reg1", "RegControl.reg3"], price=0)
        assert best["solved"] == 9 and not best["best"]["result"]["feasible"]
        assert best["best"]["result"]["violations"] == 0
        assert b.run("step")["converged"]


@pytest.mark.parametrize("version", [0, 2, 3])
def test_protocol_rejects_other_majors(version):
    with pytest.raises(ValueError):
        DistributionBackend(
            "demo", ("demo",), lambda: None, lambda: None, version=version
        )


def test_portable_environment_excludes_equipment_binding(backend):
    pool = Sessions(backend.create, backend.networks)
    try:
        a = pool.handle("open", wind=False, weather=True)
        f = pool.handle(
            "physics",
            a["token"],
            1,
            settings=dict(
                latitude=20,
                longitude=103,
                utc_offset=8,
                humidity=68,
                ev="Storage.batt1",
                cable="Line.650632",
            ),
        )["frame"]
        d = pool.handle(
            "open", a["token"], 2, carry=True, wind=False, weather=True, network="34Bus"
        )
        other = d["frame"]["physics"]
        assert other["latitude"] == 20 and other["humidity"] == 68
        assert other["ev"] == other["cable"] == ""
        assert f["physics"]["ev"] == "Storage.batt1"
    finally:
        pool.expire(0)


def test_event_intervention_rebases_on_active_values(backend):
    with closing(backend.create(step_s=60)) as box:
        f = box.run("events", events=[dict(key="Load.*", value=0.7, start=0, end=60)])
        assert f["values"]["Load.671"] == 0.7
        with pytest.raises(ValueError):
            box.run("preview", key="Load.671", value=0.5)
        r = box.study(backend.create, "joint", changes={"Load.671": 0.5})
        assert r["result"]["load_kw"] < f["load"]
        assert box.run("step")["values"]["Load.671"] == 1


def test_minute_boundary_exact_with_native_dblhour(backend):
    with closing(backend.create(step_s=60)) as box:
        box.run("events", events=[dict(key="Load.*", value=0.5, start=1860, end=1920)])
        for i in range(1, 61):
            frame = box.run("step")
            assert frame["seconds"] == frame["settled"]["end"] == i * 60
            assert frame["values"]["Load.671"] == (0.5 if i == 31 else 1)
