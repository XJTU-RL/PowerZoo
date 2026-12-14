"""同输入独立 OpenDSS 对照、会话隔离与诊断契约。"""

from contextlib import closing
from copy import deepcopy
from pathlib import Path
import shutil

import dss
import pytest

from studio.adapters.diagnosis import diagnose
from studio.adapters.powerzoo import create
from studio.backend import Sessions
from studio.diagnosis import Trial, scan, violation


def reference(folder, command):
    engine = dss.DSS.NewContext()
    engine.AllowChangeDir = False
    for cmd in [
        f'compile "{folder / "network.dss"}"',
        "set mode=snapshot controlmode=off",
        "CalcVoltageBases",
        "set stepsize=3600 number=1 maxiterations=100 tolerance=1e-8",
    ]:
        engine.Text.Command = cmd
    if command:
        engine.Text.Command = command
    circuit = engine.ActiveCircuit
    circuit.Solution.SolveSnap()
    assert circuit.Solution.Converged
    circuit.SetActiveBus("675")
    bus = circuit.ActiveBus
    v = bus.puVmagAngle[2 * list(bus.Nodes).index(3)]
    circuit.SetActiveElement("Line.692675")
    amps = circuit.ActiveCktElement.CurrentsMagAng[::2]
    return v, -circuit.TotalPower[0], circuit.Losses[0] / 1000, amps


def test_native_counterfactual(tmp_path):
    folder = Path(
        shutil.copytree(
            Path(__file__).resolve().parents[1] / "node_systems/13Bus",
            tmp_path / "case",
        )
    )
    base, grid, loss, amps = reference(folder, None)
    with closing(create()) as box:
        for group, key, cmd in [
            ("loads", "Load.675c", "Edit Load.675c kW=261 kvar=190.8"),
            ("controls", "Capacitor.cap1", "Edit Capacitor.cap1 states=[0]"),
            ("branches", "Line.692675", "Edit Line.692675 Length=450"),
        ]:
            report = diagnose(create, box, bus="Bus.675", phase=3, group=group)
            assert not report["failed"]
            rows = report["results"]
            assert rows == sorted(rows, key=lambda r: -abs(r["delta_v"]))
            item = next(r for r in rows if r["device"] == key)
            v, p, w, i = reference(folder, cmd)
            assert report["v"] == pytest.approx(base, abs=1e-7)
            assert item["v"] == pytest.approx(v, abs=1e-7)
            assert item["delta_v"] == pytest.approx(v - base, abs=1e-7)
            assert item["relief"] == pytest.approx(v - base, abs=1e-7)
            assert item["grid_delta_kw"] == pytest.approx(p - grid, abs=1e-4)
            assert item["loss_delta_kw"] == pytest.approx(w - loss, abs=1e-4)
            edge = next(e for e in item["response"] if e["id"] == "Line.692675")
            delta = i - amps
            assert edge["delta_a"] == pytest.approx(max(delta, key=abs), abs=1e-4)
            assert edge["delta_a"] == pytest.approx(
                delta[3 * edge["port"] + edge["phase"] - 1], abs=1e-4
            )
            if group == "controls":
                assert item["relief"] < 0 and item["added"]
                up = next(
                    r
                    for r in rows
                    if r["device"] == "RegControl.reg3" and r["after"] > r["before"]
                )
                assert up["relief"] > 0 and up["resolved"]


@pytest.mark.parametrize(
    "network,bus", [("13Bus", "675"), ("34Bus", "844"), ("123Bus", "67")]
)
def test_same_frame_weather(network, bus):
    with closing(create(network=network, weather=True)) as box:
        box.run("step")
        saved = deepcopy(box.frame)
        report = diagnose(create, box, bus="Bus." + bus, phase=1, group="controls")
        assert report["baseline"]["weather"] == saved["weather"]
        assert report["seconds"] == saved["seconds"] > 0
        assert not report["failed"]
        rows = {r["field"]: r for r in report["results"]}
        for field in ["wind", "Pmpp"]:
            assert rows[field]["power"]["before"] > rows[field]["power"]["after"] > 0
        assert "limit_reason" not in rows["wind"]["trace"]
        assert saved == box.frame
        assert box.run("undo")["seconds"] == 0


def test_session_and_reserve():
    sessions = Sessions(create, ["13Bus"], diagnose)
    data = sessions.handle("open", wind=False)
    token = data["token"]
    args = dict(bus="Bus.675", phase=3, group="controls")
    try:
        plan = dict(
            data["model"]["plan"],
            changes=[
                dict(
                    kind="Storage",
                    name="park",
                    bus="Bus.675",
                    phases=[1, 2, 3],
                    values={"%stored": 10},
                )
            ],
        )
        updated = sessions.handle("model", token, 1, plan=plan)
        saved = deepcopy(updated["frame"])
        for invalid in [
            dict(phase=True),
            dict(bus="Load.675c"),
            dict(group="script"),
            dict(command="solve"),
        ]:
            with pytest.raises(ValueError):
                sessions.handle("diagnose", token, 2, **dict(args, **invalid))
        with pytest.raises(ValueError, match="过期"):
            sessions.handle("diagnose", token, 1, **args)
        report = sessions.handle("diagnose", token, 2, **args)["report"]
        assert report["model_sha"] == updated["model"]["sha"]
        row = next(
            r
            for r in report["results"]
            if r["device"] == "Storage.park" and r["after"] > 0
        )
        assert row["trace"]["applied"]["kw"] == 0
        assert row["trace"]["limit_reason"]
        assert row["delta_v"] == pytest.approx(0, abs=1e-7)
        assert sessions.active[token][1].frame == saved
        assert sessions.handle("step", token, 2)["frame"]["readings"]["Storage.park"][
            "soc"
        ] == pytest.approx(0.1)
    finally:
        sessions.handle("close", token)


def test_scan_requires_reproduction_and_keeps_failures_separate():
    with closing(create()) as box:
        frame = box.frame
        model = box.description()
        altered = deepcopy(frame)
        altered["readings"]["Bus.675"]["voltage"][3] += 0.001
        trials = [Trial("RegControl.reg1", "tap", 16, n, "档") for n in (15, 17)]

        def solve(t):
            if t is None:
                return frame
            if t.after == 15:
                return dict(frame, converged=False)
            return altered

        with pytest.raises(ValueError, match="超差"):
            scan(model, frame, "Bus.675", 3, trials, lambda _: altered)
        result = scan(model, frame, "Bus.675", 3, trials, solve)
        assert len(result["results"]) == len(result["failed"]) == 1
        assert "未收敛" in result["failed"][0]["error"]
        altered["readings"]["Bus.675"]["voltage"][3] = None
        with pytest.raises(ValueError, match="缺测"):
            scan(model, altered, "Bus.675", 3, trials, solve)
        assert violation(1.07, [0.95, 1.05]) == pytest.approx(0.02)


def test_svg_and_hourly_demand():
    with closing(create()) as base:
        plan = dict(
            base.plan,
            changes=[
                dict(kind=kind, name=name, bus="Bus.675", phases=[1, 2, 3])
                for kind, name in [("SVG", "var1"), ("VariableLoad", "factory")]
            ],
        )
    with closing(create(plan=plan)) as box:
        point = deepcopy(box.run("step"))
        controls = diagnose(create, box, bus="Bus.675", phase=3, group="controls")
        svg = [r for r in controls["results"] if r["device"] == "Generator.var1"]
        assert len(svg) == 2
        for item in svg:
            assert item["power"]["unit"] == "kvar"
            assert item["power"]["after"] == pytest.approx(item["after"], abs=1e-4)
            assert item["after"] * item["relief"] > 0
        loads = diagnose(create, box, bus="Bus.675", phase=3, group="loads")
        row = next(r for r in loads["results"] if r["device"] == "Load.factory")
        schedule = point["readings"]["Load.factory"]["variable_load"]
        assert row["before"] == schedule["multiplier"]
        for key in ("kw", "kvar"):
            assert row["trace"]["applied"][key] == pytest.approx(
                schedule["scheduled_" + key] * 0.9
            )
        assert point == box.frame
