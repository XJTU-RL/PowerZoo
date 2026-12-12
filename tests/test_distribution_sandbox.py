"""13Bus 沙盘的真实 OpenDSS 对拍；故障和缺测用明确的受控输入。"""

from hashlib import sha256
import json
from pathlib import Path
import shutil

import dss
import numpy as np
import pytest

from envs.distribution_sandbox.__main__ import Sessions, create
from envs.distribution_sandbox.mapping import phase_status
from envs.powergrid.measurements import line_loading

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "node_systems/13Bus"


def hashes():
    files = [
        ROOT / "configs/systems/13Bus.yaml",
        ROOT / "configs/experiments/vvc_13bus_smoke.yaml",
    ]
    return {
        p: sha256(p.read_bytes()).digest()
        for p in [*files, *MODEL.rglob("*")]
        if p.is_file()
    }


@pytest.fixture(scope="module", autouse=True)
def immutable_inputs():
    before = hashes()
    yield
    assert hashes() == before


@pytest.fixture
def box():
    sandbox = create()
    yield sandbox
    sandbox.session.close()


def preview(box, key, value):
    return box.run("preview", key=key, value=value)


def independent(tmp_path, scale, wind=None):
    # 原生 C-API 新上下文，不经过 DSSSession / prepare / 帧组装。
    folder = Path(shutil.copytree(MODEL, tmp_path / "independent"))
    engine = dss.DSS.NewContext()
    engine.AllowChangeDir = False
    engine.Text.Command = f'compile "{folder / "network.dss"}"'
    if wind is not None:
        engine.Text.Command = f"New Generator.wind bus1=680.1.2.3 phases=3 kV=4.16 model=1 status=fixed kVA=600 kW={wind} kvar=0"
    engine.Text.Command = "set mode=snapshot controlmode=off"
    engine.Text.Command = "CalcVoltageBases"
    engine.Text.Command = "set stepsize=3600 number=1 maxiterations=100 tolerance=1e-8"
    c = engine.ActiveCircuit
    for name in c.Loads.AllNames:
        c.Loads.Name = name
        p, q = c.Loads.kW, c.Loads.kvar
        c.Loads.kW = p * scale
        c.Loads.kvar = q * scale
    c.Solution.SolveSnap()
    assert c.Solution.Converged
    return engine


@pytest.mark.parametrize("scale", [1, 1.15])
def test_inventory_and_native_measurements(box, tmp_path, scale):
    engine = independent(tmp_path, scale)
    c = engine.ActiveCircuit
    f = preview(box, "Load.*", scale)
    r = f["readings"]
    ids = set(c.AllElementNames)
    assert set(box.devices) == set(r) == ids | {"Bus." + n for n in c.AllBusNames}
    assert len(c.AllBusNames) == 16
    assert len(ids) == 39
    assert sum(k.startswith(("Line.", "Transformer.")) for k in ids) == 17
    assert sum(k.startswith("Load.") for k in ids) == 15
    assert {
        k
        for k in ids
        if k.startswith("Load.") and box.devices[k]["parents"] == ["Bus.634"]
    } == {"Load.634a", "Load.634b", "Load.634c"}
    for name in c.AllBusNames:
        c.SetActiveBus(name)
        bus = c.ActiveBus
        assert box.devices["Bus." + name]["xy"] == [bus.x, bus.y]
        row = r["Bus." + name]
        z = dict(zip(bus.Nodes, bus.Voltages.view(complex)))
        for n, v in z.items():
            assert row["voltage"][n] == pytest.approx(
                abs(v) / bus.kVBase / 1000, abs=1e-7
            )
        for pair, v in row["line_voltage"].items():
            a, b = divmod(pair, 10)
            assert v == pytest.approx(
                abs(z[a] - z[b]) / bus.kVBase / 1000 / np.sqrt(3), abs=1e-7
            )
    for key in ids:
        c.SetActiveElement(key)
        obj = c.ActiveCktElement
        d = box.devices[key]
        assert d["buses"] == list(obj.BusNames)
        assert d["nodes"] == list(obj.NodeOrder)
        props = box.properties(key)
        assert set(props) == set(obj.AllPropertyNames)
        if key.startswith("RegControl."):
            assert box.devices[d["link"]]["link"] == key
            assert "powers" not in r[key]
            continue
        np.testing.assert_allclose(
            r[key]["powers"], obj.TotalPowers.reshape(-1, 2), atol=1e-4, rtol=0
        )
        np.testing.assert_allclose(
            r[key]["currents_a"], obj.CurrentsMagAng[::2], atol=1e-4, rtol=0
        )
        np.testing.assert_allclose(
            r[key]["conductor_pq"], obj.Powers.reshape(-1, 2), atol=1e-4, rtol=0
        )
    np.testing.assert_allclose(f["grid"], -c.TotalPower, atol=1e-4, rtol=0)
    np.testing.assert_allclose(f["losses"], c.Losses / 1000, atol=1e-4, rtol=0)
    engine.ClearAll()
    assert preview(box, "Load.*", scale)["readings"] == r


def test_controls_and_one_capture(box, monkeypatch):
    calls = []
    original = box.session.read_state

    def read():
        calls.append(1)
        return original()

    monkeypatch.setattr(box.session, "read_state", read)
    before = box.frame
    after = preview(box, "Load.*", 1.15)
    assert calls == [1]
    assert before["losses"][0] < after["losses"][0]
    a, b = before["readings"], after["readings"]
    assert a["Bus.611"]["voltage"][3] > b["Bus.611"]["voltage"][3]
    assert max(a["Line.650632"]["currents_a"]) < max(b["Line.650632"]["currents_a"])
    assert b["Line.650632"]["loading_pu"] > 1
    assert any(0.8 <= r.get("loading_pu", 0) <= 1 for r in a.values())
    one = preview(box, "Load.634b", 0.5)
    assert one["trace"]["Load.634b"]["requested"] == {"kw": 60, "kvar": 45}
    assert one["values"]["Load.634a"] == 1.15
    tap = preview(box, "RegControl.reg1", 18)
    assert tap["readings"]["RegControl.reg1"]["tap"] == pytest.approx(1.0125)
    cap = preview(box, "Capacitor.cap1", 0)
    assert cap["readings"]["Capacitor.cap1"]["state"] == 0
    assert cap["grid"][1] > tap["grid"][1]
    assert box.run("undo")["readings"] == tap["readings"]
    assert box.run("reset")["readings"] == a


def test_soc_interval_and_limits(box):
    key = "Storage.batt1"
    for kw in [100, 40, 40]:
        f = preview(box, key, kw)
        assert f["seconds"] == 0 and f["readings"][key]["soc"] == 0.5
        assert f["trace"][key]["measured"]["kw"] == pytest.approx(min(76, kw), abs=1e-4)
    step = box.run("step")
    assert step["seconds"] == 3600
    assert step["readings"][key]["soc"] == pytest.approx(
        0.5 - 40 / 0.95 / 200, abs=1e-7
    )
    assert step["interval"][key]["measured"]["kw"] == pytest.approx(40, abs=1e-4)
    assert step["trace"][key]["applied"]["kw"] == pytest.approx(36, abs=1e-4)
    assert box.run("undo")["readings"] == f["readings"]
    preview(box, key, -30)
    assert box.run("step")["readings"][key]["soc"] == pytest.approx(
        0.5 + 30 * 0.95 / 200, abs=1e-7
    )


def test_wind_reverse_and_isolation(box, tmp_path):
    baseline = box.frame
    wind = create(True)
    engine = independent(tmp_path, 1, 450)
    try:
        assert wind.description()["sha"] != box.description()["sha"]
        assert set(wind.devices) - set(box.devices) == {"Generator.wind"}
        f = preview(wind, "Generator.wind", 450)
        assert f["readings"]["Line.671680"]["powers"][0][0] < -400
        assert f["grid"][0] < baseline["grid"][0]
        np.testing.assert_allclose(
            f["grid"], -engine.ActiveCircuit.TotalPower, atol=1e-4, rtol=0
        )
        assert box.run("reset")["readings"] == baseline["readings"]
        assert abs(wind.run("reset")["readings"]["Line.671680"]["powers"][0][0]) < 0.01
    finally:
        wind.session.close()
        engine.ClearAll()


def test_reject_and_recover_real_nonconvergence(box, monkeypatch):
    before = box.frame
    for key, value in [
        ("Load.*", True),
        ("Storage.batt1", 101),
        ("Load.671", -1),
        ("RegControl.reg1", 4.5),
        ("Capacitor.cap1", 2),
        ("Load.*", float("nan")),
        ("Generator.wind", 100),
        ("Line.671692", 0),
        ("Load.671;clear", 1),
    ]:
        with pytest.raises(ValueError):
            preview(box, key, value)
    original = box.session.solve

    def fail():
        # 受控故障，仅缩小临时求解的迭代预算，实际触发 OpenDSS 未收敛。
        box.session.native.Solution.MaxIterations = 1
        original()

    with monkeypatch.context() as patch:
        patch.setattr(box.session, "solve", fail)
        with pytest.raises(RuntimeError, match="未收敛"):
            preview(box, "Load.*", 1.5)
    assert box.frame is before and box.version == 1
    assert float(box.properties("Load.671")["kW"][0]) == 1155
    assert preview(box, "Load.*", 1)["readings"] == before["readings"]


def test_missing_and_zero():
    limits = [0.95, 1.05]
    assert phase_status(None, True, limits) == "缺测"
    assert phase_status(0, True, limits) == "失电"
    assert phase_status(0, False, limits) == "断开"
    assert line_loading(dict(normal_amps=0)) is None
    assert line_loading(dict(normal_amps=400, currents_a=[0], nodes=[1])) == 0


def test_tokens_serialization_and_cleanup():
    pool = Sessions(create)
    try:
        clients = [pool.handle("open", wind=False) for _ in range(2)]
        a, b = [client["token"] for client in clients]
        assert a != b
        result = pool.handle("step", a, 1)
        json.dumps(result, allow_nan=False)
        with pytest.raises(ValueError, match="过期"):
            pool.handle("reset", a, 1)
        assert pool.handle("reset", b, 1)["frame"]["seconds"] == 0
        path = pool.active[a][1].session.folder
        pool.handle("close", a)
        assert not path.exists()
    finally:
        pool.expire(0)


def test_unrated_and_open_switch_on_private_copy(box):
    from envs.distribution_sandbox.mapping import capture

    s = box.session
    s.command("Edit Line.650632 NormAmps=0")
    s.apply({"Line.671692": {"closed": 0}})
    s.solve()
    readings = capture(s, box.devices, box.limits)["readings"]
    assert readings["Line.650632"]["loading_pu"] is None
    assert not readings["Line.671692"]["closed"]
    assert set(readings["Bus.675"]["status"].values()) == {"断开"}
    assert box.run("reset")["readings"]["Line.671692"]["closed"]
