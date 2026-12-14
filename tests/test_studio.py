"""Studio 独立分发和在线适配边界。"""

from pathlib import Path
import subprocess
import sys

from studio.backend import WEB, ASSETS
from studio.contracts import load_recording

ROOT = Path(__file__).resolve().parents[1]


def test_standalone_no_site_packages():
    check = """
from studio.backend import LocalServer
import sys
with LocalServer(0, None, ()) as server:
    assert server.recording()["model"]["network"] == "13Bus"
assert not {"dss", "torch", "envs", "utils", "studio.adapters"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-S", "-c", check], cwd=ROOT, check=True)


def test_legacy_paths_and_assets():
    from envs.distribution_sandbox.__main__ import create
    from studio.adapters.powerzoo import create as factory

    assert create is factory
    assert all((WEB / asset).is_file() for asset in ASSETS.values())
    assert load_recording(WEB / "demo.json.gz")["schema"] == 1


def test_solar_cycle_and_city_loads():
    import pytest
    from studio.adapters.powerzoo import create

    b = create(weather=True)
    try:
        params = dict(b.frame["weather"]["settings"], cycle=True, schedule=True)
        noon = b.run("weather", **params)
        assert noon["weather"]["sun"] == 800
        night = b.run("weather", **dict(params, start_hour=23, spread=100))
        assert night["weather"]["sun"] == 0
        assert abs(night["readings"]["PVSystem.solar"]["powers"][0][0]) < 1e-6
        assert night["load"] < noon["load"]
        assert night["seconds"] == noon["seconds"] == 0
        midnight = b.run("step")
        assert midnight["weather"]["hour"] == 0
        assert midnight["seconds"] == 3600
        assert b.run("undo")["weather"] == night["weather"]
        with pytest.raises(ValueError):
            b.run("weather", **dict(params, start_hour=24))
        assert (
            b.run("weather", **dict(params, start_hour=23, cycle=False))["weather"][
                "sun"
            ]
            == 800
        )
    finally:
        b.close()


def test_three_phase_unbalance_from_native_phasors():
    import pytest
    import cmath
    from studio.adapters.powerzoo import create

    box = create()
    try:
        a = cmath.exp(2j * cmath.pi / 3)
        for name in box.session.bus_names:
            box.session.native.SetActiveBus(name)
            bus = box.session.native.ActiveBus
            row = box.frame["readings"]["Bus." + name]
            if len(row["voltage"]) < 3:
                assert row["vuf_pct"] is None
                continue
            values = bus.Voltages
            phases = {
                n: complex(*values[2 * i : 2 * i + 2]) for i, n in enumerate(bus.Nodes)
            }
            u, v, w = (phases[i] for i in (1, 2, 3))
            expected = 100 * abs(u + a * a * v + a * w) / abs(u + a * v + a * a * w)
            assert row["vuf_pct"] == pytest.approx(expected, abs=1e-5)
    finally:
        box.close()


def test_model_transaction_and_isolation():
    import pytest
    from studio.adapters.powerzoo import NETWORKS, create
    from studio.backend import Sessions

    pool = Sessions(create, NETWORKS)
    original = pool.handle("open", wind=False)
    other = pool.handle("open", wind=False)
    plan = original["model"]["plan"]

    def apply(items, version=1):
        return pool.handle(
            "model", original["token"], version, plan=dict(plan, changes=items)
        )

    changes = [
        dict(kind="Storage", name="park", bus="Bus.675", phases=[1]),
        dict(kind="Load", name="shop", bus="Bus.675", phases=[1, 2, 3]),
        dict(kind="Capacitor", name="bank", bus="Bus.611", phases=[3]),
        dict(id="Storage.batt1", values={"kWhRated": 320, "%EffCharge": 90}),
        dict(id="Storage.park", values={"kWRated": 40}),
        dict(id="Load.shop", values={"kW": 80}),
    ]
    try:
        for bad in [
            dict(id="Line.671680", values={"Like": "x"}),
            dict(id="Storage.batt1", values={"kWRated": 105}),
            dict(changes[0], name="x\nclear"),
            dict(changes[1], name="671"),
            dict(changes[2], phases=[1]),
            dict(id="Load.671", values={"kW": float("nan")}),
        ]:
            with pytest.raises(ValueError):
                apply([bad])
        result = apply(changes)
        assert result["model"]["sha"] != original["model"]["sha"]
        assert len(result["model"]["devices"]) == 58
        assert result["model"]["controls"]["Storage.park"]["max"] == 40
        assert result["frame"]["readings"]["Storage.batt1"]["soc"] == 0.5
        assert result["frame"]["grid"][0] > original["frame"]["grid"][0]
        assert pool.active[other["token"]][1].frame == other["frame"]
        with pytest.raises(ValueError, match="过期"):
            apply([])
        assert apply([], 2)["frame"]["readings"] == original["frame"]["readings"]
        assert apply(changes, 3)["model"]["sha"] == result["model"]["sha"]
    finally:
        pool.expire(0)


def test_pairing_and_isolated_action():
    from copy import deepcopy
    import pytest
    from studio.contracts import pair
    from studio.adapters.experiment import experiment
    from studio.adapters.powerzoo import create

    demo = load_recording(WEB / "demo.json.gz")
    other = load_recording(WEB / "ippo.json.gz")
    data = pair(demo, other)
    assert data["alternate_meta"]["algo"] == "ippo"
    original = deepcopy(data)
    key = "Storage.batt1"
    for arm in ("candidate", "alternate", "hold"):
        frame = experiment(create, data, arm=arm, version=1, key=key, value=0)
        assert frame["readings"][key]["soc"] == pytest.approx(0.5)
        if arm != "hold":
            assert abs(frame["grid"][0] - data[arm][0]["grid"][0]) > 1
    limited = experiment(create, data, arm="candidate", version=5, key=key, value=80)
    assert limited["trace"][key]["applied"]["kw"] == 0
    assert data == original
    with pytest.raises(ValueError):
        experiment(create, data, arm="candidate", version=1, key=key, value=101)
    data["candidate"][1]["grid"][0] += 1
    with pytest.raises(ValueError, match="复现超差"):
        experiment(create, data, arm="candidate", version=2, key=key, value=0)
    other["candidate"][3]["loads"].clear()
    with pytest.raises(ValueError, match="负荷"):
        pair(demo, other)
    other["meta"]["scenario_id"] = "wrong"
    with pytest.raises(ValueError, match="不一致"):
        pair(demo, other)


def test_preserve_q_and_linecode_units():
    import pytest
    from studio.adapters.powerzoo import create

    base = create()
    try:

        def edit(key, **values):
            return create(plan=dict(base.plan, changes=[dict(id=key, values=values)]))

        changed = edit("Load.671", kW=1450)
        try:
            assert changed.parameters["Load.671"]["kvar"] == 660
        finally:
            changed.close()
        key = "Line.650632"
        params = base.parameters[key]
        same = edit(key, Rmatrix=params["Rmatrix"])
        try:
            assert same.frame["losses"] == pytest.approx(base.frame["losses"], abs=1e-4)
        finally:
            same.close()
        values = params["Rmatrix"].copy()
        values[0] *= 1.15
        changed = edit(key, Rmatrix=values)
        try:
            assert changed.frame["losses"][0] > base.frame["losses"][0] + 1
            assert changed.parameters[key]["units"] == params["units"] == "ft"
            assert changed.parameters[key]["Xmatrix"] == pytest.approx(
                params["Xmatrix"]
            )
            assert changed.parameters[key]["Cmatrix"] == pytest.approx(
                params["Cmatrix"]
            )
        finally:
            changed.close()
        with pytest.raises(ValueError, match="半正定"):
            edit(key, Rmatrix=[-1] + values[1:])
        with pytest.raises(ValueError, match="下三角"):
            edit(key, Xmatrix=[1])
    finally:
        base.close()


def test_edit_one_native_parameter_per_device_type():
    from studio.adapters.powerzoo import create
    from studio.adapters.modeling import FIELDS

    b = create(weather=True)
    try:
        edits = {
            "Vsource.source": {"pu": 1.01},
            # 平台效率曲线止于 1.2，最高温度倍率按外推为 1.6：Pmpp 240 时最大直流 1.152 pu。
            "PVSystem.solar": {"Pmpp": 240},
            "Generator.wind": {"kVA": 560},
            "Transformer.sub": {"XHL": 0.009},
            "Capacitor.cap1": {"kvar": 550},
            "RegControl.reg1": {"Band": 3},
            "Line.650632": {"Length": 2100},
            "Storage.batt1": {"%EffDischarge": 90},
            "Load.671": {"Model": 2},
        }
        assert set(FIELDS) == {key.split(".")[0] for key in edits}
        changes = [dict(id=key, values=values) for key, values in edits.items()]
        m = create(weather=True, plan=dict(b.plan, changes=changes))
        try:
            assert m.frame["converged"] and m.frame["grid"] != b.frame["grid"]
            for key, values in edits.items():
                assert values.items() <= m.parameters[key].items()
            assert m.devices["Generator.wind"]["kva"] == 560
            assert m.devices["PVSystem.solar"]["pmpp"] == 240
        finally:
            m.close()
    finally:
        b.close()


def test_independent_asset_build_and_single_transaction(tmp_path):
    import json
    import pytest
    from studio.asset_pack import read_pack
    from studio.adapters.powerzoo import create

    out = tmp_path / "pack.json"
    subprocess.run(
        [sys.executable, "-S", str(ROOT / "assets/pack.py"), "--output", str(out)],
        cwd=tmp_path,
        check=True,
    )
    catalog = read_pack(out)
    base = create()
    try:
        for i, preset in enumerate(catalog["presets"]):
            name = f"asset{i}"
            change = dict(
                kind=preset["kind"],
                name=name,
                bus="Bus.675",
                phases=[1, 2, 3],
                values=preset["values"],
            )
            box = create(plan=dict(base.plan, changes=[change]))
            try:
                key = preset["kind"] + "." + name
                assert preset["values"].items() <= box.parameters[key].items()
                assert box.frame["converged"] and len(box.plan["changes"]) == 1
            finally:
                box.close()
        out.write_text(json.dumps({"schema": 1}))
        with pytest.raises(ValueError, match="校验值"):
            read_pack(out)
    finally:
        base.close()
