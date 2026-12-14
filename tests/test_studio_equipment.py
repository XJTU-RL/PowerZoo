"""三绕组支路与储能区间，逐项核对独立 OpenDSS 上下文。"""

from contextlib import closing
import json
from pathlib import Path
import shutil

import dss
import pytest

from studio.adapters.powerzoo import create
from studio.device_data import (
    check_curve,
    check_efficiency_curve,
    check_temperature_curve,
    peak_factor,
)

ROOT = Path(__file__).resolve().parents[1]
SOLAR = "PVSystem.solar"
# 引擎实测：两条曲线都在定义域外按端段斜率线性外推。
# 温度曲线横轴为组件温度 °C、纵轴为 Pmpp 倍率；效率曲线横轴为直流 / 逆变器 kVA。
TEMPERATURE = [[-50, 1.3], [25, 1.0], [110, 0.55]]
# 最大直流 = Pmpp 360 × 1.2 kW/m² × 最高倍率 1.3，相对 400 kVA 为 1.404。
EFFICIENCY = [[0, 0.82], [0.3, 0.95], [0.9, 0.97], [1.45, 0.97]]
# 平台 pv_physics.dss 现有的两条曲线：温度只到 0–100 °C，效率从 0.1 起、止于 1.2。
# 温度曲线在 −50 °C 被外推到 1.6，所以平台光伏的最大直流是 360 × 1.2 × 1.6 / 400 = 1.728 pu。
PLATFORM_TEMPERATURE = [[0, 1.2], [25, 1.0], [75, 0.8], [100, 0.6]]
PLATFORM_EFFICIENCY = [[0.1, 0.86], [0.2, 0.9], [1.0, 0.98], [1.2, 0.99]]
TRANSFORMER = "Transformer.campus"
BATTERY = "Storage.bat"
CURVE = [[0, 0.8], [0.2, 0.92], [0.6, 0.96], [1, 0.96]]
CHANGES = [
    dict(
        kind="Transformer", name="campus", bus="Bus.675", phases=[1, 2, 3], windings=3
    ),
    dict(
        id=TRANSFORMER,
        values=dict(
            rated_kva=[600, 400, 200], r_pct=[0.4, 0.5, 0.7], tap_pu=[1, 1.00625, 1]
        ),
    ),
    dict(kind="Load", name="lab", bus="Bus.campus_aux", phases=[1, 2, 3]),
    dict(
        kind="Storage",
        name="bat",
        bus="Bus.campus_lv",
        phases=[1, 2, 3],
        values=dict(inverter_curve=CURVE),
    ),
]


def reference(tmp_path):
    folder = Path(shutil.copytree(ROOT / "node_systems/13Bus", tmp_path / "grid"))
    engine = dss.DSS.NewContext()
    engine.AllowChangeDir = False
    commands = [
        f'compile "{folder / "network.dss"}"',
        "New Transformer.campus phases=3 windings=3 buses=[675 campus_lv campus_aux] conns=[delta wye wye] "
        "kvs=[4.16 .48 .48] kvas=[600 400 200] %Rs=[.4 .5 .7] taps=[1 1.00625 1] XHL=3 XHT=4 XLT=4 %noloadloss=.2",
        "New Load.lab bus1=campus_aux.1.2.3 phases=3 conn=wye kv=.48 kw=40 kvar=12 model=1",
        "New XYCurve.test npts=4 xarray=[0 .2 .6 1] yarray=[.8 .92 .96 .96]",
        "New Storage.bat bus1=campus_lv.1.2.3 phases=3 conn=wye kv=.48 kWRated=50 kVA=50 kWhRated=100 "
        "%stored=50 %reserve=10 %EffCharge=95 %EffDischarge=95 %idlingkW=0 DispMode=external state=idling kvar=0 EffCurve=test",
        "set mode=snapshot controlmode=off",
        "CalcVoltageBases",
        "set stepsize=3600 number=1 maxiterations=100 tolerance=1e-8",
        "Edit Storage.bat state=discharging %discharge=72.96 kvar=0",
    ]
    for cmd in commands:
        engine.Text.Command = cmd
    engine.ActiveCircuit.Solution.SolveSnap()
    assert engine.ActiveCircuit.Solution.Converged
    return engine


def test_branch_native_and_energy(tmp_path):
    with closing(create()) as base:
        plan = dict(base.plan, changes=CHANGES)
        before = base.frame
    engine = reference(tmp_path)
    c = engine.ActiveCircuit
    with closing(create(plan=plan)) as b:
        assert b.devices[TRANSFORMER]["parents"] == [
            "Bus.675",
            "Bus.campus_lv",
            "Bus.campus_aux",
        ]
        for _ in range(2):
            f = b.run("preview", key=BATTERY, value=50)
            assert f["seconds"] == 0 and f["readings"][BATTERY]["soc"] == 0.5
        assert f["trace"][BATTERY]["applied"]["kw"] == pytest.approx(36.48)
        row = f["readings"][TRANSFORMER]
        t = c.Transformers
        t.Name = "campus"
        assert row["load_loss_kw"] == pytest.approx(t.LossesByType[2] / 1000, abs=1e-6)
        assert row["no_load_loss_kw"] == pytest.approx(
            t.LossesByType[4] / 1000, abs=1e-6
        )
        assert row["losses"][0] == pytest.approx(
            row["load_loss_kw"] + row["no_load_loss_kw"]
        )
        for i, winding in enumerate(row["windings"]):
            t.Wdg = i + 1
            assert winding["tap"] == pytest.approx(t.Tap)
            assert winding["rated_a"] == pytest.approx(t.kVA / (t.kV * 3**0.5))
            assert row["powers"][i] == pytest.approx(
                c.ActiveCktElement.TotalPowers[2 * i : 2 * i + 2], abs=1e-5
            )
        assert max(w["loading_pu"] for w in row["windings"]) == row["loading_pu"]
        assert f["grid"] == pytest.approx(-c.TotalPower, abs=1e-4)
        c.Solution.FinishTimeStep()
        c.SetActiveElement(BATTERY)
        energy = b.run("step")["interval"][BATTERY]["energy"]
        assert energy["end_kwh"] == pytest.approx(
            float(c.ActiveDSSElement.Properties("kWhstored").Val), abs=1e-6
        )
        assert energy["losses_kwh"] == pytest.approx(3.52, abs=1e-6)
        assert abs(energy["residual_kwh"]) < 1e-6
        b.run("preview", key=BATTERY, value=-50)
        charge = b.run("step")["interval"][BATTERY]["energy"]
        assert charge["end_kwh"] == pytest.approx(55.6, abs=1e-5)
        assert abs(charge["residual_kwh"]) < 1e-6
        assert b.run("undo")["readings"][BATTERY]["soc"] == pytest.approx(0.1)
        assert b.run("reset")["readings"][BATTERY]["soc"] == 0.5
        sha = b.description()["sha"]
    with closing(create(plan=json.loads(json.dumps(plan)))) as restored:
        assert restored.description()["sha"] == sha
    with closing(create()) as base:
        assert base.frame == before


def test_winding_linkage_and_rejection():
    with closing(create()) as base:

        def plan(*changes):
            return dict(base.plan, changes=list(changes))

        for values in [
            dict(rated_kv=[4]),
            dict(tap_pu=[1, 1.003]),
            dict(XHT=0.2),
            {"%loadloss": 0.2, "r_pct": [0.2, 0.4]},
        ]:
            with pytest.raises(ValueError):
                create(plan=plan(dict(id="Transformer.xfm1", values=values)))
        with pytest.raises(ValueError):
            create(plan=plan(dict(CHANGES[0], phases=[1])))
        with closing(
            create(
                plan=plan(dict(id="Transformer.reg1", values=dict(tap_pu=[1, 1.0125])))
            )
        ) as reg:
            assert reg.frame["readings"]["RegControl.reg1"]["tap"] == pytest.approx(
                1.0125
            )
        for name, bus in [("13Bus", "675"), ("34Bus", "844"), ("123Bus", "67")]:
            with closing(create(network=name)) as case:
                change = dict(CHANGES[0], bus="Bus." + bus, windings=2)
                with closing(
                    create(network=name, plan=dict(case.plan, changes=[change]))
                ) as b:
                    assert b.devices["Bus.campus_lv"]["base_kv"] == pytest.approx(
                        0.48 / 3**0.5
                    )
                    assert len(b.frame["readings"][TRANSFORMER]["windings"]) == 2


@pytest.mark.parametrize(
    "curve",
    [
        [],
        [[0, 0.9], [1, 0.8]],
        [[0, 0.8], [0, 0.9], [1, 1]],
        [[0, 0.9], [1, float("nan")]],
        [[0, 0.6], [0.9, 0.6], [1, 1]],
    ],
)
def test_reject_invalid_curve(curve):
    with pytest.raises(ValueError):
        check_curve(curve)


def test_accept_pv_curves():
    check_temperature_curve(TEMPERATURE)
    check_efficiency_curve(EFFICIENCY, 360, 400, 1.3)
    # 覆盖要求随额定量和温度倍率变化：最大直流 = Pmpp × 1.2 kW/m² × 最高倍率。
    check_efficiency_curve([[0, 0.82], [0.6, 0.97]], 200, 400, 1.0)
    # 效率回落但出力仍不递减的段可以接受。
    check_efficiency_curve([[0, 0.82], [0.5, 0.96], [0.96, 0.93], [1.45, 0.97]], 360, 400, 1.3)


def test_peak_factor_includes_extrapolation():
    # 平台温度曲线从 0 °C 起，引擎在 −50 °C 按端段斜率外推到 1.6；覆盖全范围的曲线不外推。
    assert peak_factor(PLATFORM_TEMPERATURE) == pytest.approx(1.6)
    assert peak_factor(TEMPERATURE) == 1.3
    assert peak_factor([]) == 1.0
    # 允许范围之外的控制点不可达，−60 °C 处的倍率 2 不计入。
    beyond = [[-60, 2], [-50, 1.2], [25, 1], [110, 0.6]]
    check_temperature_curve(beyond)
    assert peak_factor(beyond) == pytest.approx(1.2)


@pytest.mark.parametrize(
    "curve",
    [
        [[25, 1.0]],
        [[-50, 1.3], [25, 1.0], [25, 0.9], [110, 0.5]],
        [[-50, 1.3], [-49.999999999999, 1.2], [25, 1.0], [110, 0.55]],
        [[0, 1.2], [25, 1.0], [100, 0.6]],
        [[-50, 0], [25, 1.0], [110, 0.5]],
        [[-50, 2.5], [25, 1.0], [110, 0.5]],
        [[-50, 1.3], [25, 1.1], [110, 1.05]],
        [[-50, 1.3], [25, float("nan")], [110, 0.55]],
    ],
)
def test_reject_invalid_temperature_curve(curve):
    with pytest.raises(ValueError):
        check_temperature_curve(curve)


@pytest.mark.parametrize(
    "curve",
    [
        [[0.1, 0.86], [0.5, 0.96]],
        [[0, 0.82], [0.6, 0.95], [0.3, 0.97]],
        [[0, 0.82], [0.3, 0.95]],
        [[0, 0.82], [0.3, 0.95], [1.3, 0.97]],
        [[0, 0.9], [1e-12, 0.91], [1.45, 0.97]],
        [[0, True], [1.45, 0.97]],
        [[0, 0.4], [0.9, 0.95]],
        [[0, 0.82], [1.45, 1.01]],
        [[0, 0.82], [1.0, 0.96], [1.45, 0.6]],
        [[0, 0.82], [1.45, float("inf")]],
        # 两端出力相同，但效率下降段内的出力先升后降。
        [[0, 0.82], [0.5, 0.96], [0.96, 0.5], [1.45, 0.97]],
    ],
)
def test_reject_invalid_efficiency_curve(curve):
    with pytest.raises(ValueError):
        check_efficiency_curve(curve, 360, 400, 1.3)


def pv_probe(curves):
    """独立的小电路：按给定曲线定义一台 400 kVA 光伏，返回引擎与电路。"""
    engine = dss.DSS.NewContext()
    engine.AllowForms = False
    for command in (
        "New Circuit.probe basekV=4.16 pu=1 phases=3",
        "New Line.l1 bus1=sourcebus bus2=680 phases=3 length=0.1 units=km r1=0.01 x1=0.01",
        "New Load.zero bus1=680.1.2.3 kw=0.001 kvar=0",
        *curves,
        "New PVSystem.pv bus1=680.1.2.3 phases=3 kV=4.16 conn=wye kVA=400 pf=1"
        " %cutin=0 %cutout=0 P-TCurve=pt EffCurve=eff",
        "Set voltagebases=[4.16]",
        "CalcVoltageBases",
    ):
        engine.Text.Command = command
    return engine, engine.ActiveCircuit


def test_engine_interpolates_efficiency_not_power():
    """出力单调性校验的前提：引擎线性插值效率，效率下降段内交流出力会先升后降。"""
    engine, c = pv_probe(
        [
            "New XYCurve.pt npts=2 xarray=[-50 110] yarray=[1 1]",
            "New XYCurve.eff npts=4 xarray=[0 0.5 0.96 1.45] yarray=[0.82 0.96 0.5 0.97]",
        ]
    )
    engine.Text.Command = "Edit PVSystem.pv Pmpp=400 temperature=25"
    output = []
    for dc_pu in (0.73, 0.96):
        engine.Text.Command = f"Edit PVSystem.pv irradiance={dc_pu}"
        c.Solution.SolveSnap()
        c.SetActiveElement("PVSystem.pv")
        output.append(-c.ActiveCktElement.TotalPowers[0])
    assert output[0] == pytest.approx(0.73 * (1.46 - 0.73) * 400, abs=1e-4)
    assert output[1] == pytest.approx(192, abs=1e-4)
    assert output[1] < output[0]


def test_engine_extrapolates_pv_curves_beyond_domain():
    """覆盖校验的前提：引擎在曲线定义域外按端段斜率线性外推，而不是截断。"""
    engine = dss.DSS.NewContext()
    engine.AllowForms = False
    for command in (
        "New Circuit.probe basekV=4.16 pu=1 phases=3",
        "New Line.l1 bus1=sourcebus bus2=680 phases=3 length=0.1 units=km r1=0.01 x1=0.01",
        "New Load.zero bus1=680.1.2.3 kw=0.001 kvar=0",
        "New XYCurve.pt npts=2 xarray=[0 25] yarray=[1.2 1]",
        "New XYCurve.eff npts=2 xarray=[0 0.5] yarray=[0.9 0.96]",
        "New PVSystem.pv bus1=680.1.2.3 phases=3 kV=4.16 conn=wye kVA=400 Pmpp=360 pf=1"
        " %cutin=0 %cutout=0 P-TCurve=pt EffCurve=eff",
        "Set voltagebases=[4.16]",
        "CalcVoltageBases",
    ):
        engine.Text.Command = command
    circuit = engine.ActiveCircuit
    # 组件 −10 °C 低于曲线起点；直流 360 × 1.28 kW 即 1.152 pu，高于曲线末端 0.5。
    engine.Text.Command = "Edit PVSystem.pv irradiance=1 temperature=-10"
    circuit.Solution.SolveSnap()
    circuit.SetActiveElement("PVSystem.pv")
    element = circuit.ActiveCktElement
    state = dict(zip(element.AllVariableNames, element.AllVariableValues))
    assert float(state["P_TFactor"]) == pytest.approx(1.2 + 0.2 * 10 / 25, abs=1e-9)
    assert float(state["Efficiency"]) == pytest.approx(0.96 + 0.12 * (1.152 - 0.5), abs=1e-9)


def test_read_platform_pv_curves():
    with closing(create(weather=True)) as b:
        params = b.parameters[SOLAR]
        # 原样读回 pv_physics.dss 的两条曲线：读取不按写入的范围规则拦截。
        assert params["temperature_curve"] == PLATFORM_TEMPERATURE
        assert params["efficiency_curve"] == PLATFORM_EFFICIENCY
        # 平台温度曲线最高倍率 1.2，最大直流 1.296 pu 超过其效率曲线末端 1.2，这一段靠外推。
        assert params["max_dc_pu"] == pytest.approx(360 * 1.2 * 1.6 / 400)
        # 曲线点须能原样序列化给浏览器。
        sent = json.loads(json.dumps(b.description(), allow_nan=False))
        assert sent["parameters"][SOLAR] == params


def test_read_curve_rejects_only_broken_shape():
    from studio.adapters.equipment import read_curve
    from studio.device_data import check_curve_shape

    engine = dss.DSS.NewContext()
    engine.AllowForms = False
    for command in (
        "New Circuit.probe basekV=4.16 pu=1 phases=3",
        "New XYCurve.narrow npts=3 xarray=[0 25 100] yarray=[1.2 1 0.6]",
        "New XYCurve.single npts=1 xarray=[0] yarray=[1]",
        "New PVSystem.pv bus1=sourcebus.1.2.3 phases=3 kV=4.16 kVA=400 Pmpp=360 P-TCurve=narrow",
        "New PVSystem.one bus1=sourcebus.1.2.3 phases=3 kV=4.16 kVA=400 Pmpp=360 P-TCurve=single",
    ):
        engine.Text.Command = command
    circuit = engine.ActiveCircuit

    class Session:
        native = circuit

        @staticmethod
        def read_property(element, key):
            circuit.SetActiveElement(element)
            return circuit.ActiveDSSElement.Properties(key).Val

    assert read_curve(Session(), "PVSystem.pv", "P-TCurve", check_curve_shape) == [
        [0, 1.2],
        [25, 1.0],
        [100, 0.6],
    ]
    with pytest.raises(ValueError):
        read_curve(Session(), "PVSystem.one", "P-TCurve", check_curve_shape)


def solar(base, **values):
    return dict(base.plan, changes=[dict(id=SOLAR, values=values)])


def solar_reference(tmp_path, temperature, efficiency):
    """独立上下文直接用新曲线定义光伏，不经过 Studio 的命令生成。"""
    folder = Path(shutil.copytree(ROOT / "node_systems/13Bus", tmp_path / "grid"))
    engine = dss.DSS.NewContext()
    engine.AllowChangeDir = False
    curves = [
        "New XYCurve.%s npts=%d xarray=[%s] yarray=[%s]"
        % (
            name,
            len(points),
            " ".join(str(p[0]) for p in points),
            " ".join(str(p[1]) for p in points),
        )
        for name, points in (("refPT", temperature), ("refEff", efficiency))
    ]
    commands = [
        f'compile "{folder / "network.dss"}"',
        "New Generator.wind bus1=680.1.2.3 phases=3 kV=4.16 kW=0 kvar=0 kVA=600 model=1 status=fixed",
        *curves,
        "New PVSystem.solar phases=3 bus1=680.1.2.3 kV=4.16 kVA=400 Pmpp=360 pf=1"
        " %cutin=0 %cutout=0 P-TCurve=refPT EffCurve=refEff",
        "set mode=snapshot controlmode=off",
        "CalcVoltageBases",
        "set stepsize=3600 number=1 maxiterations=100 tolerance=1e-8",
    ]
    for cmd in commands:
        engine.Text.Command = cmd
    return engine


def test_pv_curve_transaction_matches_native(tmp_path):
    with closing(create(weather=True)) as base:
        plan = solar(base, temperature_curve=TEMPERATURE, efficiency_curve=EFFICIENCY)
        original = base.frame
    engine = solar_reference(tmp_path, TEMPERATURE, EFFICIENCY)
    c = engine.ActiveCircuit
    with closing(create(weather=True, plan=plan)) as b:
        params = b.parameters[SOLAR]
        assert params["temperature_curve"] == TEMPERATURE
        assert params["efficiency_curve"] == EFFICIENCY
        assert params["Pmpp"] == 360 and params["kVA"] == 400
        # 最大直流 = Pmpp × 1.2 kW/m² × 最高温度倍率 1.3，相对 400 kVA。
        assert params["max_dc_pu"] == pytest.approx(360 * 1.2 * 1.3 / 400)
        settings = dict(b.frame["weather"]["settings"], spread=0)
        for sun, ambient in ((800, 24), (1200, -20), (1200, 50), (300, 24), (0, 24)):
            w = b.run("weather", **dict(settings, sun=sun, ambient=ambient))["weather"]
            engine.Text.Command = (
                f"Edit PVSystem.solar irradiance={w['sun'] / 1000:.12g}"
                f" temperature={w['panel']:.12g}"
            )
            c.Solution.SolveSnap()
            c.SetActiveElement("PVSystem.solar")
            element = c.ActiveCktElement
            native = dict(zip(element.AllVariableNames, element.AllVariableValues))
            row = b.frame["readings"][SOLAR]
            # 端口功率为三相总和。
            assert row["powers"][0][0] == pytest.approx(element.TotalPowers[0], abs=1e-5)
            assert row["pv"]["dc_kw"] == pytest.approx(float(native["PanelkW"]), abs=1e-6)
            assert row["pv"]["temperature_factor"] == pytest.approx(
                float(native["P_TFactor"]), abs=1e-9
            )
            assert row["pv"]["efficiency"] == pytest.approx(
                float(native["Efficiency"]), abs=1e-9
            )
            assert row["pv"]["desired_kw"] == pytest.approx(
                float(native["kW_out_desired"]), abs=1e-6
            )
        # 只替换本设备的曲线引用，平台共享的两条曲线对象保持原样。
        curves = b.session.native.XYCurves
        for name, expected in (
            ("MyPvsT", PLATFORM_TEMPERATURE),
            ("MyEff", PLATFORM_EFFICIENCY),
        ):
            curves.Name = name
            assert [
                list(p) for p in zip(curves.Xarray.tolist(), curves.Yarray.tolist())
            ] == expected
        sha = b.description()["sha"]
    with closing(create(weather=True, plan=json.loads(json.dumps(plan)))) as restored:
        assert restored.description()["sha"] == sha
    with closing(create(weather=True)) as untouched:
        assert untouched.frame == original


def test_reject_pv_curves_in_transaction():
    with closing(create(weather=True)) as base:
        for values in [
            dict(temperature_curve=[[0, 1.2], [25, 1.0], [100, 0.6]]),
            # 平台温度曲线外推到 1.6，效率曲线须覆盖到 1.728 pu。
            dict(efficiency_curve=[[0, 0.82], [1.296, 1]]),
            dict(efficiency_curve=[[0, 0.82], [1.8, 1.01]]),
            dict(efficiency_curve=[[0, 0.82], [1.0, 0.96], [1.3, 0.6], [1.8, 0.97]]),
            dict(efficiency_curve=[[0, 0.82], [0.5, 0.96], [0.96, 0.5], [1.8, 0.97]]),
            dict(temperature_curve=None),
            dict(temperature_curve="x"),
            dict(efficiency_curve=None),
            dict(Pmpp_pct=100),
        ]:
            with pytest.raises(ValueError):
                create(weather=True, plan=solar(base, **values))


@pytest.mark.parametrize(
    "first, second",
    [
        # 平台温度曲线外推后倍率为 1.6：Pmpp 240 时最大直流为 240 × 1.2 × 1.6 / 400 = 1.152 pu。
        (dict(Pmpp=240), dict(efficiency_curve=[[0, 0.82], [1.152, 0.97]])),
        (
            dict(temperature_curve=[[-50, 1.0], [25, 1.0], [110, 1.0]]),
            dict(efficiency_curve=[[0, 0.82], [1.08, 0.97]]),
        ),
    ],
)
def test_pv_curve_edit_sees_prior_changes(first, second):
    # 界面每次保存都追加一条修改并整份重编译，曲线校验须按前序修改后的生效值取。
    with closing(create(weather=True)) as base:
        changes = [dict(id=SOLAR, values=first), dict(id=SOLAR, values=second)]
        with closing(create(weather=True, plan=dict(base.plan, changes=changes))) as b:
            assert b.parameters[SOLAR]["efficiency_curve"] == second["efficiency_curve"]


def test_pv_ratings_and_curves_must_cover():
    with closing(create(weather=True)) as base:
        # 平台效率曲线止于 1.2；平台温度曲线在 −50 °C 外推到 1.6，
        # 最大直流 = Pmpp × 1.2 kW/m² × 1.6 / kVA，Pmpp 320 时已是 1.536。
        for values in (
            dict(Pmpp=320),
            dict(Pmpp=500),
            dict(kVA=200),
            dict(temperature_curve=[[-50, 1.5], [25, 1.0], [110, 0.5]]),
        ):
            with pytest.raises(ValueError):
                create(weather=True, plan=solar(base, **values))
        for values in (
            dict(Pmpp=240),
            dict(Pmpp=500, efficiency_curve=[[0, 0.82], [0.3, 0.95], [2.5, 0.97]]),
            dict(
                temperature_curve=[[-50, 1.5], [25, 1.0], [110, 0.5]],
                efficiency_curve=[[0, 0.82], [1.65, 0.97]],
            ),
            # −60 °C 的控制点不可达，最高倍率仍为 1.2，最大直流 1.296 pu。
            dict(
                temperature_curve=[[-60, 2], [-50, 1.2], [25, 1], [110, 0.6]],
                efficiency_curve=[[0, 0.82], [1.3, 0.97]],
            ),
        ):
            with closing(create(weather=True, plan=solar(base, **values))) as b:
                ratings = {k: v for k, v in values.items() if k in ("Pmpp", "kVA")}
                assert ratings.items() <= b.parameters[SOLAR].items()


def test_unrelated_model_edit_keeps_legacy_pv_curves():
    # 平台原始效率曲线止于 1.2，低于最大直流 1.728；不涉及光伏的建模不应因此被拒。
    with closing(create(network="34Bus", weather=True)) as base:
        plan = dict(base.plan, changes=[dict(id="Vsource.source", values=dict(pu=1.02))])
        with closing(create(network="34Bus", weather=True, plan=plan)) as b:
            assert b.parameters["Vsource.source"]["pu"] == 1.02
            assert b.parameters[SOLAR]["efficiency_curve"] == PLATFORM_EFFICIENCY


@pytest.mark.parametrize("end, phases", [("7", [1, 2, 3]), ("2", [2])])
def test_123bus_parallel_line_transaction(end, phases):
    from copy import deepcopy
    from hashlib import sha256

    from studio.adapters.powerzoo import NETWORKS
    from studio.backend import Sessions

    def inputs():
        return {
            path: sha256(path.read_bytes()).digest()
            for path in (ROOT / "node_systems/123Bus").rglob("*")
            if path.is_file()
        }

    files = inputs()
    pool = Sessions(create, NETWORKS)
    original = deepcopy(pool.handle("open", network="123Bus", wind=False))
    token = original["token"]
    model = original["model"]
    key = "Line.studio_link"
    line = dict(
        kind="Line",
        name="studio_link",
        bus="Bus.1",
        bus2="Bus." + end,
        phases=phases,
        values={"Length": 0.35},
    )

    def apply(changes, version):
        plan = dict(model["plan"], changes=changes)
        return pool.handle("model", token, version, plan=plan)

    version = original["frame"]["version"]
    try:
        if end == "7":
            active = pool.active[token][1]
            for bad in [
                dict(bus2="Bus.1"),
                dict(bus2="Bus.2", phases=[1]),
                dict(bus="Bus.61s", bus2="Bus.610"),
                dict(bus2="Bus.7.1"),
                dict(bus="Bus.1\nclear"),
                dict(phases=[True]),
                dict(phases=[1, 2]),
                dict(values={"Length": 0}),
                dict(values={"Length": float("inf")}),
                dict(values={"Length": True}),
                dict(values={"Length": "1\nclear"}),
                dict(values={"Length": 1, "LineCode": "custom"}),
            ]:
                with pytest.raises(ValueError):
                    apply([dict(line, **bad)], version)
                assert pool.active[token][1] is active
                assert active.frame == original["frame"]
                assert active.description() == model
                assert key not in active.devices

        added = apply([line], version)
        result = added["model"]
        assert result["sha"] != model["sha"]
        assert result["devices"].keys() == model["devices"].keys() | {key}
        device = result["devices"][key]
        assert device["parents"] == [line["bus"], line["bus2"]]
        assert device["nodes"] == phases * 2
        params = result["parameters"][key]
        assert params["Length"] == pytest.approx(0.35)
        assert params["units"] == "km"
        diagonal = [1] if len(phases) == 1 else [1, 0, 1, 0, 0, 1]
        assert params["Rmatrix"] == pytest.approx([0.4 * x for x in diagonal])
        assert params["Xmatrix"] == pytest.approx([0.3 * x for x in diagonal])
        assert params["Cmatrix"] == pytest.approx([0] * len(diagonal))
        assert added["frame"]["converged"]
        assert len(added["frame"]["readings"][key]["powers"]) == 2

        restored = apply([], added["frame"]["version"])
        assert restored["model"]["sha"] == model["sha"]
        assert restored["model"]["devices"] == model["devices"]
        assert restored["frame"]["readings"] == original["frame"]["readings"]
    finally:
        pool.handle("close", token)
    assert inputs() == files
