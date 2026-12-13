"""三绕组支路与储能区间，逐项核对独立 OpenDSS 上下文。"""

from contextlib import closing
import json
from pathlib import Path
import shutil

import dss
import pytest

from studio.adapters.powerzoo import create
from studio.device_data import check_curve

ROOT = Path(__file__).resolve().parents[1]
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
