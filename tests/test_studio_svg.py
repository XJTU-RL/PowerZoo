"""Studio SVG（静止无功发生器）端到端建模、OpenDSS 实测无功与限幅验证。"""

from contextlib import closing
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import shutil

import dss
import pytest

from studio.adapters.powerzoo import NETWORKS, create
from studio.backend import Sessions
from studio.device_data import check_svg_limits

ROOT = Path(__file__).resolve().parents[1]


def _folder_digest(folder):
    return {
        path: sha256(path.read_bytes()).digest()
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def _native_reference_13bus(tmp_path, q_kvar):
    """独立 OpenDSS 上下文对拍，核对 13Bus 母线 675 上 SVG 的实测端口功率与电压。"""
    folder = Path(shutil.copytree(ROOT / "node_systems/13Bus", tmp_path / f"ref_{q_kvar}"))
    engine = dss.DSS.NewContext()
    engine.AllowChangeDir = False
    for cmd in [
        f'compile "{folder / "network.dss"}"',
        "New Generator.var1 bus1=675.1.2.3 phases=3 conn=wye kV=4.16 "
        f"kW=0 kvar={q_kvar:.12g} model=1 vminpu=0.01 vmaxpu=2 "
        "kVA=100 maxkvar=100 minkvar=-80 status=fixed",
        "set mode=snapshot controlmode=off",
        "CalcVoltageBases",
        "set stepsize=3600 number=1 maxiterations=100 tolerance=1e-8",
    ]:
        engine.Text.Command = cmd
    engine.ActiveCircuit.Solution.SolveSnap()
    assert engine.ActiveCircuit.Solution.Converged
    engine.ActiveCircuit.SetActiveElement("Generator.var1")
    p_in, q_in = engine.ActiveCircuit.ActiveCktElement.TotalPowers[:2]
    engine.ActiveCircuit.SetActiveBus("675")
    v_a = float(engine.ActiveCircuit.ActiveBus.puVmagAngle[0])
    engine.ClearAll()
    return (float(p_in), float(q_in)), v_a


@pytest.mark.parametrize(
    "args",
    [
        (0, 50, -50),
        (-10, 50, -50),
        (100, 0, -50),
        (100, 50, 0),
        (100, 120, -50),
        (100, 50, -120),
        (True, 50, -50),
        (100, float("nan"), -50),
        (100, 50, float("-inf")),
    ],
)
def test_check_svg_limits_rejects_invalid(args):
    with pytest.raises(ValueError):
        check_svg_limits(*args)


def test_13bus_svg_transaction_bidirectional_clamping_and_rollback(tmp_path):
    """临时实例新增 SVG -> OpenDSS 求解 -> 正/负/零 Q 与相电流限幅 -> 撤回恢复原状。"""
    source_dir = ROOT / "node_systems/13Bus"
    before_files = _folder_digest(source_dir)

    pool = Sessions(create, NETWORKS)
    original = deepcopy(pool.handle("open", network="13Bus", wind=False))
    token = original["token"]
    model = original["model"]
    v0_675 = original["frame"]["readings"]["Bus.675"]["voltage"]
    key = "Generator.var1"
    svg_change = dict(
        kind="SVG",
        name="var1",
        bus="Bus.675",
        phases=[1, 2, 3],
        values={"kVA": 100, "maxkvar": 100, "minkvar": -80},
    )

    def apply(changes, version):
        plan = dict(model["plan"], changes=changes)
        return pool.handle("model", token, version, plan=plan)

    version = original["frame"]["version"]
    try:
        active = pool.active[token][1]
        for bad in [
            dict(name="var\nclear"),
            dict(name="675"),
            dict(name="SVG1"),
            dict(bus="Bus.missing"),
            dict(bus="Bus.611", phases=[1]),
            dict(phases=[1, 2]),
            dict(phases=[True]),
            dict(values={"kW": 10}),
            dict(values={"Model": 7}),
            dict(values={"kvar": 20}),
            dict(values={"Like": "x"}),
            dict(values={"kVA": float("nan")}),
            dict(values={"kVA": True}),
            dict(values={"maxkvar": 0}),
            dict(values={"minkvar": 0}),
            dict(values={"kVA": 100, "maxkvar": 120, "minkvar": -80}),
            dict(values={"kVA": 100, "maxkvar": 80, "minkvar": -120}),
        ]:
            with pytest.raises(ValueError):
                apply([dict(svg_change, **bad)], version)
            assert pool.active[token][1] is active
            assert active.frame == original["frame"]
            assert key not in active.devices

        # 1) 新增 SVG：统一 device_type="svg"，零无功初态与基线一致
        added = apply([svg_change], version)
        m = added["model"]
        assert m["sha"] != model["sha"]
        assert m["devices"].keys() == model["devices"].keys() | {key}
        dev = m["devices"][key]
        assert dev["kind"] == "Generator"
        assert dev["device_type"] == "svg"
        assert dev["parents"] == ["Bus.675"]
        assert dev["nodes"] == [1, 2, 3, 0]
        assert dev["kva"] == pytest.approx(100)
        assert dev["kvar_max"] == pytest.approx(100)
        assert dev["kvar_max_abs"] == pytest.approx(80)
        assert m["parameters"][key] == dict(kVA=100.0, maxkvar=100.0, minkvar=-80.0)
        assert m["controls"][key]["min"] == pytest.approx(-80)
        assert m["controls"][key]["max"] == pytest.approx(100)
        assert m["controls"][key]["initial"] == 0

        f0 = added["frame"]
        assert f0["converged"]
        p0, q0 = f0["readings"][key]["powers"][0]
        assert abs(p0) < 1e-4 and abs(q0) < 1e-4
        assert f0["readings"]["Bus.675"]["voltage"][1] == pytest.approx(
            v0_675[1], abs=1e-6
        )

        # 2) 正无功（发出/注入 +60 kvar）：端口 1 流入 Q 为负，母线电压抬升，与独立 OpenDSS 对拍
        f_pos = pool.handle("preview", token, f0["version"], key=key, value=60)["frame"]
        p_in, q_in = f_pos["readings"][key]["powers"][0]
        ref_pq, ref_va = _native_reference_13bus(tmp_path, 60.0)
        assert (p_in, q_in) == pytest.approx(ref_pq, abs=1e-4)
        assert abs(p_in) < 1e-4
        assert -q_in == pytest.approx(60.0, abs=1e-3)
        assert f_pos["trace"][key]["requested"] == {"kvar": 60}
        assert f_pos["trace"][key]["applied"] == {"kvar": pytest.approx(60.0)}
        assert f_pos["trace"][key]["measured"]["kvar"] == pytest.approx(-q_in, abs=1e-6)
        assert f_pos["readings"]["Bus.675"]["voltage"][1] == pytest.approx(
            ref_va, abs=1e-6
        )
        assert f_pos["readings"]["Bus.675"]["voltage"][1] > v0_675[1] + 1e-3

        # 3) 负无功（吸收 -60 kvar）：端口 1 流入 Q 为正，母线电压下降，与独立 OpenDSS 对拍
        f_neg = pool.handle("preview", token, f_pos["version"], key=key, value=-60)[
            "frame"
        ]
        p_in, q_in = f_neg["readings"][key]["powers"][0]
        ref_pq, ref_va = _native_reference_13bus(tmp_path, -60.0)
        assert (p_in, q_in) == pytest.approx(ref_pq, abs=1e-4)
        assert abs(p_in) < 1e-4
        assert -q_in == pytest.approx(-60.0, abs=1e-3)
        assert f_neg["trace"][key]["measured"]["kvar"] == pytest.approx(-q_in, abs=1e-6)
        assert f_neg["readings"]["Bus.675"]["voltage"][1] == pytest.approx(
            ref_va, abs=1e-6
        )
        assert f_neg["readings"]["Bus.675"]["voltage"][1] < v0_675[1] - 1e-3

        # 4) 越界输入拒绝 + 额定相电流物理限幅（请求 100 kvar，因低电压实测 < 100 kvar）
        for out_of_range in (101, -81, float("nan"), True):
            with pytest.raises(ValueError):
                pool.handle("preview", token, f_neg["version"], key=key, value=out_of_range)

        f_lim = pool.handle("preview", token, f_neg["version"], key=key, value=100)[
            "frame"
        ]
        p_in, q_in = f_lim["readings"][key]["powers"][0]
        tr = f_lim["trace"][key]
        assert abs(p_in) < 1e-4
        assert tr["requested"]["kvar"] == 100
        assert 0 < tr["applied"]["kvar"] < 99
        assert tr["measured"]["kvar"] == pytest.approx(-q_in, abs=1e-6)
        assert tr["measured"]["kvar"] == pytest.approx(tr["applied"]["kvar"], abs=1e-3)
        assert tr["limit_reason"] == "SVG 额定相电流限幅"
        phase_currents = f_lim["readings"][key]["currents_a"][:3]
        assert max(phase_currents) <= dev["rated_current_a"] * (1 + 2e-6)

        # 5) 区间推进、撤销与复位
        f_step = pool.handle("step", token, f_lim["version"])["frame"]
        assert f_step["interval"][key]["measured"]["kvar"] == pytest.approx(
            tr["measured"]["kvar"], abs=1e-3
        )
        assert f_step["interval"][key]["limit_reason"] == "SVG 额定相电流限幅"
        f_undo = pool.handle("undo", token, f_step["version"])["frame"]
        assert f_undo["seconds"] == 0
        f_reset = pool.handle("reset", token, f_undo["version"])["frame"]
        assert abs(f_reset["readings"][key]["powers"][0][1]) < 1e-4

        # 6) 建模再编辑：缩小 kVA 须与上下限联合修改
        with pytest.raises(ValueError):
            apply(
                [svg_change, dict(id=key, values={"kVA": 50})],
                f_reset["version"],
            )
        edited = apply(
            [svg_change, dict(id=key, values={"kVA": 60, "maxkvar": 60, "minkvar": -50})],
            f_reset["version"],
        )
        assert edited["model"]["controls"][key]["max"] == pytest.approx(60)
        assert edited["model"]["controls"][key]["min"] == pytest.approx(-50)

        # 7) 回滚：清空建模修改后与原始模型完全一致
        restored = apply([], edited["frame"]["version"])
        assert restored["model"]["sha"] == model["sha"]
        assert restored["model"]["devices"] == model["devices"]
        assert restored["frame"]["readings"] == original["frame"]["readings"]
    finally:
        pool.handle("close", token)

    assert _folder_digest(source_dir) == before_files


def test_svg_single_phase_and_capacity_clamping():
    """单相母线 611.3 接入 SVG；验证会话层越限裁剪与正负无功电压响应。"""
    with closing(create(network="13Bus")) as base:
        v0 = base.frame["readings"]["Bus.611"]["voltage"][3]
        plan = dict(
            base.plan,
            changes=[
                dict(
                    kind="SVG",
                    name="var_c",
                    bus="Bus.611",
                    phases=[3],
                    values={"kVA": 50, "maxkvar": 40, "minkvar": -35},
                )
            ],
        )
    with closing(create(network="13Bus", plan=plan)) as box:
        key = "Generator.var_c"
        assert box.devices[key]["device_type"] == "svg"
        assert box.devices[key]["phases"] == 1
        assert box.devices[key]["nodes"] == [3, 0]

        f_pos = box.run("preview", key=key, value=30)
        assert -f_pos["readings"][key]["powers"][0][1] == pytest.approx(30.0, abs=1e-3)
        assert f_pos["readings"]["Bus.611"]["voltage"][3] > v0 + 1e-3

        f_neg = box.run("preview", key=key, value=-30)
        assert -f_neg["readings"][key]["powers"][0][1] == pytest.approx(-30.0, abs=1e-3)
        assert f_neg["readings"]["Bus.611"]["voltage"][3] < v0 - 1e-3

        # 直接在原生会话层验证超容量请求的双向裁剪
        box.session.reset(0)
        tr_over = box.session.apply({key: {"kvar": 150.0}})
        box.session.solve()
        assert tr_over[key]["applied"]["kvar"] <= 40.0 + 1e-6
        assert -box.session.powers(key)[1] == pytest.approx(
            tr_over[key]["applied"]["kvar"], abs=1e-3
        )

        box.session.reset(0)
        tr_under = box.session.apply({key: {"kvar": -150.0}})
        box.session.solve()
        assert tr_under[key]["applied"]["kvar"] == pytest.approx(-35.0, abs=1e-6)
        assert -box.session.powers(key)[1] == pytest.approx(-35.0, abs=1e-3)


def test_svg_coexists_with_wind_and_never_misclassifies_generator():
    """风电模式与 SVG 共存时，普通风机不带 device_type='svg'；同名 wind 的 SVG 不被误判为风机。"""
    with closing(create(network="13Bus", wind=True)) as base:
        plan = dict(
            base.plan,
            changes=[dict(kind="SVG", name="var1", bus="Bus.675", phases=[1, 2, 3])],
        )
    with closing(create(network="13Bus", wind=True, plan=plan)) as box:
        assert "device_type" not in box.devices["Generator.wind"]
        assert box.devices["Generator.var1"]["device_type"] == "svg"
        assert box.description()["wind"] is True
        f = box.run("preview", key="Generator.var1", value=-40)
        assert -f["readings"]["Generator.var1"]["powers"][0][1] == pytest.approx(
            -40.0, abs=1e-3
        )

    # 无风电基线下新增名为 wind 的 SVG，不应误识别为示例风机
    with closing(create(network="13Bus", wind=False)) as base:
        plan = dict(
            base.plan,
            changes=[dict(kind="SVG", name="wind", bus="Bus.675", phases=[1, 2, 3])],
        )
    with closing(create(network="13Bus", wind=False, plan=plan)) as box:
        assert box.devices["Generator.wind"]["device_type"] == "svg"
        assert box.description()["wind"] is False
        assert box.specs["Generator.wind"]["min"] == pytest.approx(-100)
        f = box.run("preview", key="Generator.wind", value=50)
        assert -f["readings"]["Generator.wind"]["powers"][0][1] == pytest.approx(
            50.0, abs=1e-3
        )
