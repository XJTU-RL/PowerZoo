"""任务 C：可变负荷（24 h 曲线）→ OpenDSS 求解 → 地图接口定向验收。"""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys

import dss
import pytest

from studio.adapters.powerzoo import NETWORKS, create
from studio.backend import Sessions
from studio.device_data import DEFAULT_LOAD_CURVE, check_load_curve

ROOT = Path(__file__).resolve().parents[1]


def _case_hashes(case_name="13Bus"):
    return {
        path: sha256(path.read_bytes()).digest()
        for path in (ROOT / "node_systems" / case_name).rglob("*")
        if path.is_file()
    }


def _independent_13bus_vload_solve(tmp_path, tag, kw, kvar):
    """独立 OpenDSS 上下文对拍，验证 Load.vload1 端口 P/Q 与 Bus.675 电压。"""
    folder = Path(shutil.copytree(ROOT / "node_systems/13Bus", tmp_path / f"ref_{tag}"))
    engine = dss.DSS.NewContext()
    engine.AllowChangeDir = False
    for cmd in [
        f'compile "{folder / "network.dss"}"',
        (
            f"New Load.vload1 bus1=675.1.2.3 phases=3 conn=wye kV=4.16 "
            f"kW={kw:.12g} kvar={kvar:.12g} Model=1"
        ),
        "set mode=snapshot controlmode=off",
        "CalcVoltageBases",
        "set stepsize=3600 number=1 maxiterations=100 tolerance=1e-8",
    ]:
        engine.Text.Command = cmd
    circuit = engine.ActiveCircuit
    circuit.Solution.SolveSnap()
    assert circuit.Solution.Converged
    circuit.SetActiveElement("Load.vload1")
    p, q = circuit.ActiveCktElement.TotalPowers.reshape(-1, 2)[0].tolist()
    circuit.SetActiveBus("675")
    pu = list(circuit.ActiveBus.puVmagAngle)[::2]
    nodes = list(circuit.ActiveBus.Nodes)
    voltages = {int(n): float(v) for n, v in zip(nodes, pu) if n in (1, 2, 3)}
    losses_kw = float(circuit.Losses[0]) / 1000.0
    engine.ClearAll()
    return p, q, voltages, losses_kw


def test_13bus_variable_load_curve_opendss_and_parity(tmp_path):
    before_files = _case_hashes("13Bus")
    pool = Sessions(create, NETWORKS)
    opened = deepcopy(pool.handle("open", network="13Bus", wind=False))
    token = opened["token"]
    base_model = opened["model"]
    key = "Load.vload1"

    def apply(changes, version):
        plan = dict(base_model["plan"], changes=changes)
        return pool.handle("model", token, version, plan=plan)

    vload = dict(kind="VariableLoad", name="vload1", bus="Bus.675", phases=[1, 2, 3])
    try:
        added = apply([vload], opened["frame"]["version"])
        model = added["model"]
        frame0 = added["frame"]
        assert frame0["converged"] is True
        assert model["sha"] != base_model["sha"]
        assert key in model["devices"]
        dev = model["devices"][key]
        assert dev["device_type"] == "variable_load"
        assert dev["load_curve"] == pytest.approx(DEFAULT_LOAD_CURVE)
        assert dev["load_curve_meta"]["rule"] == "multiplier"
        assert dev["load_curve_meta"]["interval_s"] == 3600
        assert dev["load_curve_meta"]["q_mode"] == "fixed_pf"
        assert key not in model["controls"]
        assert model["parameters"][key]["load_curve"] == pytest.approx(DEFAULT_LOAD_CURVE)

        # 推进 3 步到 T + 3 h（低负荷谷值：0.38 × 60 kW / 20 kvar）
        frame = frame0
        for _ in range(3):
            frame = pool.handle("step", token, frame["version"])["frame"]
        low_frame = frame
        low_vl = low_frame["readings"][key]["variable_load"]
        assert low_vl["hour"] == 3
        assert low_vl["multiplier"] == pytest.approx(0.38)
        p_low, q_low = low_frame["readings"][key]["powers"][0]
        ref_p_low, ref_q_low, ref_v_low, ref_loss_low = _independent_13bus_vload_solve(
            tmp_path, "low", 0.38 * 60, 0.38 * 20
        )
        assert p_low == pytest.approx(ref_p_low, abs=1e-5)
        assert q_low == pytest.approx(ref_q_low, abs=1e-5)
        assert low_frame["losses"][0] == pytest.approx(ref_loss_low, abs=1e-4)
        for ph, val in ref_v_low.items():
            assert low_frame["readings"]["Bus.675"]["voltage"][ph] == pytest.approx(
                val, abs=1e-6
            )

        # 继续推进 16 步到 T + 19 h（高负荷峰值：1.70 × 60 kW / 20 kvar）
        for _ in range(16):
            frame = pool.handle("step", token, frame["version"])["frame"]
        high_frame = frame
        high_vl = high_frame["readings"][key]["variable_load"]
        assert high_vl["hour"] == 19
        assert high_vl["multiplier"] == pytest.approx(1.70)
        p_high, q_high = high_frame["readings"][key]["powers"][0]
        ref_p_high, ref_q_high, ref_v_high, ref_loss_high = (
            _independent_13bus_vload_solve(tmp_path, "high", 1.70 * 60, 1.70 * 20)
        )
        assert p_high == pytest.approx(ref_p_high, abs=1e-5)
        assert q_high == pytest.approx(ref_q_high, abs=1e-5)
        assert high_frame["losses"][0] == pytest.approx(ref_loss_high, abs=1e-4)
        assert p_high > p_low * 4
        assert q_high > q_low * 4
        assert high_frame["losses"][0] > low_frame["losses"][0]
        assert (
            high_frame["readings"]["Bus.675"]["voltage"][1]
            < low_frame["readings"]["Bus.675"]["voltage"][1]
        )

        # 修改 24 小时曲线并重读，再恢复原模型
        custom_curve = [0.5 if i < 12 else 1.5 for i in range(24)]
        edited = apply(
            [vload, dict(id=key, values={"kW": 80, "kvar": 30, "load_curve": custom_curve})],
            high_frame["version"],
        )
        assert edited["model"]["devices"][key]["load_curve"] == pytest.approx(custom_curve)
        ref_p_edit, ref_q_edit, _, _ = _independent_13bus_vload_solve(
            tmp_path, "edit", 0.5 * 80, 0.5 * 30
        )
        assert edited["frame"]["readings"][key]["powers"][0] == pytest.approx(
            [ref_p_edit, ref_q_edit], abs=1e-5
        )

        restored = apply([], edited["frame"]["version"])
        assert restored["model"]["sha"] == base_model["sha"]
        assert restored["model"]["devices"] == base_model["devices"]
        assert restored["frame"]["readings"] == opened["frame"]["readings"]
    finally:
        pool.handle("close", token)

    assert _case_hashes("13Bus") == before_files


@pytest.mark.parametrize(
    "bad_curve",
    [
        [1.0] * 23,
        [1.0] * 25,
        [-0.1] + [1.0] * 23,
        [3.5] + [1.0] * 23,
        [float("nan")] + [1.0] * 23,
        [True] + [1.0] * 23,
        ["1.0"] * 24,
        "not-a-list",
    ],
)
def test_reject_invalid_load_curves_without_pollution(bad_curve):
    with pytest.raises(ValueError):
        check_load_curve(bad_curve)

    before_files = _case_hashes("13Bus")
    pool = Sessions(create, NETWORKS)
    opened = deepcopy(pool.handle("open", network="13Bus", wind=False))
    token = opened["token"]
    base_model = opened["model"]
    active = pool.active[token][1]

    vload = dict(kind="VariableLoad", name="vload_bad", bus="Bus.675", phases=[1, 2, 3])
    try:
        plan = dict(
            base_model["plan"],
            changes=[dict(vload, values={"load_curve": bad_curve})],
        )
        with pytest.raises(ValueError):
            pool.handle("model", token, opened["frame"]["version"], plan=plan)
        assert pool.active[token][1] is active
        assert active.frame == opened["frame"]
        assert active.description() == base_model
        assert "Load.vload_bad" not in active.devices
    finally:
        pool.handle("close", token)

    assert _case_hashes("13Bus") == before_files


def test_variable_load_standalone_no_site_packages():
    check = """
import sys
from studio.device_data import DEFAULT_LOAD_CURVE, check_load_curve
check_load_curve(DEFAULT_LOAD_CURVE)
assert len(DEFAULT_LOAD_CURVE) == 24
assert not {"dss", "torch", "envs", "utils", "studio.adapters"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-S", "-c", check], cwd=ROOT, check=True)
