"""独立风机组件接入 DSSSession 的电气端口契约与跨场景即插即用测试。"""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from envs.grid_common.session import DSSSession

ROOT = Path(__file__).resolve().parents[1]


def _make_13bus_wind_spec(*, wind_speed: float = 9.0, control_mode: str = "rl"):
    return {
        "id": "wtg_680",
        "type": "wind_turbine",
        "attach": {"bus": "680", "kv": 4.16, "phases": 3, "conn": "wye"},
        "control_mode": control_mode,
        "action_mode": "pq",
        "params": {
            "rated_kw": 500.0,
            "rated_kva": 550.0,
            "cut_in_ms": 3.0,
            "rated_ms": 11.4,
            "cut_out_ms": 25.0,
        },
        "exogenous": {"kind": "scenario"},
    }


def test_dynamic_attach_on_13bus_and_kw_before_kvar_contract():
    """不修改 13Bus/network.dss，动态挂载风机并验证先 kW 后 kvar 与零有功无功方向。"""
    session = DSSSession(
        ROOT / "node_systems/13Bus",
        "network.dss",
        step_seconds=60,
        components=[_make_13bus_wind_spec()],
    )
    try:
        assert "wtg_680" in session.components
        wtg = session.components["wtg_680"]
        assert wtg.dss_element == "Generator.wtg_680"
        assert wtg.bus == "680"
        assert "generator.wtg_680" in session._connections

        # 1. 零有功发/吸无功方向校验（切入以下风速 P=0）
        session.begin_interval(0)
        session.step_components_exogenous(0.0, 0, {"wind_speed_ms": 1.0})
        assert wtg.available_kw == 0.0

        # 正无功（发出，抬升电压）
        req_cap, _ = wtg.compute_request([1.0, 0.5])
        assert req_cap["kw"] == 0.0 and math.isclose(req_cap["kvar"], 275.0)
        session.apply({"Component.wtg_680": req_cap})
        session.solve()
        p_cap, q_cap = session.powers("Generator.wtg_680")
        v_cap = sum(session.phase_voltages("680").values()) / 3.0
        # OpenDSS 端口功率正值流入元件，发出功率为负值
        assert math.isclose(-p_cap, 0.0, abs_tol=1e-2)
        assert math.isclose(-q_cap, 275.0, rel_tol=1e-2)

        # 负无功（吸收，压低电压）
        req_ind, _ = wtg.compute_request([1.0, -0.5])
        session.apply({"Component.wtg_680": req_ind})
        session.solve()
        p_ind, q_ind = session.powers("Generator.wtg_680")
        v_ind = sum(session.phase_voltages("680").values()) / 3.0
        assert math.isclose(-p_ind, 0.0, abs_tol=1e-2)
        assert math.isclose(-q_ind, -275.0, rel_tol=1e-2)
        assert v_cap > v_ind + 1e-3

        # 2. 有功+无功联合写入：验证修改 kW 时不会被 PF 联动覆写 kvar
        session.step_components_exogenous(0.0, 0, {"wind_speed_ms": 14.0})
        assert math.isclose(wtg.available_kw, 500.0)
        session.apply({"Generator.wtg_680": {"kw": 400.0, "kvar": -150.0}})
        session.solve()
        p_pq, q_pq = session.powers("Generator.wtg_680")
        assert math.isclose(-p_pq, 400.0, rel_tol=1e-2)
        assert math.isclose(-q_pq, -150.0, rel_tol=1e-2)
        session.finish_interval()

        # 3. reset 后元件状态与缓存命中保持一致
        session.reset(episode_seed=9)
        assert wtg.applied_kw == 0.0 and wtg.applied_kvar == 0.0
        assert session.native.SetActiveElement("Generator.wtg_680") >= 0
    finally:
        session.close()


def test_same_wind_component_is_plug_and_play_on_34bus():
    """同一套风机组件仅换 bus/kv 即可直接插拔至 34Bus 节点系统。"""
    spec_34 = {
        "id": "wtg_814",
        "type": "wind_turbine",
        "attach": {"bus": "814", "kv": 24.9, "phases": 3, "conn": "wye"},
        "control_mode": "rl",
        "action_mode": "pq",
        "params": {"rated_kw": 300.0, "rated_kva": 330.0},
        "exogenous": {"kind": "synthetic", "mean_ms": 10.0, "seed": 42},
    }
    session = DSSSession(
        ROOT / "node_systems/34Bus",
        "network.dss",
        step_seconds=60,
        components=[spec_34],
    )
    try:
        wtg = session.components["wtg_814"]
        session.begin_interval(0)
        session.step_components_exogenous(0.0, 0)
        req, _ = wtg.compute_request([1.0, 0.0])
        session.apply({"Component.wtg_814": req})
        session.solve()
        p_out, _ = session.powers("Generator.wtg_814")
        assert math.isclose(-p_out, req["kw"], rel_tol=1e-2, abs_tol=0.5)
        session.finish_interval()
    finally:
        session.close()
