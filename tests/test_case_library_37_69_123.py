"""IEEE 37 线间电压口径、IEEE 123 物理与短训回归、以及 37/69/123 算例库契约测试。"""

import math
from pathlib import Path

import numpy as np
import pytest

from envs.grid_common.session import DSSSession
from envs.vvc.runtime_env import Env as VVCEnv
from envs.vvc.vvc.vvc_config import VVCConfig
from scripts.cases.vvc_case_library import load_catalog
from utils.config_pipeline import ConfigLoader

ROOT = Path(__file__).resolve().parents[1]


def _write_delta_test_feeder(folder: Path) -> Path:
    """构造最小原生 OpenDSS 三相 Delta（含人为中性点位移）电路以检验线间电压口径。"""
    dss = """Clear
New Circuit.DeltaBasisTest basekv=4.8 pu=1.00 phases=3 bus1=src.1.2.3
New Transformer.T1 phases=3 windings=2 buses=(src.1.2.3, b1.1.2.3) conns=(delta, delta) kvs=(4.8, 4.8) kvas=(1000, 1000) xhl=2
New Line.L1 phases=3 bus1=b1.1.2.3 bus2=b2.1.2.3 r1=0.1 x1=0.2 r0=0.3 x0=0.6 length=1
New Load.Ld1 phases=3 bus1=b2.1.2.3 conn=delta kv=4.8 kw=120 kvar=40 model=1
New Capacitor.Cap1 phases=3 bus1=b2.1.2.3 conn=delta kv=4.8 kvar=60
New Storage.Batt1 phases=3 bus1=b2.1.2.3 conn=delta kv=4.8 kWrated=50 kWhrated=100 %stored=50 %reserve=10 %EffCharge=95 %EffDischarge=95 DispMode=external
! 对 b1/b2 的 A 相对地加低阻接地故障以人为偏移浮地中性点，同时保持线间电压稳定
New Reactor.GndA phases=1 bus1=b1.1 bus2=b1.0 r=5 x=0
Set VoltageBases=[4.8]
CalcVoltageBases
Solve
"""
    master = folder / "network.dss"
    master.write_text(dss, encoding="utf-8")
    return master


def test_line_to_line_voltage_matches_exact_phasor_formula_and_handles_delta_shift(tmp_path):
    """验证 line_to_line_voltages 严格等于 |V_a - V_b|/(sqrt(3)*kVBase)，且 Delta 浮地偏移下不产生伪越限。"""
    _write_delta_test_feeder(tmp_path)
    session = DSSSession(tmp_path, "network.dss", step_seconds=3600)
    try:
        session.reset(seconds=0)
        session.solve()

        # 核对 b2 手工相量差公式（atol=1e-9）
        session.native.SetActiveBus("b2")
        bus = session.native.ActiveBus
        kv_base_ln = float(bus.kVBase)
        v_base_ll = kv_base_ln * math.sqrt(3.0) * 1000.0
        raw = np.asarray(bus.Voltages, dtype=float)
        nodes = list(map(int, bus.Nodes))
        phasors = {n: complex(raw[2 * i], raw[2 * i + 1]) for i, n in enumerate(nodes) if n in (1, 2, 3)}
        expected_ll = {
            12: abs(phasors[1] - phasors[2]) / v_base_ll,
            23: abs(phasors[2] - phasors[3]) / v_base_ll,
            31: abs(phasors[3] - phasors[1]) / v_base_ll,
        }
        actual_ll = session.line_to_line_voltages("b2")
        for key, exp_val in expected_ll.items():
            assert actual_ll[key] == pytest.approx(exp_val, abs=1e-9)

        # 中性点偏移导致相-地电压大幅偏离 1.0 p.u.，而线间电压仍合规于 [0.95, 1.05]
        ln_vals = list(session.phase_voltages("b2").values())
        ll_vals = list(actual_ll.values())
        assert min(ln_vals) < 0.8 or max(ln_vals) > 1.2
        assert all(0.95 <= v <= 1.05 for v in ll_vals)

        # light 与 full 读取在线间电压口径下逐键逐值一致
        st_full = session.read_state(light=False, voltage_basis="line_to_line")
        st_light = session.read_state(light=True, voltage_basis="line_to_line")
        assert st_full.voltages_pu == st_light.voltages_pu
    finally:
        session.close()


def test_vvc_env_line_to_line_basis_contract_and_schema_isolation():
    """VVCEnv(voltage_basis='line_to_line') 完整走通 reset/step 且 manifest 与 phase_to_neutral 严格隔离。"""
    cfg_ln = VVCConfig(system_name="13Bus", max_episode_steps=4, voltage_basis="phase_to_neutral")
    cfg_ll = VVCConfig(system_name="13Bus", max_episode_steps=4, voltage_basis="line_to_line")

    env_ln = VVCEnv(str(ROOT), cfg_ln)
    env_ll = VVCEnv(str(ROOT), cfg_ll)
    try:
        m_ln = env_ln.get_physics_manifest()
        m_ll = env_ll.get_physics_manifest()
        assert m_ln["voltage_basis"] == "phase_to_neutral"
        assert m_ll["voltage_basis"] == "line_to_line"
        assert m_ln["observation_schema_sha256"] != m_ll["observation_schema_sha256"]
        assert any(".ll_ab.voltage_pu" in field for field in m_ll["observation_schema"])

        action = [0 for _ in env_ll.agent_spaces]
        obs, reward, done, info = env_ll.step(action)
        assert np.isfinite(obs).all()
        assert math.isfinite(reward)
        assert info["voltage_basis"] == "line_to_line"
        assert info["dss_converged"] is True
    finally:
        env_ln.close()
        env_ll.close()

    with pytest.raises(ValueError, match="voltage_basis"):
        VVCConfig(system_name="13Bus", voltage_basis="invalid_basis")


def test_ieee123_l2_action_physics_and_thermal_audit():
    """IEEE 123 L2 物理回归：动作真实改变电压/功率/SOC，且热限审计口径诚实标注。"""
    loaded = ConfigLoader().load(experiment=ROOT / "configs/experiments/vvc_123bus_smoke.yaml")
    cfg = VVCConfig.from_env_args(loaded.env_args)
    env = VVCEnv(str(ROOT), cfg)
    try:
        assert env.cap_num == 4
        assert env.reg_num == 7
        assert env.bat_num == 4

        # 动作 A：全关电容、最低调压档、储能充电 vs 动作 B：全开电容、最高调压档、储能放电
        act_low = [0] * env.cap_num + [0] * env.reg_num + [0] * env.bat_num
        act_high = (
            [1] * env.cap_num
            + [cfg.reg_act_num - 1] * env.reg_num
            + [int(cfg.bat_act_num) - 1] * env.bat_num
        )
        env.reset(load_profile_idx=0)
        _, _, _, info_low = env.step(act_low)
        soc_low = info_low["battery_avg_soc"]

        env.reset(load_profile_idx=0)
        _, _, _, info_high = env.step(act_high)
        soc_high = info_high["battery_avg_soc"]

        assert info_low["dss_converged"] is True
        assert info_high["dss_converged"] is True
        assert info_high["voltage_max_pu"] - info_low["voltage_max_pu"] > 0.05
        assert abs(info_high["total_power_kw"] - info_low["total_power_kw"]) > 100.0
        assert soc_low > soc_high
        assert abs(info_high["active_balance_error_kw"]) < 0.5
        assert info_high["branch_stats_collected"] is True

        # 固定电容与调压器，仅改变储能充电 vs 放电：必须实实在在降低主网进口有功
        mid_reg = cfg.reg_act_num // 2
        act_bat_chg = [1] * env.cap_num + [mid_reg] * env.reg_num + [0] * env.bat_num
        act_bat_dis = (
            [1] * env.cap_num
            + [mid_reg] * env.reg_num
            + [int(cfg.bat_act_num) - 1] * env.bat_num
        )
        env.reset(load_profile_idx=0)
        _, _, _, info_chg = env.step(act_bat_chg)
        env.reset(load_profile_idx=0)
        _, _, _, info_dis = env.step(act_bat_dis)
        assert info_chg["total_power_kw"] - info_dis["total_power_kw"] > 200.0
        assert info_chg["battery_avg_soc"] > info_dis["battery_avg_soc"]
    finally:
        env.close()


def test_ieee123_l3_short_train_smoke(tmp_path):
    """IEEE 123 L3 短期 HAPPO 训练冒烟：1 回合 24 步真实更新并产出有效 checkpoint。"""
    from runners import RUNNER_REGISTRY

    loaded = ConfigLoader().load(experiment=ROOT / "configs/experiments/vvc_123bus_smoke.yaml")
    loaded.algo_args["train"]["num_env_steps"] = 24
    loaded.algo_args["train"]["episode_length"] = 24
    loaded.algo_args["train"]["n_rollout_threads"] = 1
    loaded.algo_args["train"]["log_interval"] = 1
    loaded.algo_args["train"]["save_interval"] = 1
    loaded.algo_args["train"]["eval_interval"] = 100
    loaded.algo_args["eval"]["use_eval"] = False
    loaded.algo_args["device"]["cuda"] = False
    loaded.algo_args["logger"]["log_dir"] = str(tmp_path / "results")

    runner = RUNNER_REGISTRY[loaded.main_args["algo"]](
        loaded.main_args, loaded.algo_args, loaded.env_args
    )
    try:
        runner.run()
        models_dir = Path(runner.save_dir)
        assert models_dir.exists()
        assert any(models_dir.rglob("*.pt"))
    finally:
        runner.close()


def test_cases_yaml_honest_capability_contract():
    """核对 scenarios/vvc/cases.yaml 中 IEEE 123 / 37 / Baran-Wu 69 的能力分层与边界字段。"""
    cases = load_catalog()["cases"]

    c123 = cases["ieee123"]
    assert c123["voltage_basis"] == "phase_to_neutral"
    assert c123["thermal_limit_audit"]["sourced_limits_available"] is False
    assert c123["thermal_limit_audit"]["unverified_line_count"] == 126
    assert c123["validation_levels"]["L4_heldout_eval"] == "unverified"

    c37 = cases["ieee37"]
    assert c37["voltage_basis"] == "line_to_line"
    assert c37["platform_support"]["voltage_basis_flag"] == "env.voltage_basis=line_to_line"
    assert c37["platform_support"]["assets_bundled"] is False

    c69 = cases["baran-wu69"]
    assert c69["voltage_basis"] == "phase_to_neutral"
    assert c69["platform_support"]["assets_bundled"] is False
    assert c69["platform_support"]["dynamic_scenario_ready"] is False
    assert c69["validation_levels"]["L4_heldout_eval"] == "unverified"
