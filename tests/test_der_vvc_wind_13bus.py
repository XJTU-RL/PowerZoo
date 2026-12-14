"""DerVVC（原 SmartGrid）IEEE 13 节点即插即用风机（pq 控制）端到端验收测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from utils.config_pipeline import ConfigLoader
from utils.envs_tools import make_power_env
from utils.train_cli import main as train_cli_main

ROOT = Path(__file__).resolve().parents[1]


def test_der_vvc_13bus_wind_smoke_passes_train_validate_config():
    cfg = train_cli_main(
        [
            "--config",
            str(ROOT / "configs/experiments/der_vvc_13bus_wind_smoke.yaml"),
            "--validate-config",
        ]
    )
    assert cfg.main_args["env"] == "der_vvc"
    assert cfg.env_args["system_name"] == "13Bus"
    assert cfg.env_args["components"][0]["id"] == "wtg_680"


def test_der_vvc_13bus_wind_pq_action_changes_real_voltage_and_power():
    loaded = ConfigLoader().load(
        experiment=ROOT / "configs/experiments/der_vvc_13bus_wind_smoke.yaml"
    )
    env = make_power_env("der_vvc_13bus_wind", loaded.env_args, rank=0, seed=0)
    try:
        core = env.env
        manifest = env.get_physics_manifest()
        assert manifest["action_schema"][-1]["element"] == "Component.wtg_680"
        assert manifest["action_schema"][-1]["component_type"] == "wind_turbine"
        assert manifest["action_schema"][-1]["dss_element"] == "Generator.wtg_680"
        assert env.action_space[-1].shape == (2,)

        # 动作对比：同一时间步下，高出力+发无功 vs 满削减+吸无功，真实改变 680 节点电压与出力
        def _zero_base_actions():
            acts = []
            for space in env.action_space[:-1]:
                if hasattr(space, "n"):
                    acts.append(0)
                else:
                    acts.append(np.zeros(space.shape, dtype=np.float32))
            return acts

        obs, state, _ = env.reset(load_profile_idx=0)
        assert np.isfinite(obs).all() and np.isfinite(state).all()
        _, _, _, _, infos_boost, _ = env.step(
            _zero_base_actions() + [np.array([1.0, 1.0], dtype=np.float32)]
        )
        v_boost = float(np.mean(core.obs["bus_voltages"]["680"]))
        p_boost = infos_boost[0]["wind_output_kw"]

        env.reset(load_profile_idx=0)
        _, _, _, _, infos_curtail, _ = env.step(
            _zero_base_actions() + [np.array([-1.0, -1.0], dtype=np.float32)]
        )
        v_curtail = float(np.mean(core.obs["bus_voltages"]["680"]))
        p_curtail = infos_curtail[0]["wind_output_kw"]

        assert p_boost > p_curtail + 10.0
        assert v_boost > v_curtail + 1e-3
    finally:
        env.close()


def test_der_vvc_13bus_wind_supports_local_ctde_observation():
    loaded = ConfigLoader().load(
        experiment=ROOT / "configs/experiments/der_vvc_13bus_wind_smoke.yaml",
        values={"env": {"observation_mode": "local"}},
    )
    env = make_power_env("der_vvc_13bus_wind", loaded.env_args, rank=0, seed=0)
    try:
        obs, state, _ = env.reset(load_profile_idx=0)
        assert len(obs) == env.n_agents
        assert obs[0].shape == (24,)
        assert obs[-1].shape == (24,)
        assert np.isfinite(obs).all() and np.isfinite(state).all()
    finally:
        env.close()


def test_wind_component_plugs_into_vvc_scene_without_code_changes():
    """验证独立风机组件在经典 VVC 场景中同样可直接配置即插即用。"""
    loaded = ConfigLoader().load(
        "happo",
        "vvc",
        values={
            "env": {
                "components": [
                    {
                        "id": "wtg_680",
                        "type": "wind_turbine",
                        "attach": {"bus": "680", "kv": 4.16, "phases": 3},
                        "control_mode": "fixed",
                        "params": {"rated_kw": 300.0, "rated_kva": 330.0},
                        "exogenous": {"kind": "synthetic", "mean_ms": 9.0, "seed": 7},
                    }
                ]
            }
        },
    )
    env = make_power_env("vvc", loaded.env_args, rank=0, seed=0)
    try:
        # control_mode=fixed 时作为背景电源运行，不改变原有可控设备智能体数
        assert "wtg_680" in env.env.circuit.components
        obs, _, _ = env.reset(load_profile_idx=0)
        assert np.isfinite(obs).all()
        acts = [
            0 if hasattr(s, "n") else np.zeros(s.shape, dtype=np.float32)
            for s in env.action_space
        ]
        _, _, _, _, infos, _ = env.step(acts)
        assert infos[0]["wind_output_kw"] > 0.0
    finally:
        env.close()
