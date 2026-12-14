"""通用 GridCommonParallelAdapter 多环境物理对拍与四大科研 Wrapper 原语回归测试。"""

from contextlib import closing
import numpy as np
import pytest

from envs.grid_common.parallel_adapter import GridCommonParallelAdapter
from envs.grid_common.wrappers import (
    ActionMaskWrapper,
    CustomRewardWrapper,
    LocalGraphObservationWrapper,
    TelemetryDelayWrapper,
)
from utils.config_pipeline import ConfigLoader
from utils.envs_tools import make_power_env
from utils.training_setup import prepare_run


def _mid_action(space):
    if space.__class__.__name__ == "Discrete":
        return int(space.n // 2)
    return np.zeros(space.shape, dtype=np.float32)


@pytest.mark.parametrize(
    "experiment",
    [
        "configs/experiments/vvc_13bus_smoke.yaml",
        "configs/experiments/der_vvc_synthetic_smoke.yaml",
        "configs/experiments/dsr_small_smoke.yaml",
        "configs/experiments/district_dispatch_smoke.yaml",
    ],
)
def test_parallel_adapter_matches_native_physics_across_four_env_families(experiment):
    """通用 Parallel 适配器在 VVC / DerVVC / DSR / DistrictDispatch 与原生入口物理零偏差。"""
    loaded = ConfigLoader().load(
        experiment=experiment,
        values={"env": {"max_episode_steps": 3}},
    )
    prepare_run(loaded)
    env_name = loaded.main_args["env"]

    native = make_power_env(env_name, loaded.env_args, rank=0, seed=5)
    wrapped_inner = make_power_env(env_name, loaded.env_args, rank=0, seed=5)
    adapter = GridCommonParallelAdapter(wrapped_inner)

    with closing(native), closing(adapter):
        native.seed(5)
        native.reset()
        obs_dict, info_dict = adapter.reset(seed=5)
        assert set(obs_dict) == set(adapter.possible_agents)
        assert len(adapter.agents) == len(native.action_space)

        for _ in range(3):
            raw_actions = [_mid_action(sp) for sp in native.action_space]
            native_frame = [
                [a] if sp.__class__.__name__ == "Discrete" else a
                for a, sp in zip(raw_actions, native.action_space)
            ]
            _, _, n_rew, n_done, _, _ = native.step(native_frame)
            p_actions = dict(reversed(list(zip(adapter.possible_agents, raw_actions))))
            _, p_rew, p_term, p_trunc, _ = adapter.step(p_actions)

            for idx, agent in enumerate(adapter.possible_agents):
                assert p_rew[agent] == pytest.approx(
                    float(np.asarray(n_rew[idx]).ravel()[0]), abs=1e-6
                )
            # 核对底层 OpenDSS 节点电压完全一致
            n_core = getattr(native, "env", native)
            p_core = getattr(wrapped_inner, "env", wrapped_inner)
            if hasattr(n_core, "circuit") and hasattr(p_core, "circuit"):
                nv = np.asarray(n_core.circuit.native.AllBusVmagPu, dtype=float)
                pv = np.asarray(p_core.circuit.native.AllBusVmagPu, dtype=float)
                assert np.allclose(nv, pv, atol=1e-7, rtol=0.0)
            if bool(np.asarray(n_done).all()):
                assert not adapter.agents
                assert all(p_term.values()) or all(p_trunc.values())
                break


def test_telemetry_delay_wrapper_is_strictly_causal_and_rejects_negative():
    loaded = ConfigLoader().load(
        experiment="configs/experiments/vvc_13bus_smoke.yaml",
        values={"env": {"max_episode_steps": 4}},
    )
    prepare_run(loaded)
    base = make_power_env("vvc", loaded.env_args, rank=0, seed=0)
    with closing(base):
        with pytest.raises(ValueError, match="非负整数"):
            TelemetryDelayWrapper(base, delay_steps=-1)

        delayed = TelemetryDelayWrapper(base, delay_steps=2)
        obs0, _, _ = delayed.reset()
        low = [[0] for _ in delayed.action_space]
        high = [[sp.n - 1] for sp in delayed.action_space]

        obs1, _, _, _, info1, _ = delayed.step(low)
        obs2, _, _, _, info2, _ = delayed.step(high)
        obs3, _, _, _, info3, _ = delayed.step(low)

        # delay=2：step 1 与 step 2 必须仍返回 reset 时的 obs0，不能提前泄露 step 1 观测
        assert np.allclose(obs1[0], obs0[0])
        assert np.allclose(obs2[0], obs0[0])
        assert not np.allclose(obs3[0], obs0[0])
        assert info1[0]["delayed_observation_age"] == 1
        assert info2[0]["delayed_observation_age"] == 2
        assert info3[0]["telemetry_delay_steps"] == 2


def test_local_graph_action_mask_and_custom_reward_wrappers_compose_cleanly():
    loaded = ConfigLoader().load(
        experiment="configs/experiments/vvc_13bus_smoke.yaml",
        values={"env": {"max_episode_steps": 4}},
    )
    prepare_run(loaded)
    base = make_power_env("vvc", loaded.env_args, rank=0, seed=0)

    def _forbid_cap0_on(env, base_masks):
        masks = []
        for idx, sp in enumerate(env.action_space):
            m = np.ones(sp.n, dtype=np.float32)
            if idx == 0:
                m[1] = 0.0  # 禁止第 0 台电容取动作 1
            masks.append(m)
        return masks

    def _custom_reward(obs, actions, native_rewards, infos, env):
        return float(np.asarray(native_rewards).ravel()[0]) - 0.5

    wrapped = CustomRewardWrapper(
        LocalGraphObservationWrapper(
            ActionMaskWrapper(base, mask_fn=_forbid_cap0_on, strict=True),
            append_summary=True,
        ),
        reward_fn=_custom_reward,
    )
    with closing(wrapped):
        base_dim = base.observation_space[0].shape[0]
        assert wrapped.observation_space[0].shape[0] == base_dim + 4

        obs, _, avail = wrapped.reset()
        assert len(obs[0]) == base_dim + 4
        assert avail[0][1] == 0.0 and avail[0][0] == 1.0

        # 负例：提交被禁止动作 1 必须被拦截
        illegal = [[1] if i == 0 else [0] for i in range(len(wrapped.action_space))]
        with pytest.raises(ValueError, match="被掩码禁止"):
            wrapped.step(illegal)

        # 合法动作执行
        legal = [[0] for _ in wrapped.action_space]
        next_obs, _, shaped_rew, _, infos, _ = wrapped.step(legal)
        assert len(next_obs[0]) == base_dim + 4
        assert infos[0]["local_graph"]["phase_nodes"] > 0
        assert infos[0]["local_graph"]["num_buses"] > 0
        assert float(np.asarray(shaped_rew).ravel()[0]) == pytest.approx(
            infos[0]["native_reward"] - 0.5, abs=1e-5
        )


def test_action_mask_wrapper_rejects_all_zero_mask():
    loaded = ConfigLoader().load(
        experiment="configs/experiments/vvc_13bus_smoke.yaml",
        values={"env": {"max_episode_steps": 2}},
    )
    prepare_run(loaded)
    base = make_power_env("vvc", loaded.env_args, rank=0, seed=0)
    with closing(base):
        bad = ActionMaskWrapper(
            base,
            mask_fn=lambda env, _: [np.zeros(sp.n, dtype=np.float32) for sp in env.action_space],
        )
        with pytest.raises(ValueError, match="全零"):
            bad.reset()
