"""活动环境入口的真实构造与转移；替换猜测类名和空实例化断言。"""

import numpy as np
import pytest
from utils.config_pipeline import ConfigLoader
from utils.environment_registry import ENVIRONMENTS
from utils.envs_tools import make_power_env


def test_package_registry_is_the_single_spec_mapping():
    from envs import ENV_REGISTRY

    assert ENV_REGISTRY is ENVIRONMENTS
    assert set(ENV_REGISTRY) == {
        "vvc",
        "der_vvc",
        "dsr",
        "district_dispatch",
        "lfc",
        "cbess",
    }


@pytest.mark.parametrize(
    "case", ["vvc", "der_vvc", "dsr", "dsr_13bus", "district_dispatch"]
)
def test_actual_synchronous_environment_reset_and_native_transition(case):
    cfg = ConfigLoader().load("happo", case)
    env = make_power_env(case, cfg.env_args, 0, 0)
    try:
        obs, state, available = env.reset()
        assert np.isfinite(obs).all() and np.isfinite(state).all()
        assert len(obs) == env.n_agents
        actions = []
        for i, space in enumerate(env.action_space):
            if space.__class__.__name__ == "Discrete":
                actions.append(
                    int(np.flatnonzero(available[i])[0]) if available is not None else 0
                )
            else:
                actions.append(np.zeros(space.shape))
        start = env.env.circuit.time_s
        result = env.step(actions)
        assert np.isfinite(result[0]).all() and np.isfinite(result[2]).all()
        assert np.allclose(result[2], result[2][0])
        assert env.env.circuit.time_s == pytest.approx(
            start + env.env.config.data.step_seconds
        )
    finally:
        env.close()
