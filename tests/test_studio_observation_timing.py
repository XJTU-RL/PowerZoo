"""13Bus 同一合成负荷阶跃，在线预览与训练端的两次决策。"""

from contextlib import closing

import numpy as np
import pytest

from powerzoo.backends.opendss.factory import create
from powerzoo.backends.opendss.policy import Controller
from utils.config_pipeline import ConfigLoader
from utils.envs_tools import make_power_env


def probe(obs):
    # 确定性探针仅按第一组负荷切换电容，不需要训练权重。
    return [int(obs[-4] > 0.85), 1, 16, 16, 16, 16]


class ProbeController(Controller):
    def __init__(self, env):
        self.env = env
        self.network_sha = env.env.circuit.model_sha256
        self.central = False
        self.digest = "timing-probe"
        self.actor = lambda observations, available, deterministic: probe(observations[0])


@pytest.mark.requires_opendss
def test_two_decisions_across_load_step():
    cfg = ConfigLoader().load(experiment="configs/experiments/vvc_13bus_smoke.yaml")
    with closing(make_power_env("vvc", cfg.env_args, 0, 0)) as env:
        core = env.env
        entry, original = core.dataset.episodes[0]
        profile = original.copy()
        profile[:2, 1:4] = [[1.0] * 3, [0.7] * 3]
        profile[:2, 4:] = [0, 25]
        core.dataset.episodes[0] = entry, profile
        obs = core.reset(0)
        controller = ProbeController(env)
        controller._verify_encoding(core)
        with closing(create(policies={"happo": controller})) as box:
            box.run("events", events=[dict(start=3600, end=7200, key="Load.*", value=0.7)])
            first = box.run("controller", mode="happo")["decision"]
            action = probe(obs)
            assert first["outputs"] == action
            np.testing.assert_allclose(first["observation"][-4:], obs[-4:])
            second = box.run("step")["decision"]
            obs, _, done, _ = core.step(action)
            assert not done
            assert second["observation"][-4:] == pytest.approx([0.7] * 3 + [1 / 24])
            assert obs[-4:] == pytest.approx([1.0] * 3 + [1 / 24])
            assert not np.allclose(second["observation"][:3], obs[:3])
            assert second["outputs"][0] == 0
            assert probe(obs)[0] == 1
            core.step(probe(obs))
            assert core.get_obs()[-4:-1] == pytest.approx([0.7] * 3)
