"""外部科研算法/策略插件注册 API 端到端与负例回归测试。"""

import json
from pathlib import Path
import sys

import pytest

from runners import RUNNER_REGISTRY
from utils.config_pipeline import ConfigLoader
from utils.config_validation import ConfigError
from utils.plugin_registry import (
    list_registered_plugins,
    load_plugin_module,
    register_algorithm,
    unregister_algorithm,
)
from utils.train_cli import main as train_cli_main


def test_external_plugin_registers_runs_via_train_cli_and_unregisters_cleanly(
    tmp_path, monkeypatch
):
    """独立外部模块注册自定义算法，经 train_cli 完成配置校验、真实 IEEE13 短跑并保存结果。"""
    plugin_file = tmp_path / "ext_study_plugin.py"
    marker_file = tmp_path / "plugin_run_result.json"
    plugin_file.write_text(
        """
import json
from pathlib import Path
from utils.envs_tools import make_power_env
from utils.plugin_registry import register_algorithm


DEFAULT_CFG = {
    "seed": {"seed_specify": True, "seed": 0},
    "device": {"cuda": False, "cuda_deterministic": True, "torch_threads": 1},
    "train": {"n_rollout_threads": 1, "num_env_steps": 2, "episode_length": 2},
    "eval": {"use_eval": False},
    "render": {"use_render": False},
    "model": {"hidden_sizes": [16, 16]},
    "algo": {"policy_mode": "zero_action"},
    "logger": {"log_dir": "./results"},
}


class CustomStudyRunner:
    def __init__(self, args, algo_args, env_args):
        self.args = args
        self.algo_args = algo_args
        self.env_args = env_args
        self.envs = make_power_env(args["env"], env_args, rank=0, seed=0)

    def run(self):
        obs, _, _ = self.envs.reset()
        actions = [[0] for _ in self.envs.action_space]
        _, _, rew, _, infos, _ = self.envs.step(actions)
        out = Path(self.algo_args["logger"]["log_dir"]) / "plugin_run_result.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "algo": self.args["algo"],
                    "converged": bool(infos[0]["dss_converged"]),
                    "reward": float(rew[0][0]),
                }
            ),
            encoding="utf-8",
        )

    def close(self):
        self.envs.close()


def register_plugins():
    register_algorithm(
        "ext_study_zero",
        runner_cls=CustomStudyRunner,
        default_config=DEFAULT_CFG,
        description="External study test plugin",
    )
""",
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        # 1) 先通过 --plugin + --validate-config 走公共配置校验
        cfg = train_cli_main(
            [
                "--plugin",
                "ext_study_plugin",
                "--algo",
                "ext_study_zero",
                "--env",
                "vvc",
                "--system",
                "13Bus",
                "--set",
                "env.max_episode_steps=2",
                "--validate-config",
            ]
        )
        assert cfg.main_args["algo"] == "ext_study_zero"
        assert "ext_study_zero" in list_registered_plugins()

        # 2) 再走完整执行路径（不重复注册）
        train_cli_main(
            [
                "--algo",
                "ext_study_zero",
                "--env",
                "vvc",
                "--system",
                "13Bus",
                "--set",
                "env.max_episode_steps=2",
                "--set",
                f"logger.log_dir={tmp_path.as_posix()}",
            ]
        )
        assert marker_file.is_file()
        payload = json.loads(marker_file.read_text(encoding="utf-8"))
        assert payload["algo"] == "ext_study_zero"
        assert payload["converged"] is True
    finally:
        if "ext_study_zero" in list_registered_plugins():
            unregister_algorithm("ext_study_zero")
        sys.modules.pop("ext_study_plugin", None)

    assert "ext_study_zero" not in RUNNER_REGISTRY
    assert "ext_study_zero" not in list_registered_plugins()


def test_plugin_registry_rejects_duplicate_invalid_config_and_bad_runner():
    with pytest.raises(ValueError, match="已存在"):
        register_algorithm("happo", runner_cls=object)

    with pytest.raises(ConfigError, match="八节配置契约"):
        register_algorithm(
            "bad_cfg_algo",
            runner_cls=object,
            default_config={"seed": {}},
        )

    with pytest.raises(TypeError, match="可调用"):
        register_algorithm("not_callable_algo", runner_cls="invalid")

    with pytest.raises(ValueError, match="非空"):
        register_algorithm("   ", runner_cls=object)
