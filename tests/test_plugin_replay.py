"""外部插件的独立进程加载、绑定检查与冻结推理。"""

from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import yaml

from evaluation.policies import frozen, parameter_digest
from utils.config_pipeline import ConfigLoader
from utils.envs_tools import make_power_env
from utils.eval_replay import evaluate_replay
from utils.plugin_registry import register_algorithm, unregister_algorithm
from utils.training_setup import prepare_run

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/experiments/vvc_13bus_smoke.yaml"


def test_external_replay_loader_is_called_in_new_process(tmp_path):
    cfg = ConfigLoader().load(experiment=CONFIG)
    prepare_run(cfg)
    weights = tmp_path / "weights"
    weights.mkdir()
    with closing(make_power_env("vvc", cfg.env_args, 0, 0)) as wrapper:
        manifest = wrapper.get_physics_manifest()
    (weights / "physics.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    model = torch.nn.Linear(1, 1)
    torch.save(model.state_dict(), weights / "custom.pt")
    # 用外部模块模拟科研仓，平台不得依赖固定的 actor_agent*.pt 命名。
    (tmp_path / "study_plugin.py").write_text(
        """
from pathlib import Path
import torch
import yaml
from utils.plugin_registry import register_algorithm

def load(*, checkpoint_dir, algo_args, wrapper, device):
    net = torch.nn.Linear(1, 1)
    net.load_state_dict(torch.load(checkpoint_dir / "custom.pt", map_location=device, weights_only=True))
    def act(obs, avail, reset_flag):
        assert not torch.is_grad_enabled() and not net.training
        index = int(net(torch.ones(1)).item() > 0)
        return [[index] for _ in wrapper.action_space]
    return act, [net]

def register():
    cfg = yaml.safe_load(Path("configs/algos_cfgs/happo.yaml").read_text(encoding="utf-8"))
    register_algorithm("study", runner_cls=object, default_config=cfg, replay_loader=load)
""",
        encoding="utf-8",
    )
    out = tmp_path / "report"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/eval.py",
            "--config",
            str(CONFIG),
            "--algo",
            "study",
            "--plugin",
            "study_plugin:register",
            "--checkpoint",
            str(weights),
            "--episodes",
            "1",
            "--compare-baseline",
            "hold",
            "--output",
            str(out),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": os.pathsep.join((str(tmp_path), str(ROOT)))},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((out / "eval_ledger.json").read_text(encoding="utf-8"))
    assert report["mode"] == "checkpoint:plugin"
    assert report["parameter_unchanged"] is True
    assert report["parameter_digest"] == parameter_digest([model])
    assert report["baseline"]["comparable"]


def test_plugin_rejects_no_binding_no_loader_and_mutation(tmp_path):
    defaults = yaml.safe_load((ROOT / "configs/algos_cfgs/happo.yaml").read_text(encoding="utf-8"))
    with pytest.raises(TypeError, match="replay_loader"):
        register_algorithm("bad_loader", runner_cls=object, replay_loader=1)
    for loader, message in ((None, "replay_loader"), (lambda **kwargs: None, "physics.manifest")):
        register_algorithm(
            "custom_test", runner_cls=object, default_config=defaults, replay_loader=loader
        )
        try:
            with pytest.raises(ValueError, match=message):
                evaluate_replay(config_path=CONFIG, algo="custom_test", checkpoint=tmp_path)
        finally:
            unregister_algorithm("custom_test")
    model = torch.nn.Linear(1, 1)
    with pytest.raises(RuntimeError, match="参数发生变化"):
        frozen([model], lambda: model.weight.add_(1))
    with pytest.raises(ValueError, match="可核验"):
        parameter_digest([torch.nn.Identity()])
