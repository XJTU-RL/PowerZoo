from contextlib import closing
import json
from pathlib import Path
import torch
from evaluation import rollout
from utils.centralized_cli import SingleAgentAdapter
from utils.config_pipeline import ConfigLoader
from utils.envs_tools import make_power_env
from utils.training_setup import prepare_run
from studio.adapters.powerzoo import create
from studio.adapters.policy import Controller


def evaluate(path):
    # 使用训练绑定加载权重，独立验证环境只接收 predict 的输出。
    with closing(Controller("ppo", path)) as policy:
        cfg = ConfigLoader().load(
            experiment=str(path.with_suffix(".environment.yaml")),
            overrides={"env.data.split": "validation"},
        )
        prepare_run(cfg)
        with closing(make_power_env("vvc", cfg.env_args, rank=0, seed=0)) as env:
            if (
                env.env.circuit.model_sha256 != policy.network_sha
                or env.env.config.data.split != "validation"
                or env.env.config.data.manifest_sha256
                != policy.env.env.config.data.manifest_sha256
            ):
                raise ValueError("验证场景未匹配训练数据集")
            adapter = SingleAgentAdapter(env.env)
            rows = rollout.centralized(adapter, policy.model, range(12))
        with closing(create(mode="ppo", policies={"ppo": policy})) as b:
            sweep = []
            for factor in [0.4, 0.7, 1, 1.2]:
                frame = b.run("preview", key="Load.*", value=factor)
                sweep.append(list(frame["decision"]["commands"].values()))
        print(
            json.dumps(
                dict(
                    label=path.stem,
                    reward=sum(r["episode_reward"] for r in rows) / len(rows),
                    violations=sum(r["voltage_violation_steps"] for r in rows),
                    failed=sum(r["failed_steps"] for r in rows),
                    sweep=sweep,
                    digest=policy.digest,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    torch.set_num_threads(1)
    for p in [
        Path("results/controller/ppo.zip"),
        *sorted(Path("results/studio-ppo").glob("*.zip")),
    ]:
        evaluate(p)
