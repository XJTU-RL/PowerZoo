"""验证 13Bus 冻结策略和同刻输入响应。输出逐检查点证据。"""

import argparse
import sys
from contextlib import closing
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from evaluation import rollout
from utils.centralized_cli import SingleAgentAdapter
from utils.config_pipeline import ConfigLoader
from utils.envs_tools import make_power_env
from utils.training_setup import prepare_run
from powerzoo.api.distribution import create
from powerzoo.backends.opendss.policy import Controller
from utils.eval_replay import _run_arm, replay_config


def evaluate(path, split="validation"):
    # 使用训练绑定加载权重，独立验证环境只接收 predict 的输出。
    with closing(Controller("ppo", path)) as policy:
        cfg = ConfigLoader().load(
            experiment=str(path.with_suffix(".environment.yaml")),
            overrides={"env.data.split": split},
        )
        prepare_run(cfg)
        with closing(make_power_env("vvc", cfg.env_args, rank=0, seed=0)) as env:
            if (
                env.env.circuit.model_sha256 != policy.network_sha
                or env.env.config.data.split != split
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
        return summary(path.stem, rows, policy.digest, sweep)


def summary(label, rows, digest, sweep=None):
    days = [r["episode_reward"] for r in rows]
    return dict(
        label=label,
        reward=sum(days) / len(days) if None not in days else None,
        violations=sum(r["voltage_violation_steps"] for r in rows),
        failed=sum(r["failed_steps"] for r in rows),
        sweep=sweep,
        digest=digest,
        days=days,
    )


def happo_series(folder, split="validation"):
    def run(baseline=None, path=None):
        loaded = replay_config(
            ConfigLoader().load,
            config_path=str(folder / "config.resolved.yaml"),
            algo=None,
            env_name=None,
            overrides={},
            split=split,
            baselines=(baseline,),
        )
        prepare_run(loaded)
        res = _run_arm(loaded, range(12), checkpoint=path, baseline=baseline)
        return summary(baseline or path.name, res.rows, res.digest)

    for b in ("hold", "voltage_rule", "native"):
        yield run(baseline=b)
    paths = sorted(
        (folder / "models").glob("checkpoint_episode_*"),
        key=lambda x: int(x.name.rsplit("_", 1)[1]),
    )
    for path in paths[-1:] if split == "test" else paths:
        yield run(path=path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--happo", type=Path, required=True, help="含 config.resolved.yaml 的单种子目录"
    )
    parser.add_argument("--ppo", type=Path, required=True, help="含 ppo-*.zip 的目录")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="测试分片仅使用最后一个检查点",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    paths = sorted(args.ppo.glob("ppo-*.zip"), key=lambda p: int(p.stem.split("-")[1]))
    if not paths or not list((args.happo / "models").glob("checkpoint_episode_*")):
        parser.error("缺少检查点")
    if args.split == "test":
        paths = paths[-1:]
    rows = list(happo_series(args.happo, args.split)) + [
        evaluate(path, args.split) for path in paths
    ]
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(
            dict(split=args.split, days=12, rows=rows), out, indent=2, allow_nan=False
        )
