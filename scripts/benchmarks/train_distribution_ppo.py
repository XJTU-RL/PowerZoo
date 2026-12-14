"""配电网小探索方差对照。只在显式训练时导入 SB3。"""

import argparse
import json
import sys
from pathlib import Path
from contextlib import closing

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from utils.config_pipeline import ConfigLoader
from utils.training_setup import prepare_run
from utils.centralized_cli import build_env, load_model
from utils.single_agent.backends import sb3_class
from utils.single_agent.binding import (
    make_binding,
    physics_manifest,
    save_bound_sb3,
    write_binding,
    atomic_write,
)


def train(folder, refine=None, network=13, seed=0, rounds=10):
    if refine and (seed or network != 13 or rounds != 10):
        raise ValueError("细化仅支持原 13Bus seed=0 默认轮次")
    cfg = ConfigLoader().load(
        experiment=f"configs/experiments/vvc_{network}bus_smoke.yaml",
        overrides={
            "train.episode_length": 480,
            "seed.seed": seed,
            "train.num_env_steps": 124800 if refine else rounds * 9600,
            "model.lr": 0.00003 if refine else 0.0003,
        },
    )
    prepare_run(cfg)
    with closing(build_env("vvc", cfg, backend="sb3_ppo")) as env:
        physics = physics_manifest(env)
        binding = make_binding("sb3_ppo", cfg, env, physics)
        if refine:
            # 先按原始环境和绑定验证，再在同一训练集、独立目录上降低学习率。
            original = ConfigLoader().load(
                experiment=str(refine.with_suffix(".environment.yaml"))
            )
            prepare_run(original)
            if original.env_args != cfg.env_args:
                raise ValueError("细化训练的物理配置和训练输入须保持一致")
            model = load_model(refine, env, backend="sb3_ppo", cfg=original)
            if model.num_timesteps != 96000 or model.n_steps != 480:
                raise ValueError("该实验仅从第一阶段的 96000 步检查点开始")
            model.learning_rate = cfg.algo_args["model"]["lr"]
            model.lr_schedule = lambda progress: 0.00003
        else:
            model = sb3_class("sb3_ppo")(
                "MlpPolicy",
                env,
                learning_rate=cfg.algo_args["model"]["lr"],
                n_steps=480,
                batch_size=120,
                n_epochs=5,
                gamma=0.99,
                policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.8),
                device="cpu",
                seed=seed,
            )
        folder.mkdir(parents=True, exist_ok=False)
        for _ in range(3 if refine else rounds):
            model.learn(total_timesteps=9600, reset_num_timesteps=False)
            out = folder / f"ppo-{model.num_timesteps}.zip"
            cfg.save(out.with_suffix(".environment.yaml"))
            atomic_write(out, lambda path: save_bound_sb3(path, model))
            write_binding(out, binding)
            out.with_suffix(".physics.json").write_text(
                json.dumps(
                    {**physics, "single_agent_binding_version": binding["version"]}
                ),
                encoding="utf-8",
            )
            print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="新目录，已有实验拒绝覆盖"
    )
    parser.add_argument("--refine", type=Path, help="已绑定的第一阶段 PPO 权重")
    parser.add_argument("--network", type=int, choices=[13, 34, 123], default=13)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, choices=range(1, 31), default=10)
    args = parser.parse_args()
    train(args.output, args.refine, args.network, args.seed, args.rounds)
