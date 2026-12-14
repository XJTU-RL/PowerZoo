"""13Bus 小探索方差对照。只在显式训练时导入 SB3。"""

import json
from pathlib import Path
from contextlib import closing
from utils.config_pipeline import ConfigLoader
from utils.training_setup import prepare_run
from utils.centralized_cli import build_env
from utils.single_agent.backends import sb3_class
from utils.single_agent.binding import (
    make_binding,
    physics_manifest,
    save_bound_sb3,
    write_binding,
    atomic_write,
)


def train():
    cfg = ConfigLoader().load(
        experiment="configs/experiments/vvc_13bus_smoke.yaml",
        overrides={
            "train.episode_length": 480,
            "train.num_env_steps": 96000,
            "model.lr": 0.0003,
        },
    )
    prepare_run(cfg)
    with closing(build_env("vvc", cfg, backend="sb3_ppo")) as env:
        physics = physics_manifest(env)
        binding = make_binding("sb3_ppo", cfg, env, physics)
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
            seed=0,
        )
        folder = Path("results/studio-ppo")
        folder.mkdir(parents=True, exist_ok=False)
        for _ in range(10):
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
    train()
