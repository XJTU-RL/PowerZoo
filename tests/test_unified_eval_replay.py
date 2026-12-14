"""统一独立回放与标准物理账本 CLI（scripts/eval.py）端到端验收测试。"""

import gzip
import json
from pathlib import Path
import subprocess
import sys

import pytest

from utils.config_pipeline import ConfigLoader
from utils.eval_replay import evaluate_replay
from utils.training_setup import prepare_run

ROOT = Path(__file__).resolve().parents[1]


def test_eval_cli_baseline_paired_physics_and_csv_export(tmp_path):
    """通过真实 CLI 运行 all_low vs all_high 基线并导出 JSON/CSV 物理账本。"""
    out_low = tmp_path / "low"
    out_high = tmp_path / "high"
    for baseline, out_dir in (("all_low", out_low), ("all_high", out_high)):
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/eval.py"),
                "--config",
                "configs/experiments/vvc_13bus_smoke.yaml",
                "--baseline",
                baseline,
                "--episodes",
                "1",
                "--seed",
                "7",
                "--set",
                "env.max_episode_steps=4",
                "--output",
                str(out_dir),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert (out_dir / "eval_ledger.json").is_file()
        assert (out_dir / "eval_episodes.csv").is_file()

    low = json.loads((out_low / "eval_ledger.json").read_text(encoding="utf-8"))
    high = json.loads((out_high / "eval_ledger.json").read_text(encoding="utf-8"))
    assert low["summary"]["convergence_rate"] == 1.0
    assert high["summary"]["convergence_rate"] == 1.0
    assert low["summary"]["max_abs_balance_error_kw"] < 0.05
    assert high["summary"]["v_mean_pu"] > low["summary"]["v_mean_pu"] + 0.05


def test_eval_replays_saved_ippo_checkpoint_deterministically_and_rejects_mismatch(tmp_path):
    """短训保存 IPPO 权重 -> 独立重载回放（含基线对照与两次确定性复现）+ 错配电路拒绝。"""
    from runners import RUNNER_REGISTRY

    loaded = ConfigLoader().load(
        experiment="configs/experiments/vvc_13bus_smoke.yaml",
        algo="ippo",
        values={
            "device": {"cuda": False, "torch_threads": 1},
            "train": {
                "n_rollout_threads": 1,
                "num_env_steps": 4,
                "episode_length": 4,
                "save_interval": 1,
            },
            "eval": {"use_eval": False},
            "model": {"hidden_sizes": [16, 16]},
            "algo": {"ppo_epoch": 1, "critic_epoch": 1},
            "logger": {"log_dir": str(tmp_path / "train_runs")},
            "env": {"max_episode_steps": 4},
        },
    )
    prepare_run(loaded)
    runner = RUNNER_REGISTRY["ippo"](loaded.main_args, loaded.algo_args, loaded.env_args)
    try:
        runner.run()
        ckpt_dir = Path(runner.save_dir) / "checkpoint_episode_1"
    finally:
        runner.close()

    ledger_1 = evaluate_replay(
        config_path="configs/experiments/vvc_13bus_smoke.yaml",
        algo="ippo",
        checkpoint=ckpt_dir,
        compare_baseline="hold",
        split="validation",
        episodes=1,
        seed=11,
        output_dir=tmp_path / "eval_1",
        sandbox=True,
        overrides=["env.max_episode_steps=4", "model.hidden_sizes=[16,16]"],
    )
    ledger_2 = evaluate_replay(
        config_path="configs/experiments/vvc_13bus_smoke.yaml",
        algo="ippo",
        checkpoint=ckpt_dir,
        split="validation",
        episodes=1,
        seed=11,
        overrides=["env.max_episode_steps=4", "model.hidden_sizes=[16,16]"],
    )
    recording = json.loads(gzip.decompress((tmp_path / "eval_1/sandbox.json.gz").read_bytes()))
    assert recording["meta"]["parameter_digest"] == ledger_2["parameter_digest"]
    assert recording["model"]["controls"] == {}
    for arm, ledger in (("candidate", ledger_2), ("hold", ledger_1["baseline"])):
        frames = recording[arm]
        assert len(frames) == 4
        assert sum(f["losses"][0] for f in frames) / 4 == pytest.approx(ledger["summary"]["mean_loss_kw"])
        assert all("Storage.batt1" in f["trace"] for f in frames)
    assert ledger_1["parameter_unchanged"] is True
    assert ledger_1["parameter_digest"] == ledger_2["parameter_digest"]
    assert ledger_1["summary"] == ledger_2["summary"]
    assert ledger_1["baseline"]["name"] == "hold"
    assert ledger_1["delta_vs_baseline"]["v_mean_pu_diff"] is not None

    # 负例：拿 13Bus checkpoint 回放 34Bus 配置必须被 physics.manifest.json 拦截
    with pytest.raises(ValueError, match="不一致"):
        evaluate_replay(
            config_path="configs/experiments/vvc_34bus_smoke.yaml",
            algo="ippo",
            checkpoint=ckpt_dir,
            episodes=1,
            overrides=["env.max_episode_steps=4", "model.hidden_sizes=[16,16]"],
        )


def test_eval_replays_saved_qmix_and_maddpg_and_sb3_ppo_checkpoints(tmp_path):
    """覆盖 ValueDecomposition(QMIX)、Off-Policy(MADDPG 连续储能)与集中式 SB3 PPO 重载回放。"""
    from envs.grid_common.adapters import CentralizedAdapter
    from runners import RUNNER_REGISTRY
    from stable_baselines3 import PPO
    from utils.envs_tools import make_power_env

    # 1) QMIX 短训 -> 独立回放
    qmix_cfg = ConfigLoader().load(
        algo="qmix",
        env="vvc",
        system_ref="13Bus",
        values={
            "device": {"cuda": False, "torch_threads": 1},
            "train": {"n_rollout_threads": 1, "num_env_steps": 4, "episode_length": 4, "save_interval": 1},
            "eval": {"use_eval": False},
            "model": {"hidden_sizes": [16, 16]},
            "algo": {"batch_size": 1, "buffer_size": 8},
            "logger": {"log_dir": str(tmp_path / "qmix_runs")},
            "env": {"max_episode_steps": 4, "data": {"step_seconds": 3600, "noise": 0.0}},
        },
    )
    prepare_run(qmix_cfg)
    qmix_runner = RUNNER_REGISTRY["qmix"](qmix_cfg.main_args, qmix_cfg.algo_args, qmix_cfg.env_args)
    try:
        qmix_runner.run()
        qmix_ckpt = Path(qmix_runner.save_dir)
    finally:
        qmix_runner.close()

    qmix_ledger = evaluate_replay(
        algo="qmix",
        env_name="vvc",
        checkpoint=qmix_ckpt,
        episodes=1,
        overrides=[
            "env.max_episode_steps=4",
            "env.data.step_seconds=3600",
            "env.data.noise=0.0",
            "model.hidden_sizes=[16,16]",
        ],
    )
    assert qmix_ledger["mode"] == "checkpoint:value_decomposition"
    assert qmix_ledger["parameter_unchanged"] is True

    # 2) MADDPG 连续储能（34Bus）短训 -> 独立回放
    maddpg_cfg = ConfigLoader().load(
        experiment="configs/experiments/vvc_34bus_continuous_storage_quickstart.yaml",
        values={
            "train": {"n_rollout_threads": 1, "num_env_steps": 8, "warmup_steps": 4, "eval_interval": 4},
            "logger": {"log_dir": str(tmp_path / "maddpg_runs")},
        },
    )
    prepare_run(maddpg_cfg)
    maddpg_runner = RUNNER_REGISTRY["maddpg"](maddpg_cfg.main_args, maddpg_cfg.algo_args, maddpg_cfg.env_args)
    try:
        maddpg_runner.run()
        maddpg_runner.save()
        maddpg_ckpt = Path(maddpg_runner.save_dir)
    finally:
        maddpg_runner.close()

    maddpg_ledger = evaluate_replay(
        config_path="configs/experiments/vvc_34bus_continuous_storage_quickstart.yaml",
        algo="maddpg",
        checkpoint=maddpg_ckpt,
        episodes=1,
    )
    assert maddpg_ledger["mode"] == "checkpoint:off_policy"
    assert maddpg_ledger["parameter_unchanged"] is True
    assert maddpg_ledger["summary"]["soc_min"] is not None

    # 3) 集中式 SB3 PPO 保存 -> 独立回放
    ppo_cfg = ConfigLoader().load(
        experiment="configs/experiments/vvc_13bus_smoke.yaml",
        values={"env": {"max_episode_steps": 4}},
    )
    prepare_run(ppo_cfg)
    wrapper = make_power_env("vvc", ppo_cfg.env_args, rank=0, seed=0)
    try:
        adapter = CentralizedAdapter(wrapper.env)
        model = PPO("MlpPolicy", adapter, n_steps=4, batch_size=4, n_epochs=1, device="cpu", seed=0)
        model.learn(total_timesteps=4)
        zip_path = tmp_path / "sb3_ppo.zip"
        model.save(str(zip_path))
        zip_path.with_suffix(".physics.json").write_text(
            json.dumps(wrapper.get_physics_manifest(), indent=2),
            encoding="utf-8",
        )
    finally:
        wrapper.close()

    ppo_ledger = evaluate_replay(
        config_path="configs/experiments/vvc_13bus_smoke.yaml",
        checkpoint=zip_path,
        backend="sb3_ppo",
        compare_baseline="hold",
        episodes=1,
        overrides=["env.max_episode_steps=4"],
    )
    assert ppo_ledger["mode"] == "checkpoint:sb3_ppo"
    assert ppo_ledger["parameter_unchanged"] is True
    assert ppo_ledger["episodes"][0]["scenario_id"] == "validation_000"
    assert ppo_ledger["baseline"]["comparable"] is True
    unbound = tmp_path / "unbound.zip"
    unbound.write_bytes(zip_path.read_bytes())
    with pytest.raises(ValueError, match="缺少.physics.json"):
        evaluate_replay(
            config_path="configs/experiments/vvc_13bus_smoke.yaml",
            checkpoint=unbound,
            episodes=1,
        )


def test_eval_rejects_missing_or_invalid_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        evaluate_replay(
            config_path="configs/experiments/vvc_13bus_smoke.yaml",
            checkpoint=tmp_path / "does_not_exist",
        )
    with pytest.raises(ValueError, match="互斥"):
        evaluate_replay(
            config_path="configs/experiments/vvc_13bus_smoke.yaml",
            checkpoint=tmp_path,
            baseline="hold",
        )
