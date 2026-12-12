"""五大纯 OpenDSS 任务家族的统一预检、物理账本回放与 L2 动作-物理因果回归测试。"""

import json
from pathlib import Path

import pytest

from utils.config_pipeline import ConfigLoader
from utils.eval_replay import evaluate_replay
from utils.train_cli import main as train_cli_main

ROOT = Path(__file__).resolve().parents[1]

FIVE_TASK_CONFIGS = [
    ("vvc", "configs/experiments/vvc_13bus_smoke.yaml"),
    ("smartgrid", "configs/experiments/smartgrid_synthetic_smoke.yaml"),
    ("dsr", "configs/experiments/dsr_13bus_smoke.yaml"),
    ("district_dispatch", "configs/experiments/district_dispatch_smoke.yaml"),
    ("stackelberg", "configs/experiments/stackelberg_13bus_smoke.yaml"),
]


@pytest.mark.parametrize("family,rel_cfg", FIVE_TASK_CONFIGS)
def test_all_five_task_families_pass_train_validate_config(family, rel_cfg):
    """五大任务官方 smoke 配置均须通过统一 train.py --validate-config 预检。"""
    cfg = train_cli_main(["--config", str(ROOT / rel_cfg), "--validate-config"])
    assert cfg.main_args["env"] == family


@pytest.mark.parametrize("family,rel_cfg", FIVE_TASK_CONFIGS)
def test_all_five_task_families_support_eval_replay_ledger_and_paired_baseline(
    family, rel_cfg, tmp_path
):
    """五大任务均须走通 evaluate_replay 物理账本、JSON/CSV 落盘与配对基线对照。"""
    out_dir = tmp_path / family
    ledger = evaluate_replay(
        config_path=str(ROOT / rel_cfg),
        baseline="hold",
        compare_baseline="all_high",
        episodes=1,
        seed=0,
        output_dir=out_dir,
    )
    assert ledger["env"] == family
    assert ledger["summary"]["total_steps"] > 0
    assert ledger["summary"]["convergence_rate"] == 1.0
    assert ledger["summary"]["mean_loss_kw"] is not None
    assert ledger["summary"]["v_min_pu"] is not None
    assert ledger["baseline"] is not None
    assert ledger["delta_vs_baseline"] is not None

    json_path = out_dir / "eval_ledger.json"
    csv_path = out_dir / "eval_episodes.csv"
    assert json_path.is_file()
    assert csv_path.is_file()
    reloaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert reloaded["env"] == family


@pytest.mark.parametrize(
    "family,rel_cfg",
    [item for item in FIVE_TASK_CONFIGS if item[0] != "dsr"],
)
def test_synchronous_and_sequential_tasks_l2_action_changes_real_physics(family, rel_cfg):
    """L2 动作-物理因果回归：all_low 与 all_high 动作须真实改变 OpenDSS 物理量。"""
    low = evaluate_replay(
        config_path=str(ROOT / rel_cfg),
        baseline="all_low",
        episodes=1,
        seed=0,
    )["summary"]
    high = evaluate_replay(
        config_path=str(ROOT / rel_cfg),
        baseline="all_high",
        episodes=1,
        seed=0,
    )["summary"]

    assert low["convergence_rate"] == 1.0
    assert high["convergence_rate"] == 1.0

    # 至少有一项真实物理量（平均电压、最低电压、最高电压或网损）在极值动作间出现可观测变化
    v_mean_diff = abs((high["v_mean_pu"] or 0.0) - (low["v_mean_pu"] or 0.0))
    v_max_diff = abs((high["v_max_pu"] or 0.0) - (low["v_max_pu"] or 0.0))
    loss_diff = abs((high["mean_loss_kw"] or 0.0) - (low["mean_loss_kw"] or 0.0))
    assert (v_mean_diff > 1e-4) or (v_max_diff > 1e-4) or (loss_diff > 0.1), (
        f"{family}: 极值动作未产生可辨别物理变化 "
        f"(v_mean_diff={v_mean_diff}, v_max_diff={v_max_diff}, loss_diff={loss_diff})"
    )


def test_dsr_l2_valid_masked_action_changes_delivery_and_loss():
    """DSR L2 动作-物理因果回归：合法掩码联络开关合闸须真实提升实供负荷并改变网损。"""
    from utils.envs_tools import make_power_env

    loaded = ConfigLoader().load(experiment=ROOT / "configs/experiments/dsr_13bus_smoke.yaml")
    env = make_power_env("dsr", loaded.env_args, rank=0, seed=0)
    try:
        env.core_env.reset(load_profile_idx=0)
        avail = env.get_avail_actions()
        assert avail[0][0] > 0.5 and avail[0][4] > 0.5
        _, _, _, info_noop = env.core_env.step([0, 0, 0])

        env.core_env.reset(load_profile_idx=0)
        _, _, _, info_restore = env.core_env.step([4, 0, 0])

        assert info_restore["delivered_kw"] - info_noop["delivered_kw"] > 1000.0
        assert info_restore["restored_ratio"] > info_noop["restored_ratio"] + 0.5
        assert info_restore["power_loss_kw"] > info_noop["power_loss_kw"] + 10.0
    finally:
        env.close()


def test_stackelberg_sequential_ppo_checkpoint_frozen_replay(tmp_path):
    """Stackelberg 顺序独立 PPO 训练 1 回合并通过 evaluate_replay 独立冻结参数回放。"""
    from envs.stackelberg.training import train as train_seq

    loaded = ConfigLoader().load(
        experiment=ROOT / "configs/experiments/stackelberg_13bus_smoke.yaml"
    )
    loaded.algo_args["train"]["num_env_steps"] = loaded.env_args["max_episode_steps"]
    loaded.algo_args["train"]["episode_length"] = loaded.env_args["max_episode_steps"]
    loaded.algo_args["train"]["save_interval"] = 1
    loaded.algo_args["eval"]["use_eval"] = False
    loaded.algo_args["device"]["cuda"] = False

    run_dir = tmp_path / "seq_run"
    train_seq(loaded, output=run_dir)
    ckpt_dir = run_dir / "checkpoint"
    assert (ckpt_dir / "physics_manifest.json").is_file()

    ledger = evaluate_replay(
        config_path=str(ROOT / "configs/experiments/stackelberg_13bus_smoke.yaml"),
        checkpoint=ckpt_dir,
        compare_baseline="hold",
        split="validation",
        episodes=1,
        seed=0,
    )
    assert ledger["mode"] == "checkpoint:sequential_ppo"
    assert ledger["parameter_unchanged"] is True
    assert ledger["summary"]["convergence_rate"] == 1.0
    assert ledger["delta_vs_baseline"] is not None
