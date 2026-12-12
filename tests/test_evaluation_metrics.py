"""物理读数、缺测、分母与同工况配对的独立回归。"""

from contextlib import closing
from types import SimpleNamespace

import pytest

from evaluation.metrics import EpisodeMetrics, paired_comparison, summarize
from evaluation.config import select_split
from utils.eval_replay import evaluate_replay


def _core(horizon=1):
    return SimpleNamespace(
        entry={"id": "validation_000", "split": "validation", "sha256": "day"},
        config=SimpleNamespace(
            voltage_min=0.95, voltage_max=1.05, data=SimpleNamespace(step_seconds=900)
        ),
        dataset=SimpleNamespace(sha256="dataset"),
        horizon=horizon,
    )


def _state(voltages, loss=None):
    return SimpleNamespace(
        voltages_pu={"a": voltages},
        losses=(loss, None),
        active_balance_error_kw=None,
        storage_soc={},
    )


def test_weight_by_points_and_valid_steps_with_mixed_lengths():
    a = _core()
    a.physical_state = _state({1: 0.95, 2: 1.05}, 2)
    one = EpisodeMetrics(a, 0, 10)
    one.record(a, {"dss_converged": True}, 1)
    b = _core(2)
    b.physical_state = _state({1: 0.9}, 5)
    two = EpisodeMetrics(b, 1, 11)
    for _ in range(2):
        two.record(b, {"dss_converged": True}, 1)
    summary = summarize([one.finish(), two.finish()])
    assert two.finish()["worst_voltage_point"] == "a.1"
    assert one.finish()["worst_voltage_point"] is None
    assert summary["max_abs_balance_error_kw"] is None
    assert summary["v_mean_pu"] == pytest.approx(0.95)
    assert summary["voltage_violation_step_rate"] == pytest.approx(2 / 3)
    assert summary["voltage_violation_point_rate"] == 0.5
    assert summary["voltage_violation_seconds"] == 1800
    assert summary["max_voltage_violation_pu"] == pytest.approx(0.05)
    assert summary["mean_loss_kw"] == 4
    assert summary["loss_kwh"] == 3
    assert summary["episode_reward_mean"] == 1.5


def test_no_voltage_no_fake_zero_and_no_stale_frame_on_failure():
    core = _core(4)
    core.physical_state = _state({})
    episode = EpisodeMetrics(core, 0, 0)
    episode.record(core, {"dss_converged": True}, 1)
    core.physical_state = _state({1: 1.5}, 99)
    episode.record(core, {}, 0)
    episode.record(core, {"physical_failure": True, "failure_reason": "diverged"}, -10)
    row = episode.finish()
    assert row["failure_reason"] == "diverged"
    assert row["complete"] is False
    summary = summarize([row])
    assert summary["convergence_rate"] == 0.5
    assert summary["failed_steps"] == 1
    assert summary["planned_steps"] == 4
    for key in (
        "voltage_violation_step_rate",
        "voltage_violation_point_rate",
        "v_max_pu",
        "mean_loss_kw",
        "loss_kwh",
        "voltage_violation_seconds",
        "terminal_soc_mean",
    ):
        assert summary[key] is None
    result, delta = paired_comparison([row], [row], "hold")
    assert result["comparable"] is False
    assert all(value is None for value in delta.values())
    for key in ("scenario_id", "step_seconds", "dataset_sha256", "voltage_basis", "seed"):
        with pytest.raises(ValueError, match=key):
            paired_comparison([row], [{**row, key: "different"}], "hold")


def test_energized_only_and_settled_pricing_frame():
    core = _core()
    core.energized = {("a", 1)}
    core.physical_state = _state({1: 1.01, 2: 0.0}, 0.0)
    metrics = EpisodeMetrics(core, 0, 0)
    metrics.record(core, {"dss_converged": True}, 0)
    assert metrics.finish()["voltage_violation_steps"] == 0
    assert metrics.finish()["voltage_points"] == 1
    del core.physical_state
    del core.energized
    core.state = _state({1: 0.96}, 0.2)
    core.baseline_state = _state({1: 1.2}, 0.3)
    metrics = EpisodeMetrics(core, 0, 0)
    metrics.record(core, {"dss_converged": True, "wholesale_cost_yuan": 5.0}, 0)
    assert metrics.finish()["v_max_pu"] == 0.96
    assert metrics.finish()["wholesale_cost_yuan"] == 5.0


def test_vvc_voltage_basis_follows_physical_state_and_never_requeries_native_arrays():
    from utils.config_pipeline import ConfigLoader
    from utils.envs_tools import make_power_env
    from utils.training_setup import prepare_run

    config = "configs/experiments/vvc_13bus_smoke.yaml"
    values = {
        "env": {
            "data": {"split": "validation"},
            "voltage_basis": "line_to_line",
            "max_episode_steps": 1,
        }
    }
    loaded = ConfigLoader().load(experiment=config, values=values)
    prepare_run(loaded)
    with closing(make_power_env("vvc", loaded.env_args, rank=0, seed=0)) as wrapper:
        core = wrapper.env
        core.reset(load_profile_idx=0, seed=0)
        _, _, _, info = core.step([0] * len(core.agent_spaces))
        actual = [v for phases in core.physical_state.voltages_pu.values() for v in phases.values()]
        assert actual
    ledger = evaluate_replay(
        config_path=config,
        baseline="all_low",
        episodes=1,
        overrides=["env.max_episode_steps=1", "env.voltage_basis=line_to_line"],
    )
    assert ledger["voltage_basis"] == "line_to_line"
    row = ledger["episodes"][0]
    assert row["voltage_points"] == len(actual)
    assert row["violated_points"] == info["voltage_violation_count"]
    assert row["v_mean_pu"] == pytest.approx(sum(actual) / len(actual))
    assert row["v_min_pu"] == pytest.approx(info["voltage_min_pu"])


def test_split_conflicts_and_missing_smartds_days_are_rejected_before_simulation():
    with pytest.raises(ValueError, match="分片冲突"):
        evaluate_replay(baseline="hold", overrides=["env.data.split=train"])
    with pytest.raises(ValueError, match="回合数"):
        evaluate_replay(baseline="hold", episodes=0)
    loaded = SimpleNamespace(
        env_args={
            "data": {"split": "validation"},
            "smartds_series": {"split": "train", "validation_days": [3]},
        }
    )
    select_split(loaded, "validation")
    assert loaded.env_args["smartds_series"]["split"] == "validation"
    with pytest.raises(ValueError, match="SMART-DS"):
        select_split(loaded, "test")


@pytest.mark.parametrize(
    "config,metric",
    [
        ("dsr_13bus", "qualified_served_kwh"),
        ("district_dispatch", "total_cost_yuan"),
        ("smartgrid_synthetic", "pv_output_kwh"),
        ("stackelberg_13bus", "retail_revenue_yuan"),
    ],
)
def test_real_task_ledger_fields(config, metric):
    report = evaluate_replay(
        config_path=f"configs/experiments/{config}_smoke.yaml",
        baseline="hold",
        episodes=1,
    )
    assert report["summary"][metric] is not None
    assert report["summary"][metric] == report["episodes"][0][metric]
    if config == "dsr_13bus":
        assert report["summary"]["operations"] == 0
        assert report["summary"]["requested_kwh"] >= report["summary"][metric]
