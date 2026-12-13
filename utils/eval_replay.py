"""独立回放公共入口。只在新环境上执行确定性策略，使用已经求解的物理状态。"""

from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from evaluation import rollout
from evaluation.baselines import policy_for
from evaluation.config import replay_config, validate_request
from evaluation.metrics import paired_comparison, summarize
from evaluation.output import write_ledger
from evaluation.policies import frozen, load_policy, pricing_policy
from utils.config_pipeline import ConfigLoader
from utils.environment_registry import environment_spec
from utils.envs_tools import make_power_env
from utils.training_setup import prepare_run


@dataclass
class _Result:
    rows: list[dict]
    manifest: dict
    mode: str
    label: str | None = None
    digest: str | None = None


def _device_checkpoint(env, loaded, seeds, path, backend, manifest, on_step):
    kind, path, policy, modules = load_policy(
        path, loaded.main_args["algo"], loaded.algo_args, env, manifest
    )
    if kind == "centralized":
        from utils.centralized_cli import SingleAgentAdapter, load_model
        from utils.single_agent.backends import SB3_CLASSES

        kind = backend or "sb3_ppo"
        if kind not in SB3_CLASSES:
            raise ValueError(f"不支持的集中式评估后端：{kind}")
        mode = "discrete" if loaded.main_args["env"] == "dsr" else "continuous"
        adapter = SingleAgentAdapter(env.env, action_space_type=mode)
        model = load_model(path, adapter, backend=kind, cfg=loaded)
        model.policy.set_training_mode(False)
        rows, digest = frozen(
            [model.policy], lambda: rollout.centralized(adapter, model, seeds, on_step)
        )
    else:
        if backend:
            raise ValueError("--backend 只用于集中式 checkpoint")
        rows, digest = frozen(modules, lambda: rollout.marl(env, policy, seeds, on_step))
    return _Result(rows, manifest, f"checkpoint:{kind}", path.name, digest)


def _run_arm(loaded, seeds, *, baseline=None, checkpoint=None, backend=None, on_step=None):
    family = loaded.main_args["env"]
    sequential = environment_spec(family).interaction == "sequential"
    torch.manual_seed(seeds.start)
    np.random.seed(seeds.start)
    if sequential:
        from envs.stackelberg.pricing_env import SequentialPricingEnv

        instance = SequentialPricingEnv(loaded.env_args)
    else:
        instance = make_power_env(family, loaded.env_args, rank=0, seed=seeds.start)

    with closing(instance) as env:
        core = env if sequential else env.env
        manifest = env.physics_manifest() if sequential else env.get_physics_manifest()
        if len(seeds) > len(core.dataset.episodes):
            raise ValueError("回放回合数超出当前分片，不重复采样同一场景")
        if checkpoint is not None:
            path = Path(checkpoint)
            if not sequential:
                return _device_checkpoint(env, loaded, seeds, path, backend, manifest, on_step)
            if backend:
                raise ValueError("顺序任务不接受集中式后端")
            with pricing_policy(path, manifest, env) as (predict, modules):
                rows, digest = frozen(
                    modules, lambda: rollout.sequential(env, seeds, predict=predict)
                )
            return _Result(rows, manifest, "checkpoint:sequential_ppo", path.name, digest)
        if sequential:
            rows = rollout.sequential(env, seeds, baseline=baseline)
        elif baseline == "native":
            rows = rollout.native(core, seeds)
        else:
            policy = policy_for(baseline, core, env.action_space, family=family)
            rows = rollout.marl(env, policy, seeds, on_step)
        return _Result(rows, manifest, f"baseline:{baseline}")


def evaluate_replay(
    *,
    config_path: Optional[str] = None,
    algo: Optional[str] = None,
    env_name: Optional[str] = None,
    checkpoint: Optional[Path] = None,
    baseline: Optional[str] = None,
    compare_baseline: Optional[str] = None,
    backend: Optional[str] = None,
    split: str = "validation",
    episodes: int = 2,
    seed: int = 0,
    output_dir: Optional[Path] = None,
    overrides: Optional[list[str]] = None,
    sandbox: bool = False,
) -> dict[str, Any]:
    """冻结参数，独立创建候选和对照环境，配对成功后才导出 JSON/CSV。"""
    validate_request(checkpoint, baseline, backend, episodes)
    loaded = replay_config(
        ConfigLoader().load,
        config_path=config_path,
        algo=algo,
        env_name=env_name,
        overrides=overrides,
        split=split,
        baselines=(baseline, compare_baseline),
    )
    recorder = None
    if sandbox:
        from envs.distribution_sandbox.record import PairedRecording

        if (
            loaded.main_args["env"] != "vvc"
            or not checkpoint
            or compare_baseline != "hold"
            or episodes != 1
            or output_dir is None
        ):
            raise ValueError(
                "沙盘需要 VVC --checkpoint --compare-baseline hold --episodes 1 --output <dir>"
            )
        recorder = PairedRecording(loaded.env_args["system_name"])
    prepare_run(loaded)
    seeds = range(seed, seed + episodes)
    result = _run_arm(
        loaded,
        seeds,
        baseline=baseline,
        checkpoint=checkpoint,
        backend=backend,
        on_step=recorder and recorder.candidate,
    )
    rows, manifest = result.rows, result.manifest
    if any(row["split"] != split for row in rows):
        raise ValueError("回放实际消费的分片与请求不一致")
    control = delta = None
    if compare_baseline:
        reference = _run_arm(
            loaded, seeds, baseline=compare_baseline, on_step=recorder and recorder.hold
        )
        if manifest != reference.manifest:
            raise ValueError("配对回放物理清单不一致")
        control, delta = paired_comparison(rows, reference.rows, compare_baseline)
    data = loaded.env_args["data"]
    smartds = loaded.env_args.get("smartds_series")
    physical = manifest.get("native", manifest)
    ledger = {
        "schema_version": 2,
        "mode": result.mode,
        "algo": loaded.main_args["algo"],
        "env": loaded.main_args["env"],
        "system_name": loaded.env_args.get("system_name"),
        "split": split,
        "seed": seed,
        "checkpoint_label": result.label,
        "parameter_digest": result.digest,
        "parameter_unchanged": True if result.digest is not None else None,
        "model_sha256": physical.get("model_sha256"),
        "master_sha256": physical.get("input_files", {}).get(physical.get("master")),
        "action_schema_sha256": manifest.get("action_schema_sha256"),
        "observation_schema_sha256": manifest.get("observation_schema_sha256"),
        "engine": physical.get("engine"),
        "data_seed": (
            data.get("seed") if not smartds and data.get("source") == "synthetic" else None
        ),
        "data_source": "smartds_series" if smartds else data.get("source", "files"),
        "data_origin": "SMART-DS" if smartds else rows[0]["data_origin"],
        "data_manifest_sha256": (smartds or data).get("manifest_sha256"),
        "dataset_sha256": rows[0]["dataset_sha256"],
        "voltage_basis": rows[0]["voltage_basis"],
        "voltage_limits_pu": [loaded.env_args["voltage_min"], loaded.env_args["voltage_max"]],
        "summary": summarize(rows),
        "episodes": rows,
        "baseline": control,
        "delta_vs_baseline": delta,
    }
    if output_dir is not None:
        write_ledger(ledger, output_dir)
        if recorder:
            recorder.save(ledger, Path(output_dir) / "sandbox.json.gz")
    return ledger
