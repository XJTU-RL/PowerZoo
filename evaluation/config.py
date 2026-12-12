"""回放配置约束与实际分片选择。"""

from evaluation.baselines import VVC_REFERENCES
from utils.config_pipeline import parse_assignments


def select_split(loaded, split):
    # SMART-DS 的实际消费者独立读取 smartds_series.split。
    spec = loaded.env_args.get("smartds_series")
    if spec:
        if split not in ("train", "validation") or not spec.get(f"{split}_days"):
            raise ValueError(f"SMART-DS 没有可用的 {split} 分片")
        spec["split"] = split
    if loaded.env_args["data"]["split"] != split:
        raise ValueError("数据分片与评估请求不一致")


def validate_request(checkpoint, baseline, backend, episodes):
    if (checkpoint is None) == (baseline is None):
        raise ValueError("--checkpoint 与 --baseline 互斥，必须指定其一")
    if type(episodes) is not int or episodes <= 0:
        raise ValueError("评估回合数必须为正整数")
    if backend and checkpoint is None:
        raise ValueError("--backend 只用于集中式 checkpoint")


def replay_config(load, *, config_path, algo, env_name, overrides, split, baselines):
    parsed = dict(overrides) if isinstance(overrides, dict) else parse_assignments(overrides)
    for key in ("env.data.split", "env.smartds_series.split"):
        if key in parsed and parsed[key] != split:
            raise ValueError("分片冲突，请统一通过 --split 指定")
    loaded = load(
        algo=algo,
        env=env_name,
        experiment=config_path,
        values={"env": {"data": {"split": split}}},
        overrides=parsed,
    )
    family = loaded.main_args["env"]
    if family not in ("vvc", "smartgrid", "district_dispatch", "dsr", "stackelberg"):
        raise ValueError(f"任务 {family} 尚未接入统一物理账本")
    if family != "vvc" and any(name in VVC_REFERENCES for name in baselines):
        raise ValueError("native 与 voltage_rule 仅适用于离散 VVC")
    select_split(loaded, split)
    return loaded
