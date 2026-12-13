"""统一独立进程策略回放与物理账本 CLI。

示例：
    python scripts/eval.py --config configs/experiments/vvc_13bus_smoke.yaml --baseline hold --output ./tmp_eval
    python scripts/eval.py --config configs/experiments/vvc_34bus_discrete_marl_quickstart.yaml --checkpoint <models_dir> --split validation --compare-baseline hold --output ./tmp_eval
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.baselines import BASELINES
from utils.eval_replay import evaluate_replay
from utils.plugin_registry import load_plugin_module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="实验 YAML 配置路径")
    parser.add_argument("--algo", default=None, help="算法名称覆盖")
    parser.add_argument(
        "--plugin",
        action="append",
        default=[],
        metavar="MODULE[:FUNC]",
        help="加载受信任的外部策略注册模块，须声明 replay_loader",
    )
    parser.add_argument("--env", dest="env_name", default=None, help="环境名称覆盖")
    parser.add_argument(
        "--checkpoint", type=Path, default=None, help="已保存模型目录或 SB3 .zip 路径"
    )
    parser.add_argument(
        "--baseline",
        choices=BASELINES,
        default=None,
        help="无权重固定动作基线模式",
    )
    parser.add_argument(
        "--compare-baseline",
        choices=BASELINES,
        default=None,
        help="在同工况上额外运行基线并输出逐项差值",
    )
    parser.add_argument(
        "--backend",
        choices=("sb3_ppo", "sb3_sac", "sb3_td3"),
        default=None,
        help="集中式 .zip checkpoint 对应的 SB3 后端（默认 sb3_ppo）",
    )
    parser.add_argument("--split", default="validation", choices=("train", "validation", "test"))
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出目录（写入 eval_ledger.json 与 eval_episodes.csv）",
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--sandbox", action="store_true", help="导出 VVC 单回合检查点与 hold 的沙盘回放")
    args = parser.parse_args(argv)
    for plugin in args.plugin:
        load_plugin_module(plugin)

    ledger = evaluate_replay(
        config_path=args.config,
        algo=args.algo,
        env_name=args.env_name,
        checkpoint=args.checkpoint,
        baseline=args.baseline,
        compare_baseline=args.compare_baseline,
        backend=args.backend,
        split=args.split,
        episodes=args.episodes,
        seed=args.seed,
        output_dir=args.output,
        overrides=args.overrides,
        sandbox=args.sandbox,
    )
    print(json.dumps(ledger["summary"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
