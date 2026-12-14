"""在独占结果目录运行 IEEE 34 与 123 的八日合成验证协议。"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.vvc import CASES, run_suite
from evaluation.output import write_json, write_ledger
from utils.eval_replay import evaluate_replay
from scripts.cases.vvc_case_library import load_catalog, reference_inputs
from utils.plugin_registry import load_plugin_module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="新建目录，拒绝覆盖")
    parser.add_argument("--checkpoint-34", type=Path, help="IEEE 34 独立权重")
    parser.add_argument("--checkpoint-123", type=Path, help="IEEE 123 独立权重")
    parser.add_argument("--algo", help="仅用于候选权重，默认使用实验配置")
    parser.add_argument("--backend", choices=("sb3_ppo", "sb3_sac", "sb3_td3"))
    parser.add_argument("--plugin", action="append", default=[], metavar="MODULE[:FUNC]")
    args = parser.parse_args(argv)
    checkpoints = {
        key: path
        for key, path in (("ieee34", args.checkpoint_34), ("ieee123", args.checkpoint_123))
        if path is not None
    }
    if not checkpoints and (args.algo or args.backend or args.plugin):
        parser.error("算法、后端和插件选项须配合候选权重使用")
    if args.output.exists():
        parser.error("输出目录已存在，请指定新目录")
    for module in args.plugin:
        load_plugin_module(module)
    cases = load_catalog()["cases"]
    for key in CASES:
        reference_inputs(cases[key])
    report, ledgers = run_suite(
        cases,
        evaluate=evaluate_replay,
        checkpoints=checkpoints,
        algo=args.algo,
        backend=args.backend,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    for (case_id, name), ledger in ledgers.items():
        write_ledger(ledger, args.output / case_id / name)
    write_json(args.output / "benchmark.json", report)
    print(f"{report['protocol']} complete={report['complete']} {args.output / 'benchmark.json'}")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
