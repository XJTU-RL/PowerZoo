"""科研仓最小 L2 物理控制权对照脚本示例：同初态双动作对照并导出结构化物理账本。"""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sys

STUDY_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = STUDY_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from study_example.wrapper import StudyTelemetryWrapper


def run_paired_control_check(config_path: Path, output_path: Path):
    """在相同初始工况上对照 all_low 与 all_high 两组动作，验证动作真实改变物理量。"""
    from envs.vvc.vvc_env import VVCEnv
    from utils.config_pipeline import ConfigLoader

    loaded = ConfigLoader().load(experiment=str(config_path))
    arms = {
        "all_low": lambda spaces: [[0] for _ in spaces],
        "all_high": lambda spaces: [[space.n - 1] for space in spaces],
    }
    arm_results = {}
    for arm_name, build_actions in arms.items():
        env = StudyTelemetryWrapper(VVCEnv(dict(loaded.env_args)))
        with closing(env):
            env.reset()
            actions = build_actions(env.action_space)
            env.step(actions)
            arm_results[arm_name] = env.ledger[-1]

    report = {
        "schema_version": 1,
        "experiment_config": config_path.name,
        "system_name": loaded.env_args["system_name"],
        "arms": arm_results,
        "delta": {
            "v_mean_diff_pu": round(
                arm_results["all_high"]["v_mean"] - arm_results["all_low"]["v_mean"], 5
            ),
            "v_min_diff_pu": round(
                arm_results["all_high"]["v_min"] - arm_results["all_low"]["v_min"], 5
            ),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=STUDY_ROOT / "configs/study_vvc_13bus.yaml",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run_paired_control_check(args.config, args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
