"""IEEE 34/123 开放式 VVC 回归。两馈线独立报告，结果只与本馈线 hold 配对。"""

from evaluation.metrics import paired_comparison


PROTOCOL = "vvc-34-123-v1"
CASES = ("ieee34", "ieee123")
DAYS = (
    "sunny",
    "cloudy",
    "cloud_ramp",
    "evening_peak",
    "high_pv",
    "night",
    "load_imbalance",
    "light_load_high_pv",
)
SEED = 17


def _check_inputs(ledger, case):
    feeder = case["feeder"]
    if (
        ledger["system_name"] != case["system_ref"]
        or ledger["master_sha256"] != feeder["tracked_sha256"][feeder["master"]]
        or not ledger["model_sha256"]
        or ledger["split"] != "validation"
        or ledger["data_source"] != "synthetic"
        or ledger["data_seed"] != 2026
        or ledger["voltage_limits_pu"] != [0.95, 1.05]
        or ledger["voltage_basis"] != "phase_to_neutral"
    ):
        raise ValueError("回放输入偏离 VVC 基准协议")
    for i, (row, day) in enumerate(zip(ledger["episodes"], DAYS, strict=True)):
        if (
            row["scenario_id"] != f"validation_{i:03d}"
            or row["scenario"] != day
            or not row["scenario_sha256"]
            or row["horizon"] != 24
            or row["step_seconds"] != 3600
            or row["seed"] != SEED + i
        ):
            raise ValueError(f"VVC 验证日或时钟不一致：{day}")


def _complete(summary):
    steps = len(DAYS) * 24
    return (
        summary["complete_episodes"] == len(DAYS)
        and summary["total_steps"] == steps
        and summary["balance_valid_steps"] == steps
        and summary["voltage_valid_steps"] == steps
        and summary["loss_valid_steps"] == steps
        and summary["max_abs_balance_error_kw"] <= 0.05
    )


def run_suite(cases, *, evaluate, checkpoints=None, algo=None, backend=None):
    """从算例登记的当前实验入口运行。每个策略只求解一次，复用本算例的 hold 账本。"""
    checkpoints = checkpoints or {}
    if set(checkpoints) - set(CASES):
        raise ValueError("仅支持 ieee34 与 ieee123 的独立 checkpoint")
    ledgers = {}
    report = {
        "protocol": PROTOCOL,
        "split": "validation",
        "reset_seed": SEED,
        "reference": "hold",
        "complete": True,
        "cases": {},
    }
    for case_id in CASES:
        case = cases[case_id]
        entry = {
            "config": case["legacy_experiment"],
            "thermal_limits": case["scenario"]["line_thermal_limits"],
            "arms": {},
        }
        report["cases"][case_id] = entry
        options = {name: {"baseline": name} for name in ("hold", "voltage_rule", "native")}
        if case_id in checkpoints:
            options["checkpoint"] = {
                "checkpoint": checkpoints[case_id],
                "algo": algo,
                "backend": backend,
            }

        reference = None
        for name, args in options.items():
            ledger = evaluate(
                config_path=entry["config"],
                episodes=len(DAYS),
                seed=SEED,
                split="validation",
                **args,
            )
            _check_inputs(ledger, case)
            if reference is None:
                reference = ledger
            else:
                for key in ("model_sha256", "dataset_sha256", "action_schema_sha256", "engine"):
                    if ledger[key] != reference[key]:
                        raise ValueError(f"VVC 策略与 hold 的 {key} 不一致")
                ledger["baseline"], ledger["delta_vs_baseline"] = paired_comparison(
                    ledger["episodes"], reference["episodes"], "hold"
                )
            ledgers[(case_id, name)] = ledger
            complete = _complete(ledger["summary"])
            report["complete"] &= complete
            entry["arms"][name] = {
                "complete": complete,
                "ledger": f"{case_id}/{name}/eval_ledger.json",
                "summary": ledger["summary"],
                "delta_vs_hold": ledger["delta_vs_baseline"],
            }

    return report, ledgers
