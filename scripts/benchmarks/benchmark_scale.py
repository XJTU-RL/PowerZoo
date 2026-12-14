"""规模基准：分算例记录构造/编译/探测/潮流/读取/动作/观测/推理/日志耗时与内存。

对每个算例构造正式环境（与训练同一装配路径），跑固定动作 N 步，按会话
timings 埋点（init.copy/sha256/context、reset.compile/connections/discover/
topology、step.apply/probe/solve/branch_state/read_state）分解耗时；观测构造
与奖励/日志为步内其余部分；策略推理用固定 MLP 前向量级（2×64 隐层）作为
参考。峰值内存 ru_maxrss（进程单调）。结果写 JSON 并打印表。

    python scripts/benchmarks/benchmark_scale.py --cases 34Bus_PV 9500Node UKMVLV_HVUG SMARTDS_P4UDT4 --steps 12

口径：单进程顺序量测；固定动作不含学习；耗时供优化前后对照，不是训练吞吐。
"""

from contextlib import closing
from pathlib import Path
import argparse
import json
import platform
import sys
import time

try:
    import resource
except ImportError:
    resource = None

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

CASE_PRESETS = {
    "34Bus_PV": {
        "family": "der_vvc",
        "system_ref": "34Bus_PV",
        "values": {"env": {"max_episode_steps": 200}},
    },
    "9500Node": {
        "family": "vvc",
        "system_ref": "9500Node",
        "values": {"env": {"observation_neighborhood": 2}},
    },
    "9500Node_light": {
        "family": "vvc",
        "system_ref": "9500Node",
        "values": {"env": {"observation_neighborhood": 2, "light_state_read": True}},
    },
    "UKMVLV_HVUG_light": {
        "family": "vvc",
        "system_ref": "UKMVLV_HVUG",
        "values": {"env": {"observation_neighborhood": 2, "light_state_read": True}},
    },
    "9500Node_full_obs": {
        "family": "vvc",
        "system_ref": "9500Node",
        "values": {"env": {}},
    },
    "UKMVLV_HVUG": {
        "family": "vvc",
        "system_ref": "UKMVLV_HVUG",
        "values": {"env": {"observation_neighborhood": 2}},
    },
    "SMARTDS_P4UDT4": {
        "family": "der_vvc",
        "system_ref": "SMARTDS_P4UDT4",
        "values": {
            "env": {
                "pv_control_mode": "rl",
                "pv_plan": "none",
                "data": {"step_seconds": 900},
                "observation_neighborhood": 2,
                "max_episode_steps": 96,
            }
        },
    },
    "SMARTDS_RDT1534": {
        "family": "der_vvc",
        "system_ref": "SMARTDS_RDT1534",
        "values": {
            "env": {
                "pv_control_mode": "rl",
                "pv_plan": "none",
                "data": {"step_seconds": 900},
                "observation_neighborhood": 2,
                "max_episode_steps": 96,
            }
        },
    },
}


def _win_peak_rss_bytes():
    import ctypes
    from ctypes import wintypes

    class _ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.windll.kernel32
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    handle = kernel32.GetCurrentProcess()
    get_info = getattr(kernel32, "K32GetProcessMemoryInfo", None)
    if get_info is None:
        get_info = ctypes.windll.psapi.GetProcessMemoryInfo
    get_info.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    get_info.restype = wintypes.BOOL
    if not get_info(handle, ctypes.byref(counters), counters.cb):
        return None
    return int(counters.PeakWorkingSetSize)


def _peak_rss_gb():
    if resource is not None:
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(raw / 1024**3 if sys.platform == "darwin" else raw / 1024 / 1024, 3)
    if sys.platform == "win32":
        raw = _win_peak_rss_bytes()
        return round(raw / 1024**3, 3) if raw is not None else None
    return None


def _reference_policy_latency(obs_dim, act_dim, agents, runs=20):
    """固定 MLP 前向的参考推理耗时（ms/步，全部智能体一次 batch）。"""
    import torch

    torch.set_num_threads(1)
    net = torch.nn.Sequential(
        torch.nn.Linear(obs_dim, 64), torch.nn.Tanh(),
        torch.nn.Linear(64, 64), torch.nn.Tanh(),
        torch.nn.Linear(64, act_dim),
    ).eval()
    batch = torch.zeros(agents, obs_dim)
    with torch.no_grad():
        for _ in range(3):
            net(batch)
        started = time.perf_counter()
        for _ in range(runs):
            net(batch)
    return (time.perf_counter() - started) / runs * 1000


def _baseline_actions(env):
    import numpy as np

    actions = []
    for space in env.action_space:
        if space.__class__.__name__ == "Discrete":
            actions.append(int(space.n // 2))
        else:
            actions.append(np.zeros(space.shape, dtype=np.float32))
    return actions


def _mean(values):
    valid = [v for v in values if v is not None]
    return sum(valid) / max(len(valid), 1)


def exclusive_step_ms(step_breakdown):
    """互斥分段均值：read_state 内嵌 branch_state 子段，双计须去重。

    session 计时保留父子包含口径（read_state 包含 branch_state）；
    聚合时把 branch_state 从 read_state 中拆出，五段互斥——分段和
    才能与墙钟同口径比较（复审 4d8af3b5：9500 full 分段和 392.845ms
    超墙钟 295.967ms，即 read 204.990 含 branch 145.897 被双计）。
    """
    exclusive = {key: _mean(values) for key, values in step_breakdown.items()}
    branch = exclusive.get("step.branch_state")
    if branch:
        exclusive["step.read_state"] = exclusive.get("step.read_state", 0.0) - branch
    return exclusive


def step_residual(total_ms, exclusive_sum_ms):
    """墙钟减互斥分段和：保留原始余量（可为负），负值超阈值时显式诊断。

    不得用 max(other, 0) 钳零掩盖不守恒（复审 4d8af3b5 点名）；负余量
    说明仍有分段被双计或漏计，返回诊断字符串供报告呈现。
    """
    residual = total_ms - exclusive_sum_ms
    if residual < 0 and abs(residual) > 0.05 * max(total_ms, 1e-9):
        return residual, (
            f"分段和{exclusive_sum_ms:.3f}ms 超墙钟{total_ms:.3f}ms "
            f"{abs(residual):.3f}ms（>{5:.0f}%）：存在被双计或漏计的分段"
        )
    return residual, None


def run_case(case, steps):
    from utils.config_pipeline import ConfigLoader
    from utils.envs_tools import make_power_env

    preset = CASE_PRESETS[case]
    started = time.perf_counter()
    cfg = ConfigLoader().load(
        "happo", preset["family"], system_ref=preset["system_ref"], values=preset["values"]
    )
    with closing(make_power_env(preset["family"], cfg.env_args, 0, 0)) as env:
        return _measure(env, case, steps, time.perf_counter() - started)


def _measure(env, case, steps, construct_s):
    core = env.env
    circuit = core.circuit
    construct_timings = dict(circuit.timings)
    nodes = circuit.native.NumNodes
    buses = circuit.native.NumBuses
    agents = len(core.action_space)
    obs, _, _ = env.reset()
    obs_dim = int(obs[0].shape[0])
    reset_timings = {
        k: v - construct_timings.get(k, 0.0) for k, v in circuit.timings.items()
    }

    actions = _baseline_actions(env)
    # 步进计时：每步记录 timings 增量与总耗时。
    keys = (
        "step.apply", "step.probe", "step.solve",
        "step.branch_state", "step.read_state",
    )
    step_totals, step_breakdown = [], {k: [] for k in keys}
    failure = None
    for index in range(steps):
        before = dict(circuit.timings)
        t0 = time.perf_counter()
        try:
            _, _, _, dones, infos, _ = env.step(actions)
        except Exception as error:
            failure = f"{type(error).__name__}: {error}"
            break
        elapsed_ms = (time.perf_counter() - t0) * 1000
        info = infos[0]
        if info.get("physical_failure") or not info.get("dss_converged"):
            failure = info.get("failure_reason") or "未确认潮流收敛"
            break
        if all(dones) and index + 1 < steps:
            failure = "回合提前结束，未达到请求步数"
            break
        step_totals.append(elapsed_ms)
        for key in keys:
            step_breakdown[key].append(circuit.timings.get(key, 0) - before.get(key, 0))
        if index == 0:
            # 首步含观测空间构建等一次性开销，单独标记不纳入均值。
            step_totals[-1] = None
            for key in keys:
                step_breakdown[key][-1] = None

    valid_totals = [t for t in step_totals if t is not None]
    if failure or not valid_totals:
        return {
            "case": case,
            "error": failure or "没有预热后的有效步",
            "steps_measured": len(valid_totals),
            "step_failures": int(failure is not None),
            "step_total_ms": None,
        }
    session_ms = {
        key: round(value, 3)
        for key, value in exclusive_step_ms(step_breakdown).items()
    }
    mean_total = sum(valid_totals) / len(valid_totals)
    other_ms, timing_anomaly = step_residual(mean_total, sum(session_ms.values()))
    act_dim = 2 if any(s.__class__.__name__ == "Box" for s in core.action_space) else 1
    policy_ms = _reference_policy_latency(obs_dim, act_dim, max(agents, 1))
    result = {
        "case": case,
        "nodes": nodes,
        "buses": buses,
        "agents": agents,
        "obs_dim": obs_dim,
        "steps_measured": len(valid_totals),
        "step_failures": 0,
        "construct_s": round(construct_s, 3),
        "construct_timings_ms": {k: round(v, 1) for k, v in construct_timings.items()},
        "reset_timings_ms": {k: round(v, 1) for k, v in reset_timings.items() if v > 0.05},
        "step_total_ms": round(mean_total, 3),
        # 互斥口径：read_state 不含 branch_state（该子段单列）。
        "step_session_ms": session_ms,
        # 原始余量，可为负；不守恒时 step_timing_anomaly 给出诊断。
        "step_observation_reward_logging_ms": round(other_ms, 3),
        "step_timing_anomaly": timing_anomaly,
        "reference_policy_forward_ms": round(policy_ms, 3),
        "peak_rss_gb": _peak_rss_gb(),
    }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", nargs="+", default=["34Bus_PV", "9500Node", "UKMVLV_HVUG", "SMARTDS_P4UDT4"]
    )
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    if args.steps < 2:
        parser.error("--steps 至少为 2，首步只用于预热")

    report = {
        "host": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": __import__("os").cpu_count(),
        },
        "method": {
            "timer": "time.per_counter 会话埋点 + 步外层计时；首步一次性开销剔除",
            "policy": "固定 2×64 MLP 前向参考（非实际策略网络）",
            "note": "固定动作顺序量测，非训练吞吐；内存为进程单调峰值",
        },
        "cases": {},
    }
    for case in args.cases:
        print(f"== {case} ==", flush=True)
        try:
            result = run_case(case, args.steps)
        except Exception as error:
            result = {"case": case, "error": f"{type(error).__name__}: {error}"}
        report["cases"][case] = result
        print(json.dumps(result, ensure_ascii=False))

    output = (
        Path(args.output)
        if args.output
        else ROOT / "results/validation/external/scale_benchmark.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=1, default=str) + "\n",
        encoding="utf-8",
    )
    print(f"输出：{output}")
    return int(any("error" in case for case in report["cases"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
