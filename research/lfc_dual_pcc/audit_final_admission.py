"""Bind an existing terminal scientific report to the native admission witnesses. Read-only."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
from uuid import UUID

from . import native_admission_witness as gate
from .report_study import (METRICS, PANELS, PULSE_RAW_SHA256, PULSE_SHA256, QUIET_SHA256, REFERENCES,
                           decide_panel, digest_data, digest_file, number_cases, require)
from .study_design import DESIGN, read_design, scenario


OPERATIONS = {
    "isolated_native_worker.py": "3534967065e9cdc7aea94436a637f9d00aab0ad14a5a4b5003100d2844eae1ea",
    "native_admission_witness.py": "e3bb0cc4bf3313a041a961abfd0aa7ce9c5779312e8b92f9699ce7ccfe66d68d",
}
ORIGINAL_REPORTER = "db2df4a02963c9db58cb53b3d53ed8c00bf225c066a145fc44c507cacb3b9b14"
METRIC_LABELS = {
    "unserved_wh": "逐馈线计算后相加的正欠交电量",
    "net_unserved_wh": "按已分配指令汇总的系统净欠交电量",
    "net_droop_shortfall_wh": "按总下垂需求计算的系统净缺口电量",
    "unallocated_wh": "下垂需求中未分配的电量",
}
TEXT_COLUMNS = {"panel", "reference_arm", "disturbance_site", "limited_site", "draw_digest",
                "full_raw_sha256", "reference_raw_sha256", "full_recovery_status", "reference_recovery_status"}
FEEDER_COLUMNS = ("requested_wh", "delivered_wh", "unserved_wh", "peak_shortfall_kw", "voltage_min_pu",
                  "voltage_max_pu", "voltage_violation_s", "peak_loading_pu", "thermal_violation_s")


def checksum(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def named_rows(rows, keys, expected, label):
    index = {tuple(row[k] for k in keys): row for row in rows}
    require(len(rows) == len(index) and set(index) == expected, f"{label} 的登记范围或唯一性不符")
    return index


def chronological(a, b):
    # Monotonic clocks are comparable only within the same machine boot.
    require(a["unix_ns"] <= b["unix_ns"], "见证墙钟顺序不符")
    if (a["host"], a["boot_id"]) == (b["host"], b["boot_id"]):
        require(a["monotonic_ns"] <= b["monotonic_ns"], "同一次开机的见证单调时钟顺序不符")


def clock_window(witness):
    a, b = witness["verification_started"], witness["verified"]
    for stamp in (a, b):
        require(str(UUID(stamp["boot_id"])) == stamp["boot_id"] and bool(stamp["host"])
                and all(type(stamp[k]) is int and stamp[k] > 0 for k in ("pid", "unix_ns", "monotonic_ns")),
                "见证时间、主机或进程记录无效")
    require(all(a[k] == b[k] for k in ("pid", "boot_id", "host")), "同一次核验的主机、开机或进程不一致")
    chronological(a, b)
    return a, b


def empty(state):
    return (all(type(state[k]) is int and state[k] == 0 for k in ("case_directories", "native_files"))
            and type(state["idle_runner_locks"]) is int and state["idle_runner_locks"] >= 0)


def verify_witnesses(root, design, report):
    state = root / ".native-workers" / "admission-witness"
    global_record, global_sha = gate.read_witness(state / "global.json")
    source_files = dict(scientific=gate.SCIENTIFIC_FILES, operations=OPERATIONS)
    start, end = clock_window(global_record)
    require(global_record["source_files"] == source_files and Path(global_record["verified_root"]).is_absolute(),
            "全局见证源码或来历不符")
    panels = global_record["empty_panels"]
    require(set(panels) == set(PANELS) and all(empty(v) for v in panels.values()), "全局见证未记载两面板空场")
    cert = global_record["training"]
    cache = root / gate.ADMISSION
    actual_sha = digest_file(cache)
    admission = json.loads(cache.read_bytes())
    identity = dict(source_git=gate.SOURCE, design_sha256=gate.DESIGN_SHA256,
                    weights_sha256=design["joint_checkpoint_sha256"], reference_sha256=design["reference_sha256"])
    require(cert["official_sha256"] == cert["uncached_sha256"] == actual_sha and cert["admission"] == admission
            and admission["identity"] == identity and cert["method"] == "research.lfc_dual_pcc.await_training.admit"
            and cert["training_pairs"] == 1152 and cert["branches_per_pair"] == 2, "科学准入原件与独立准入复验不符")
    require(admission["frozen"] == report["frozen_heads"] and set(admission["frozen"]) == {"battery", "pv"}
            and all(checksum(v) for v in admission["frozen"].values()), "冻结快层摘要不符")
    entries = {}
    for panel in PANELS:
        for arm in design["evaluation_arms"]:
            for seed in design["seed_ids"]:
                name = f"{panel}-{arm}-{seed}.json"
                record, sha = gate.read_witness(state / name)
                a, b = clock_window(record)
                if a != start:
                    chronological(end, a)
                chronological(end, b)
                expected = dict(panel=panel, arm=arm, seed=seed, global_sha256=global_sha, uncached_admission_sha256=actual_sha)
                require(record["entry"] == expected and record["source_files"] == source_files
                        and Path(record["verified_root"]).is_absolute() and empty(record["empty_entry"]),
                        f"{name} 的全局指纹、源码或本组空场不符")
                entries[(panel, arm, seed)] = dict(filename=name, sha256=sha, verification_started=a, verified=b)
    require({p.name for p in state.glob("*.json")} == {"global.json", *(v["filename"] for v in entries.values())},
            "准入目录含未登记的见证")
    require(gate.receipt_chain(root / "train", design) == cert["receipt_chain_sha256"], "1152份训练收据原始字节链与准入不符")
    return cert, global_sha, entries


def launch_lane(argv):
    # The wrapper forwards these options with one value each, in any CLI order.
    positions, values = [], iter(argv)
    for arg in values:
        if arg in ("--out", "--ieee37", "--reference", "--weights", "--until"):
            require(next(values, None) is not None, "运行器参数缺值")
        elif not arg.startswith("--"):
            positions.append(arg)
        else:
            require("=" in arg and arg.split("=", 1)[0] in ("--out", "--ieee37", "--reference", "--weights", "--until"),
                    f"未登记的运行器参数 {arg}")
    require(len(positions) == 3, "运行器入口位置参数不符")
    return positions[0], positions[1], int(positions[2])


def verify_start_clocks(root, entries):
    observations = {lane: [] for lane in entries}
    locks = set()
    waiting_keys = set()
    for launch_dir in (root / ".native-workers").glob("launch-*"):
        launch_file = launch_dir / "launch.json"
        if not launch_file.is_file():
            require(not any(launch_dir.glob("attempt-*/native-start-*.jsonl")), f"原生启动日志缺少运行器来源 {launch_dir}")
            continue
        launch = json.loads(launch_file.read_bytes())
        lane = launch_lane(launch["argv"])
        if lane[0] == "train":
            continue
        require(lane in entries, f"未登记的留出运行器 {lane}")
        pid = launch["driver_pid"]
        for log in launch_file.parent.glob("attempt-*/native-start-*.jsonl"):
            require(launch["source"] == gate.SOURCE and launch["wrapper_sha256"] == OPERATIONS["isolated_native_worker.py"],
                    f"留出运行器版本不符 {launch_file}")
            with log.open(encoding="utf-8") as stream:
                stages = [json.loads(line) for line in stream]
            require(bool(stages) and [s["stage"] for s in stages] == ["waiting", "acquired", "released"][:len(stages)]
                    and all(s["worker_pid"] == pid and s["branch"] == 0 for s in stages)
                    and all(a["monotonic_ns"] <= b["monotonic_ns"] for a, b in zip(stages, stages[1:])),
                    f"原生启动日志的阶段、分支或进程不符 {log}")
            wait = stages[0]
            require(all(type(wait[k]) is int and wait[k] > 0 for k in ("wall_ns", "monotonic_ns", "lock_inode"))
                    and type(wait["lock_device"]) is int and Path(wait["lock_path"]).is_absolute(), f"原生启动时钟或锁无效 {log}")
            locks.add((wait["lock_path"], wait["lock_device"], wait["lock_inode"]))
            key = (pid, wait["wall_ns"], wait["monotonic_ns"])
            require(key not in waiting_keys, f"重复的原生启动日志 {log}")
            waiting_keys.add(key)
            worker = json.loads((log.parent / f"worker-{pid}.json").read_bytes())
            require(worker["role"] == "driver" and worker["worker_pid"] == pid and 0 < worker["created_ns"] <= wait["wall_ns"],
                    f"运行器进程记录与原生时钟不符 {log}")
            observations[lane].append((wait, worker["created_ns"], log,
                                       any(s["stage"] == "released" and s.get("cause") == "first_hold" for s in stages)))
    require(len(locks) == 1, "留出原生启动日志无法对应同一初始化锁")
    checks = []
    for lane, runs in observations.items():
        require(sum(held for _, _, _, held in runs) >= 18, f"{lane} 已写入首保持段的原生启动日志不足18份")
        wait, created, path, _ = min(runs, key=lambda item: item[0]["wall_ns"])
        entry, began = entries[lane]["verified"], entries[lane]["verification_started"]
        require(entry["unix_ns"] <= wait["wall_ns"], f"{lane} 首个原生等待早于该组准入")
        native_boot = wait.get("boot_id")
        matches = {p.parent for w, c, p, _ in runs
                   if w["worker_pid"] == entry["pid"] and c <= began["unix_ns"] <= w["wall_ns"]}
        same_attempt = wait["worker_pid"] == entry["pid"] and created <= began["unix_ns"] and matches == {path.parent}
        if native_boot is not None:
            require(str(UUID(native_boot)) == native_boot, f"{lane} 原生日志开机标识无效")
            comparable = native_boot == entry["boot_id"]
            clock_basis = "native_recorded_boot" if comparable else "different_boot_wall_clock_only"
        else:
            comparable = same_attempt
            clock_basis = ("matching_driver_attempt_no_native_boot_id" if comparable
                           else "unverified_boot_after_restart_wall_clock_only")
        if comparable:
            require(entry["monotonic_ns"] <= wait["monotonic_ns"], f"{lane} 首个原生等待的单调时钟早于准入")
        checks.append(dict(panel=lane[0], arm=lane[1], seed=lane[2], admission_boot_id=entry["boot_id"],
                           native_recorded_boot_id=native_boot, clock_basis=clock_basis, waiting_wall_ns=wait["wall_ns"],
                           waiting_monotonic_ns=wait["monotonic_ns"], first_waiting_log=str(path.relative_to(root)),
                           first_waiting_log_sha256=digest_file(path), native_starts=len(runs)))
    return checks


def verify_units(root, design, report, cert):
    from .heterogeneous_feeders import PINS37
    from .run_study import read_receipt

    admission = cert["admission"]
    registered = {(a, s) for a in design["learning_arms"] for s in design["seed_ids"]}
    keys = ("arm", "seed")
    ends = named_rows(cert["training_ends"], keys, registered, "全局训练终点")
    histories = named_rows(admission["histories"], keys, registered, "官方训练终点")
    reported = named_rows(report["training"], keys, registered, "原报告训练终点")
    index, evaluation = hashlib.sha256(), {}
    for seed in design["seed_ids"]:
        for arm in design["evaluation_arms"]:
            common = dict(**admission["identity"], arm=arm, seed=seed, ieee37_sha256=PINS37["ieee37.dss"])
            previous, head = design["joint_checkpoint_sha256"], None
            for split in (("train", *PANELS) if arm != "rule" else PANELS):
                count = number_cases(design, split)
                run = root / split / arm / str(seed)
                for i in range(count):
                    case = scenario(design, split, i, seed)
                    identity = dict(**common, case=case, parent_sha256=previous)
                    receipt = read_receipt(run / f"{i:04d}", identity)
                    require(receipt["frozen"] == admission["frozen"], f"{run}/{i:04d} 冻结摘要不符")
                    index.update(digest_data([identity, receipt["raw_hashes"], receipt["checkpoint_sha256"]]).encode())
                    if split == "train":
                        previous = receipt["checkpoint_sha256"]
                    else:
                        require(receipt["checkpoint_sha256"] is None, f"{run}/{i:04d} 留出权重发生更新")
                        raw = run / f"{i:04d}" / "native.jsonl.gz"
                        with gzip.open(raw, "rb") as stream:
                            manifest = json.loads(stream.readline())
                            last = b""
                            for last in stream:
                                pass
                        tail = json.loads(last)
                        require(manifest["phase"] == "manifest" and manifest["identity"] == identity
                                and manifest["frozen"] == admission["frozen"] and manifest["branch"] == 0
                                and tail["phase"] == "complete" and tail["metrics"] == receipt["metrics"]
                                and manifest["model_before"] == tail["model_after"] == receipt["model_before"] == receipt["model_after"],
                                f"{run}/{i:04d} 的原生末帧计分或冻结权重与收据不符")
                        evaluation[split, arm, seed, i] = receipt
                if split == "train":
                    head = previous
                    seal, audit, official = ends[arm, seed], reported[arm, seed], histories[arm, seed]
                    require(head == seal["final_checkpoint_sha256"] == official["final_checkpoint_sha256"]
                            == audit["final_checkpoint_sha256"] and seal["complete_sha256"] == digest_file(run / "complete.json")
                            and (audit["updates"], audit["native_episodes"], audit["slow_decisions"], audit["optimizer_steps"])
                            == (128, 256, 2048, 512), f"{arm}/{seed} 的训练终点或预算不符")
                marker = json.loads((run / "complete.json").read_bytes())
                require(marker == dict(**common, split=split, episodes=count, frozen=admission["frozen"],
                                       final_training_checkpoint=head), f"{run} 的完成收据不符")
    require(index.hexdigest() == report["audited_episode_index_sha256"], "原审计的原生回合索引与原件不符")
    return evaluation


def csv_value(key, value):
    if key in TEXT_COLUMNS:
        return value
    if value == "":
        return None
    if value in ("True", "False"):
        return value == "True"
    if key in ("seed", "case_index", "limit_start", "limit_stop", "first_changed_local_request_slot"):
        return int(value)
    value = float(value)
    require(math.isfinite(value), f"逐对表 {key} 含非有限数")
    return value


def column_scope(headings, sites):
    bound = {*TEXT_COLUMNS, "seed", "case_index", "load_kw", "limit_start", "limit_stop", "event_write_s", "event_release_s"}
    for side in ("full", "reference"):
        bound.update(side + "_" + k for k in ("recovery_s", "nadir_time_s"))
    for side in ("full", "reference", "delta"):
        bound.update(side + "_" + k for k in METRICS)
        bound.update(f"{site}_{side}_{k}" for site in sites for k in FEEDER_COLUMNS)
    aggregate = {"allocations_changed", "pcc_changed_above_0_005kw", "frequency_trace_changed",
                 "frequency_max_abs_difference_hz", "full_nadir_precedes_effect", "reference_nadir_precedes_effect",
                 *(f"{site}_peak_delivery_difference_kw" for site in sites)}
    return dict(checked_against_design_receipts_or_native_final_frame=sorted(bound),
                checked_against_published_aggregates_only=sorted(aggregate),
                original_scientific_audit_only=sorted(set(headings) - bound - aggregate),
                original_scientific_audit=dict(module="research.lfc_dual_pcc.report_study",
                                              registered_revision="71c4948e66dc5c9b49aba7880706823fb5dae036",
                                              reporter_sha256=ORIGINAL_REPORTER,
                                              detail="传感器差值、首个可能主网效应等物理诊断沿用原审计。本次保留完整报告和逐对表的原字节指纹。"))


def verify_pairs(data, design, report, episodes):
    from .study_policy import keyed_uniform
    from .three_ports import configuration

    with io.StringIO(data.decode("utf-8"), newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        headings = reader.fieldnames or []
        require(len(set(headings)) == len(headings) and bool(headings), "配对表列重复或缺失")
        rows = []
        for values in reader:
            require(None not in values and None not in values.values(), "配对表行字段数不符")
            rows.append({k: csv_value(k, v) for k, v in values.items()})
    expected = {(p, r, s, i) for p in PANELS for r in REFERENCES for s in design["seed_ids"]
                for i in range(number_cases(design, p))}
    pairs = named_rows(rows, ("panel", "reference_arm", "seed", "case_index"), expected, "324行逐对表")
    cfg = configuration()
    streams = {}
    for panel in PANELS:
        for seed in design["seed_ids"]:
            for i in range(number_cases(design, panel)):
                draw_seed = scenario(design, panel, i, seed)["episode_seed"]
                draws = [[slot, site, role, keyed_uniform(draw_seed, slot, site, role)]
                         for slow in cfg["window_slots"] for slot in range(slow + 1, slow + cfg["slow_s"] + 1)
                         for site in sorted(cfg["sites"]) for role in ("battery", "pv")]
                require(len(draws) == 96, "冻结快层登记抽样数不符")
                streams[panel, seed, i] = digest_data(draws)
    for (panel, ref, seed, i), row in pairs.items():
        case = scenario(design, panel, i, seed)
        require(row["load_kw"] == case["event"]["kw"] and all(row[k] == case[k] for k in
                ("disturbance_site", "limited_site", "limit_start", "limit_stop")), "逐对表工况与预注册场景不符")
        require(streams[panel, seed, i] == row["draw_digest"],
                "同一工况的配对快层抽样索引不符")
        for side, arm in (("full", "full"), ("reference", ref)):
            receipt = episodes[panel, arm, seed, i]
            metrics = receipt["metrics"]
            require(row[side + "_raw_sha256"] == receipt["raw_hashes"]["native.jsonl.gz"]
                    and metrics["constraint_coverage_complete"] is True and metrics["dispatch_verified"] is True,
                    f"逐对表与 {panel}/{arm}/{seed}/{i:04d} 原生文件或覆盖不符")
            for k in (*METRICS, "recovery_status", "recovery_s", "nadir_time_s"):
                require(row[side + "_" + k] == metrics[k], f"逐对表 {side}_{k} 与原始计分不符")
            require(all(row[k] == metrics[k] for k in ("event_write_s", "event_release_s")), "配对事件时刻不符")
            for site in design["sites"]:
                for k in FEEDER_COLUMNS:
                    require(row[f"{site}_{side}_{k}"] == metrics["per_feeder"][site][k], f"逐对表 {site}/{side}/{k} 不符")
        for prefix, fields in [("", METRICS), *((site + "_", FEEDER_COLUMNS) for site in design["sites"])]:
            for k in fields:
                require(row[prefix + "delta_" + k] == row[prefix + "full_" + k] - row[prefix + "reference_" + k],
                        f"逐对表 {prefix}delta_{k} 差值不符")
    panels = {panel: decide_panel(rows, design, panel) for panel in PANELS}
    passed = {r: all(p[r]["passed"] for p in panels.values()) for r in REFERENCES}
    require(panels == report["panels"] and passed == report["benchmark_passed"], "逐对表与原报告面板汇总或判据不符")
    require(report["ablations"] == {"without_counterfactual": {"data_arm": "ppo", "passed": passed["ppo"]},
                                   "without_delivery_feedback": {"data_arm": "no_feedback", "passed": passed["no_feedback"]}},
            "消融对应关系不符")
    require(report["status"] == ("supported" if passed["rule"] and passed["ppo"] else "not_supported"),
            "原报告结论与已核对的两个面板不符")
    return len(rows), column_scope(headings, design["sites"])


def audit(root, report_dir):
    try:
        root, report_dir = Path(root), Path(report_dir)
        result_path, pairs_path = report_dir / "report.json", report_dir / "pairs.csv"
        report_bytes = result_path.read_bytes()
        report = json.loads(report_bytes)
        require(report.get("status") in ("supported", "not_supported") and report.get("issues") == [],
                "原生终态审计尚未形成完整结论")
        design = read_design()
        require(report["schema"] == 1 and report["execution_git"] == gate.SOURCE
                and digest_file(DESIGN.with_name("report_study.py")) == ORIGINAL_REPORTER
                and digest_file(DESIGN) == gate.DESIGN_SHA256 == report["design_sha256"]
                and report["joint_checkpoint_sha256"] == design["joint_checkpoint_sha256"], "原报告源码、设计或联合权重不符")
        require(report["inventory"] == dict(expected_units=1584, expected_native_trajectories=2736,
                                           present_file_sets=1584, gaps={}), "原报告的登记盘点未闭合")
        calibration = report["sensor_calibration"]
        require(report["quiet_sha256"] == QUIET_SHA256 and calibration["pulse_sha256"] == PULSE_SHA256
                and calibration["raw_pulse_sha256"] == PULSE_RAW_SHA256 and calibration["sites"] == design["sites"]
                and set(report["holdout_sensor_residuals"]) == set(design["sites"]), "原报告的三站校准来源或测量汇总不齐")
        cert, global_sha, entries = verify_witnesses(root, design, report)
        clocks = verify_start_clocks(root, entries)
        episodes = verify_units(root, design, report, cert)
        pair_bytes = pairs_path.read_bytes()
        n, scope = verify_pairs(pair_bytes, design, report, episodes)
        require(gate.receipt_chain(root / "train", design) == cert["receipt_chain_sha256"]
                and digest_file(result_path) == gate.digest(report_bytes) and digest_file(pairs_path) == gate.digest(pair_bytes),
                "离线核对期间训练收据、原审计或逐对表发生变化")
        return dict(status=report["status"], report_sha256=gate.digest(report_bytes), pairs_sha256=gate.digest(pair_bytes),
                    global_witness_sha256=global_sha, receipt_chain_sha256=cert["receipt_chain_sha256"],
                    training_ends=cert["training_ends"], frozen_heads=report["frozen_heads"],
                    admission_entries=list(entries.values()), first_native_start_clocks=clocks,
                    native_clock_warnings={k: sum(c["clock_basis"] == k for c in clocks) for k in
                                           ("matching_driver_attempt_no_native_boot_id", "unverified_boot_after_restart_wall_clock_only",
                                            "different_boot_wall_clock_only")},
                    heldout_trajectories=len(episodes), paired_rows=n, report_publication_wall_time=None,
                    audited_episode_index_sha256=report["audited_episode_index_sha256"], metric_labels=METRIC_LABELS,
                    paired_column_verification=scope)
    except (AttributeError, EOFError, KeyError, IndexError, OSError, RuntimeError, TypeError, ValueError, csv.Error, ImportError) as error:
        return dict(status="incomplete", issues=[str(error)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--report-dir", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.root, args.report_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    return 2 if result["status"] == "incomplete" else 0


if __name__ == "__main__":
    raise SystemExit(main())
