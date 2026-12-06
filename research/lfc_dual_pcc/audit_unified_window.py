"""Compare the two native 26 s priority arms with the archived development trace."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from .driver import dump, sha
from .replay_unified_window import ORIGINAL_RAW, PHASES, SOURCE
from .unified_marl import allocation_choices


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(rows):
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def audit(original, pair):
    require(sha(original) == ORIGINAL_RAW, "wrong original trace")
    def load(path):
        return [json.loads(line) for line in path.read_text().splitlines()]
    initial = load(original)
    arms = ["baseline", "priority-B"]
    raws, hashes = [], {}
    for arm in arms:
        path = pair / arm / "raw.jsonl"
        raw = load(path)
        hashes[arm] = sha(path)
        require(hashes[arm] == json.loads((path.parent / "summary.json").read_bytes())["raw_sha256"],
                "trace checksum")
        require(raw[0]["arm"] == arm and raw[0]["git"] == SOURCE and raw[0]["key"] == initial[0]["key"]
                and raw[0]["event"] == initial[0]["event"] and raw[0]["before"] == initial[0]["before"]
                and raw[-1]["phase"] == "complete" and raw[-1]["after"] == raw[0]["before"], "behavior provenance")
        raws.append(raw)
    require(raws[0][0]["harness_sha256"] == raws[1][0]["harness_sha256"], "harness mismatch")
    def events(raw, phase):
        return [r for r in raw if r["phase"] == phase]
    def native_rows(raw):
        return [r for r in raw if r["phase"] in PHASES]
    reference = native_rows(initial)
    require(native_rows(raws[0]) == reference, "baseline failed to reproduce original")
    def prefix(raw):
        rows = native_rows(raw)
        boundary = next(i for i, r in enumerate(rows) if r["phase"] == "dispatch" and r["sequence"] == 26)
        return rows[:boundary]
    prefixes = [prefix(raw) for raw in (initial, *raws)]
    require(prefixes[0] == prefixes[1] == prefixes[2], "different pretreatment trajectory")

    def keyed(raw, phase, field):
        return {r[field]: r for r in events(raw, phase)}
    draws = [events(raw, "draw") for raw in raws]
    require(len(draws[0]) == len(draws[1]) == 72, "draw count")
    rng_fields = ("head", "site", "slot", "command", "rng_before", "rng_after")
    stream = [[tuple(d[k] for k in rng_fields) for d in arm] for arm in draws]
    require(stream[0] == stream[1], "per-sample random stream changed")
    for arm, records in zip(arms, draws, strict=True):
        for d in records:
            target = arm == "priority-B" and d["slot"] == 26 and d["head"] == "master"
            require((d["sampled"] == 0 and d["executed"] == 1) if target else d["executed"] == d["sampled"],
                    "intervention on wrong sample")
    commands = [keyed(r, "dispatch", "sequence") for r in raws]
    holds = [keyed(r, "hold", "slot") for r in raws]
    reports = [keyed(r, "telemetry", "sequence") for r in raws]
    start, alt = [c[26] for c in commands]
    require(start["ids"] == alt["ids"] == ["A", "B"] and start["favored"] == "A" and alt["favored"] == "B",
            "wrong priority")
    require({k: v for k, v in start.items() if k not in ("favored", "data")} ==
            {k: v for k, v in alt.items() if k not in ("favored", "data")}, "pre-action state or timing changed")
    choices, allowed = allocation_choices(start["caps_kw"], start["demand_kw"])
    require(allowed == [True, True, False], "both priority options must be feasible")
    for idx, c in enumerate((start, alt)):
        require(c["data"] == dict(zip(c["ids"], choices[idx])) and choices[idx] != choices[-1], "wrong dispatch")
    require(all(start["data"][s] != alt["data"][s] for s in start["ids"]), "no physical target contrast")
    require(all(holds[0][k] == holds[1][k] and reports[0][k] == reports[1][k] for k in range(20, 27)),
            "physical/report divergence before effective hold")
    require([(k, h["event_kw"]) for k, h in holds[0].items()] == [(k, h["event_kw"]) for k, h in holds[1].items()],
            "different disturbance")
    for phase, field in (("native_frequency", "samples"), ("physical_native", "p_kw"), ("physical_native", "q_kvar")):
        for a, b in zip(events(raws[0], phase), events(raws[1], phase), strict=True):
            require([r for r in a[field] if r[0] < start["effective"]] ==
                    [r for r in b[field] if r[0] < start["effective"]], "different pre-effective native samples")

    fast_draws = []
    for a, b in zip(*draws, strict=True):
        if a["head"] != "master" and a["slot"] in (27, 28):
            fast_draws.append(dict(head=a["head"], site=a["site"], slot=a["slot"],
                                   baseline_prob=a["probabilities"], alternative_prob=b["probabilities"],
                                   baseline_action=a["executed"], alternative_action=b["executed"]))
    rows, slow = [], []
    for i, arm in enumerate(arms):
        sensors = keyed(raws[i], "sensor_means", "port")
        for k in (27, 28):
            h = holds[i][k]
            consumer = next(f for f in holds[i].values() if f["used_slot"] == k)
            require(start["effective"] <= h["write_s"] < start["expiry"], "command outside validity")
            for site in start["ids"]:
                data, actual = reports[i][k]["data"][site], h["actual"][site]
                require(data["consumed_command"] == 26 and h["request"][site] == commands[i][26]["data"][site]
                        and data["consumed_request_kw"] == h["request"][site] and data["action"] == actual["action"]
                        and h["pcc"][site] == [data["p_kw"], data["q_kvar"]]
                        and h["delivered"][site] == data["delivered_kw"], "device/PCC/command join")
                meter = sensors[site]["means"]
                measured = meter[consumer["slot"] - 20]
                rows.append(dict(arm=arm, site=site, slot=k, write_s=h["write_s"], end_s=h["end_s"],
                                 effective_target_kw=h["request"][site], device_action=actual["action"],
                                 battery_terminal_kw=actual["battery_kw"], pv_terminal_kw=actual["pv_kw"],
                                 delivered_kw=h["delivered"][site], pcc_import_kw_kvar=h["pcc"][site],
                                 pcc_delta_import_vs_slot20=[v - base for v, base in zip(h["pcc"][site], holds[i][20]["pcc"][site])],
                                 receiver_slot=consumer["slot"], receiver_write_s=consumer["write_s"],
                                 receiver_tail_mean_kw_kvar=measured,
                                 receiver_delta_vs_pre_event=[v - (meter[0][j] + meter[1][j]) / 2 for j, v in enumerate(measured)],
                                 report_arrival_s=reports[i][k]["arrival"]))
        for k, latest, history in ((28, 26, [25, 26]), (30, 28, [27, 28])):
            cmd = commands[i][k]
            if k == 28:
                require(reports[i][27]["arrival"] >= cmd["sampled"], "treated report already arrived at 28 s")
            require(cmd["report"] == latest and cmd["completed_slots"] == history
                    and all(reports[i][j]["arrival"] < cmd["sampled"] for j in [latest, *history]), "causal window join")
            for site, x in zip(cmd["ids"], cmd["inputs"], strict=True):
                d = reports[i][latest]["data"][site]
                signed = d["consumed_request_kw"] - d["delivered_kw"]
                short = sum(max(0., holds[i][j]["request"][site] - holds[i][j]["delivered"][site]) for j in history) / 2
                require(math.isclose(x[10] * 10, signed, abs_tol=1.e-5)
                        and math.isclose(x[15] * 10, short, abs_tol=1.e-5), "actor shortfall feature mismatch")
                slow.append(dict(arm=arm, site=site, decision_s=cmd["sampled"], report_slot=latest,
                                 report_command=d["consumed_command"], report_arrival_s=reports[i][latest]["arrival"],
                                 signed_latest_shortfall_kw=signed, completed_slots=history,
                                 mean_positive_shortfall_kw=short))
    paired = list(zip(rows[:4], rows[4:], strict=True))
    def max_delta(field):
        return max(abs(y - x) for a, b in paired for x, y in zip(a[field], b[field], strict=True))
    require(all(a["site"] == b["site"] and a["slot"] == b["slot"] for a, b in paired), "unpaired meters")
    return dict(source=SOURCE, original_raw_sha256=ORIGINAL_RAW, arm_raw_sha256=hashes,
                frozen_behavior=initial[0]["before"], harness_sha256=raws[0][0]["harness_sha256"],
                full_baseline_matched_rows=len(reference), pre_dispatch_matched_rows=len(prefixes[0]),
                pre_dispatch_sha256=digest(prefixes[0]), identical_pre_effective_hold_slots=list(range(20, 27)),
                identical_rng_draws=72, identical_fast_rng_draws=64, rng_stream_sha256=digest(stream[0]),
                command_times={k: start[k] for k in ("sampled", "arrival", "effective", "expiry")},
                demand_kw=start["demand_kw"], caps_kw=dict(zip(start["ids"], start["caps_kw"])),
                action_changes=sum(a["device_action"] != b["device_action"] for a, b in paired),
                max_abs_pcc_arm_delta_kw_kvar=[max(abs(a["pcc_import_kw_kvar"][j] - b["pcc_import_kw_kvar"][j])
                                                   for a,b in paired) for j in (0, 1)],
                max_abs_battery_terminal_delta_kw=max_delta("battery_terminal_kw"),
                max_abs_pv_terminal_delta_kw=max(abs(a["pv_terminal_kw"] - b["pv_terminal_kw"]) for a,b in paired),
                max_abs_receiver_meter_arm_delta_kw_kvar=[
                    max(abs(a["receiver_tail_mean_kw_kvar"][j] - b["receiver_tail_mean_kw_kvar"][j])
                        for a, b in paired) for j in (0, 1)],
                fast_draws=fast_draws, holds=rows, slow_inputs=slow)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "pair", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    dump(args.out, audit(args.original, args.pair))
