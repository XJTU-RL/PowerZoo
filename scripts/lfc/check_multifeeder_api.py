"""Replay the run1 pulse protocol through the public API, with no learning."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import subprocess

from powerzoo.api.lfc import (
    MultiFeederEnv,
    load_scenario,
    open_plants,
    verify_inputs,
    verify_topology,
)
from powerzoo.api.replay import save_episode

SITES = ("IEEE34", "IEEE13", "IEEE37")
# The reference is a sealed native commissioning run, not a policy benchmark.
RECORD_SHA256 = "5b221cab220ea09473447af5d1cfe68f62cce280871769a1f5d83903baad50de"
TOLERANCE = {"time_s": 1e-7, "frequency_hz": 1e-9, "power": 1e-7}


class PortProbe:
    """Fixed two-tick P injections at devices, then Q injections at the grid."""

    def initialize(self, plants, emit):
        self.emit = emit

    def dispatch(self, slot, now, freq_time, error, plants):
        request = {
            s: 4.0 if t <= slot < t + 2 else 0.0 for s, t in zip(SITES, (22, 26, 30), strict=True)
        }
        actions = {s: 2 if value else 0 for s, value in request.items()}
        self.emit(
            dict(
                phase="probe_dispatch",
                slot=slot,
                effective_s=now,
                target_kw=request,
                action=actions,
            )
        )
        return request, actions

    def receive(self, frame, plants):
        pass

    def meter_probe(self, slot, targets):
        for site, first in zip(SITES, (34, 37, 40), strict=True):
            if first <= slot < first + 2:
                targets[site][1] += 4.0


def compare(report, field, new, old, unit="power"):
    if not isfinite(new) or not isfinite(old):
        raise ValueError(f"non-finite {field}")
    delta = abs(new - old)
    maxima = report["max_abs_error"]
    maxima[field] = max(maxima.get(field, 0.0), delta)
    if delta > TOLERANCE[unit]:
        report["mismatches"] += 1
        report.setdefault("first_mismatch", dict(field=field, measured=new, expected=old))


def compare_pair(report, field, new, old):
    for unit, a, b in zip(("kw", "kvar"), new, old, strict=True):
        compare(report, f"{field}_{unit}", a, b)


def compare_holds(report, frames, holds, distribution_only):
    for frame, old in zip(frames, holds, strict=True):
        slot = old["slot"]
        if frame["slot"] != slot or frame["actions"] != old["actions"]:
            raise ValueError(f"slot or action mismatch at {slot}")
        if not distribution_only:
            if frame["used_slot"] != old["used_slot"] or frame["request"] != old["request"]:
                raise ValueError(f"report or request mismatch at {slot}")
            for field in ("write_s", "end_s", "arrival_s", "received_s"):
                if field == "received_s" and frame[field] is None and old[field] is None:
                    continue
                compare(report, field, frame[field], old[field], "time_s")
            compare(report, "event_kw", frame["event_kw"], old["event_kw"])
            compare(report, "sample_s", frame["frequency"][0], old["frequency"][0], "time_s")
            compare(report, "sample_hz", frame["frequency"][1], old["frequency"][1], "frequency_hz")
        for site in SITES:
            new = frame["actual"][site]
            if (
                new["action"] != old["actions"][site]
                or new["veto"]
                or new["end_local_s"] != old["actual"][site]["end_local_s"]
            ):
                raise ValueError(f"{site} rejected action or local clock mismatch at {slot}")
            compare_pair(report, f"{site}.pcc", new["pcc"], old["pcc"][site])
            compare(report, f"{site}.delivered_kw", new["delivered_kw"], old["delivered"][site])
            if not distribution_only:
                if (
                    new["pcc"] != frame["pcc"][site]
                    or new["delivered_kw"] != frame["delivered"][site]
                ):
                    raise ValueError(f"{site} inconsistent physical readback at {slot}")
                compare_pair(report, f"{site}.target", frame["target"][site], old["target"][site])
        report["holds_checked"] += 1


def compare_grid(report, trace, sensors, ref, rows):
    (frequency,) = (row for row in rows if row["phase"] == "native_frequency")
    compare(report, "reference_hz", ref, frequency["reference_hz"], "frequency_hz")
    for (t, hz), (old_t, old_hz) in zip(trace, frequency["samples"], strict=True):
        compare(report, "trace_s", t, old_t, "time_s")
        compare(report, "trace_hz", hz, old_hz, "frequency_hz")
    report["frequency_samples"] = len(trace)
    measured = {r["port"]: r["means"] for r in rows if r["phase"] == "sensor_means"}
    for site in SITES:
        for pair, old in zip(sensors[site], measured[site], strict=True):
            compare_pair(report, f"{site}.sensor", pair, old)
    report["sensor_pairs"] = sum(map(len, sensors.values()))


def run(args, report):
    raw = args.record.read_bytes()
    report["record_sha256"] = sha256(raw).hexdigest()
    if report["record_sha256"] != RECORD_SHA256:
        raise ValueError("expected archived run1/pulse.jsonl")
    rows = [json.loads(line) for line in raw.splitlines()]
    head = rows[0]
    holds = [row for row in rows if row["phase"] == "hold"]
    cfg = load_scenario()
    if rows[-1] != {"phase": "complete", "mode": "pulse"} or [f["slot"] for f in holds] != list(
        range(20, 44)
    ):
        raise ValueError("incomplete pulse record")
    report["inputs"] = verify_inputs(
        reference=args.reference,
        ieee37=args.ieee37,
        expected={"reference": head["identity"]["reference"]},
    )
    report["inputs"]["record"] = report["record_sha256"]
    for key, value in (("scenario", cfg), ("wiring", verify_topology()), ("event", head["event"])):
        report["inputs"][key] = sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    root = Path(__file__).resolve().parents[2]
    report["platform_commit"] = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    report["study_commit"] = head["identity"]["git"]
    with (args.output / "native.jsonl").open("x", encoding="utf-8") as stream:

        def emit(row):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)

        if args.distribution_only:
            frames = []
            with open_plants(cfg, args.reference, args.ieee37) as plants:
                for hold in holds:
                    actions = hold["actions"]
                    actual = {s: plant.execute(actions[s]) for s, plant in plants.items()}
                    frame = dict(slot=hold["slot"], actions=actions, actual=actual)
                    frames.append(frame)
                    emit(dict(phase="distribution", **frame))
        else:
            env = MultiFeederEnv(cfg, head["event"], args.reference, args.ieee37)
            frames, trace, sensors, ref = env.run(PortProbe(), emit)
            save_episode(
                args.output / "episode",
                frames=frames,
                trace=trace,
                sensors=sensors,
                reference_hz=ref,
                provenance=dict(
                    source="native",
                    platform_commit=report["platform_commit"],
                    study_commit=report["study_commit"],
                    inputs=report["inputs"],
                ),
            )
            compare_grid(report, trace, sensors, ref, rows)
        compare_holds(report, frames, holds, args.distribution_only)
    if report["mismatches"]:
        raise ValueError("native measurements outside tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "ieee37", "record", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--distribution-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(
        status="failed",
        source="native",
        mode="distribution_only" if args.distribution_only else "joint",
        tolerance=TOLERANCE,
        holds_checked=0,
        max_abs_error={},
        mismatches=0,
    )
    try:
        run(args, report)
        report["status"] = "passed"
    except Exception as err:
        report["error"] = f"{type(err).__name__}: {err}"
        raise
    finally:
        native = args.output / "native.jsonl"
        if native.exists():
            report["native_sha256"] = sha256(native.read_bytes()).hexdigest()
        text = json.dumps(report, allow_nan=False, sort_keys=True, indent=2)
        (args.output / "report.json").write_text(text + "\n", encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
