"""Versioned LFC recordings and offline exports. No simulator or policy imports.

Replay reads saved measurements. It never re-runs a policy or infers missing
observations. A case is a public replay projection, not a training checkpoint.
"""

import csv
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re


_SCHEMA = "powerzoo.lfc.episode.v1"
_PORT_FIELDS = ("request", "actions", "pcc", "delivered")
_FRAME_FIELDS = ("slot", "write_s", "end_s", *_PORT_FIELDS)
_PUBLIC_INPUTS = {
    "weights",
    "reference",
    "design",
    "ieee37",
    "scenario",
    "config",
    "model",
    "paper",
    "case",
    "event",
    "policy",
    "checkpoint",
    "ieee13",
    "ieee34",
}
_PUBLIC_METRICS = frozenset(
    """
    reference_hz nadir_hz nadir_time_s nadir_drop_hz iae_hz_s recovery_status
    recovery_s recovery_after_release_s recovery_entry_s restricted_recovery_s
    restricted_recovery_after_release_s event_write_s event_release_s horizon_s
    scored_duration_s unserved_wh requested_wh delivered_wh net_unserved_wh
    unallocated_wh droop_demand_wh net_droop_shortfall_wh under_delivery_observed
    voltage_violation_s thermal_violation_s constraint_coverage_complete
    dispatch_verified peak_shortfall_kw voltage_min_pu voltage_max_pu peak_loading_pu
    thermal_observed_s longest_shortfall_holds first_two_shortfall_slots
    voltage_channels voltage_inventory_verified thermal_inventory_verified
""".split()
)


def _json(data):
    return (
        json.dumps(
            data,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("utf-8")


def _number(value, field):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Missing or invalid {field}")
    return value


def _pair(value, field):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"Expected two values for {field}")
    return _number(value[0], field), _number(value[1], field)


def _provenance(info):
    """Only export selected metadata. Replace unknown input labels with ordinal IDs."""
    if not isinstance(info, dict) or info.get("source") not in ("native", "fixture"):
        raise ValueError("source must be native or fixture")
    public = {"source": info["source"]}
    for key in ("platform_commit", "study_commit", "paper_commit"):
        if key == "paper_commit" and key not in info:
            continue
        value = info.get(key)
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{40}", value):
            raise ValueError(f"Expected a full Git commit for {key}")
        public[key] = value
    if info.get("arm") in ("full", "ppo", "rule", "no_feedback"):
        public["arm"] = info["arm"]
    if info.get("split") in ("train", "primary", "replication"):
        public["split"] = info["split"]
    if "seed" in info:
        if type(info["seed"]) is not int:
            raise ValueError("seed must be an integer")
        public["seed"] = info["seed"]
    inputs = info.get("inputs")
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError("Missing inputs and SHA-256 fingerprints")
    public["inputs"] = {}
    other = []
    for name, value in inputs.items():
        if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError("Each input requires a SHA-256 fingerprint")
        if name in _PUBLIC_INPUTS:
            public["inputs"][name] = value
        else:
            other.append(value)
    public["inputs"].update(
        (f"input_{i}", value) for i, value in enumerate(sorted(other))
    )
    return public


def _validate(data):
    _provenance(data["provenance"])
    if _number(data["reference_hz"], "reference_hz") <= 0:
        raise ValueError("Expected a positive reference frequency")
    if data["metrics"] is not None and not isinstance(data["metrics"], dict):
        raise ValueError("metrics must be a mapping or None")
    frames, trace, sensors = data["frames"], data["trace"], data["sensors"]
    if (
        not isinstance(frames, list)
        or not frames
        or not isinstance(trace, list)
        or not trace
    ):
        raise ValueError("Expected nonempty frames and frequency trace")
    previous = -math.inf
    for sample in trace:
        time_s, hz = _pair(sample, "frequency sample")
        if time_s <= previous or hz <= 0:
            raise ValueError(
                "Frequency samples must be positive and in timestamp order"
            )
        previous = time_s
    if not isinstance(sensors, dict) or not sensors:
        raise ValueError("Missing sensor readings")
    for site, readings in sensors.items():
        if not re.fullmatch("IEEE[0-9]+", site):
            raise ValueError("Expected IEEE feeder IDs")
        if not isinstance(readings, list) or len(readings) != len(frames):
            raise ValueError(f"Sensor coverage mismatch at {site}")
        for row in readings:
            _pair(row, "sensor P/Q")
    for i, frame in enumerate(frames):
        if not isinstance(frame, dict) or type(frame.get("slot")) is not int:
            raise ValueError("Missing integer frame slot")
        start = _number(frame.get("write_s"), "write_s")
        end = _number(frame.get("end_s"), "end_s")
        if (
            end <= start
            or i
            and (
                frame["slot"] != frames[i - 1]["slot"] + 1
                or abs(start - frames[i - 1]["end_s"]) > 1e-7
            )
        ):
            raise ValueError("Discontinuous or invalid frame timing")
        fields = (*_PORT_FIELDS, "target") if "target" in frame else _PORT_FIELDS
        for key in fields:
            if (
                not isinstance(frame.get(key), dict)
                or frame[key].keys() != sensors.keys()
            ):
                raise ValueError(f"Missing feeder coverage in {key}")
        for site in sensors:
            _pair(frame["pcc"][site], "PCC P/Q")
            if "target" in frame:
                _pair(frame["target"][site], "target P/Q")
            for key in ("request", "delivered"):
                _number(frame[key][site], key)
            action = frame["actions"][site]
            if type(action) is not int or action < 0:
                raise ValueError("Invalid device action")


def _publish(directory, kind, files, info, parent=None):
    """Reserve the directory exclusively and write the manifest last."""
    out = Path(directory)
    manifest = dict(
        schema=_SCHEMA,
        kind=kind,
        provenance=_provenance(info),
        sha256={key: sha256(value).hexdigest() for key, value in files.items()},
    )
    if parent is not None:
        manifest["source_episode_sha256"] = parent
    out.mkdir(parents=True, exist_ok=False)
    files = {**files, "manifest.json": _json(manifest)}
    for name, content in files.items():
        with (out / name).open("xb") as stream:
            stream.write(content)
    return out


def save_episode(
    directory, *, frames, trace, sensors, reference_hz, provenance, metrics=None
):
    """Save all local observations and metrics, retaining explicit nulls.

    provenance requires source (native or fixture), platform_commit, study_commit
    and inputs (label to SHA-256). Optional seed and paper_commit are public.
    Only the four registered arms and three split names are public labels.
    """
    payload = _json(
        dict(
            frames=frames,
            trace=trace,
            sensors=sensors,
            reference_hz=reference_hz,
            provenance=provenance,
            metrics=metrics,
        )
    )
    _validate(json.loads(payload))
    return _publish(directory, "episode", {"episode.json": payload}, provenance)


def _load(directory):
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest.get("schema") != _SCHEMA or manifest.get("kind") not in (
        "episode",
        "case",
    ):
        raise ValueError("Unsupported LFC replay manifest")
    payload = (root / "episode.json").read_bytes()
    digest = sha256(payload).hexdigest()
    if manifest.get("sha256") != {"episode.json": digest}:
        raise ValueError("Episode SHA-256 mismatch")
    data = json.loads(payload)
    _validate(data)
    if manifest.get("provenance") != _provenance(data["provenance"]):
        raise ValueError("Episode provenance mismatch")
    return data, digest


def replay(directory):
    """Read a local recording or portable replay case, checking file integrity."""
    return _load(directory)[0]


def _metrics(values):
    """Only known physical metrics can cross the publication boundary."""
    result = {}
    for key in _PUBLIC_METRICS.intersection(values):
        value = values[key]
        if key == "recovery_status":
            if value not in (None, "never_left_band", "recovered", "right_censored"):
                raise ValueError("Invalid recovery_status")
        elif key == "first_two_shortfall_slots" and value is not None:
            _pair(value, key)
        elif value is not None and not isinstance(value, bool):
            _number(value, key)
        result[key] = value
    return result


def _project(data):
    frames = []
    for frame in data["frames"]:
        row = {key: frame[key] for key in _FRAME_FIELDS}
        if "target" in frame:
            row["target"] = frame["target"]
        for key in ("event_kw", "arrival_s", "used_slot", "received_s"):
            if key in frame:
                row[key] = None if frame[key] is None else _number(frame[key], key)
        if "frequency" in frame:
            _pair(frame["frequency"], "online frequency")
            row["frequency"] = frame["frequency"]
        frames.append(row)
    metrics = data["metrics"]
    if metrics is not None:
        per = metrics.get("per_feeder")
        metrics = _metrics(metrics)
        if per is not None:
            if not isinstance(per, dict) or per.keys() != data["sensors"].keys():
                raise ValueError("Per-feeder metrics coverage mismatch")
            metrics["per_feeder"] = {site: _metrics(row) for site, row in per.items()}
    return dict(
        frames=frames,
        metrics=metrics,
        provenance=_provenance(data["provenance"]),
        trace=data["trace"],
        sensors=data["sensors"],
        reference_hz=data["reference_hz"],
    )


def export_case(directory, output):
    """Export a replay projection. Never copy model weights, paths or arbitrary metadata."""
    data, digest = _load(directory)
    public = _project(data)
    return _publish(
        output, "case", {"episode.json": _json(public)}, public["provenance"], digest
    )


def _csv(header, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _delivery(data):
    source = data["provenance"]["source"]
    for i, frame in enumerate(data["frames"]):
        for site, sensor in data["sensors"].items():
            yield (
                source,
                frame["slot"],
                frame["write_s"],
                frame["end_s"],
                site,
                frame["request"][site],
                frame["actions"][site],
                frame["delivered"][site],
                *frame["pcc"][site],
                *sensor[i],
            )


def _metric_rows(data):
    source = data["provenance"]["source"]
    metrics = data["metrics"] or {}
    by_site = {"system": metrics, **metrics.get("per_feeder", {})}
    for site, row in by_site.items():
        for key in sorted(row.keys() - {"per_feeder"}):
            yield source, site, key, json.dumps(row[key], allow_nan=False)


def export_paper(directory, output):
    """Export aligned CSV tables. Missing optional metrics remain JSON null."""
    data, digest = _load(directory)
    public = _project(data)
    source = public["provenance"]["source"]
    files = {
        "frequency.csv": _csv(
            ("source", "time_s", "frequency_hz", "reference_hz"),
            ((source, t, hz, public["reference_hz"]) for t, hz in public["trace"]),
        ),
        "delivery.csv": _csv(
            (
                "source",
                "slot",
                "write_s",
                "end_s",
                "site",
                "request_kw",
                "action",
                "delivered_kw",
                "pcc_p_kw",
                "pcc_q_kvar",
                "sensor_p_kw",
                "sensor_q_kvar",
            ),
            _delivery(public),
        ),
        "metrics.csv": _csv(
            ("source", "scope", "metric", "value_json"), _metric_rows(public)
        ),
    }
    return _publish(output, "paper", files, public["provenance"], digest)
