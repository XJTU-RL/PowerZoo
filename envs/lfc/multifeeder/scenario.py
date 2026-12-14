"""Inputs for three simultaneous native IEEE9 load branches."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[3]
SCENARIOS = ROOT / "scenarios" / "lfc"
DATA = SCENARIOS / "multifeeder"
SITES = ("IEEE34", "IEEE13", "IEEE37")


def load_scenario() -> dict:
    """Return an independent, mutable configuration for one coordinator and its plants."""
    return json.loads((DATA / "scenario.json").read_bytes())


def _source():
    return json.loads((SCENARIOS / "ieee123-native" / "coupling_v1.json").read_bytes())


def validate(cfg, event):
    """The current native model and device controllers are calibrated for this clock."""
    if tuple(cfg["sites"]) != SITES or cfg["disturbance_site"] not in SITES:
        raise ValueError("expected IEEE34, IEEE13, IEEE37 and a known disturbance site")
    clock = cfg["clock"]
    if (
        clock["exchange_s"] != 1
        or cfg["fast_s"] != 1
        or cfg["slow_s"] != 2
        or clock["native_frequency_period_s"] != 0.2
        or clock["first_hold_s"] != 20
        or clock["max_pause_lag_s"] != 2 / 60
        or clock["timestamp_epsilon_s"] != 1e-7
        or clock["report_latency_s"] != 0.1
    ):
        raise ValueError("unsupported native clock")
    first, stop = clock["first_hold_s"], clock["stop_s"]
    slots = cfg["window_slots"]
    if (
        not slots
        or any(type(t) is not int for t in (first, stop, *slots))
        or slots[0] < first + 2
        or slots[-1] + cfg["slow_s"] >= stop
        or slots != list(range(slots[0], slots[-1] + 1, cfg["slow_s"]))
    ):
        raise ValueError("inconsistent native decision windows")
    if (
        not all(isfinite(event[k]) for k in ("kw", "start", "stop"))
        or event["stop"] < event["start"]
    ):
        raise ValueError("invalid disturbance")


def verify_topology() -> dict:
    """Check the shipped SLX hash, load branches and control paths, without MATLAB."""
    source = _source()
    wiring = json.loads((DATA / "wiring.json").read_bytes())
    model = ROOT / source["model"]
    digest = sha256(model.read_bytes()).hexdigest()
    if digest != wiring["model_sha256"] or digest != source["model_sha256"]:
        raise ValueError("IEEE9 model fingerprint mismatch")
    ports = wiring["ports"]
    if tuple(ports) != SITES:
        raise ValueError("unexpected native site mapping")
    with ZipFile(model) as archive:
        root = ElementTree.fromstring(archive.read("simulink/systems/system_root.xml"))
    blocks = {b.attrib["SID"]: b for b in root.findall("Block")}
    edges = [
        {p.text for p in line.iter("P") if p.get("Name") in {"Src", "Dst"}}
        for line in root.findall("Line")
    ]
    # SIDs belong to this pinned SLX. Bus5 receives a meter only in the private copy.
    ids = {
        "IEEE34": ("1890", "rconn:1", "3652", "3580", "3581", "3583", "3582", "3584"),
        "IEEE13": ("3496", "rconn:2", "3647", "3681", "3684", "3685", "3682", "3683"),
        "IEEE37": ("1891", "rconn:2", None, "3686", "3689", "3690", "3687", "3688"),
    }
    for site, (bus, pin, sensor, load, p, q, pc, qc) in ids.items():
        spec = ports[site]
        if (
            blocks[bus].get("Name").split()[0] != f"Bus{spec['bus']}"
            or [blocks[k].get("Name") for k in (p, q)] != spec["blocks"]
        ):
            raise ValueError(f"{site}: bus or P/Q command identity mismatch")
        required = [
            (p + "#out:1", pc + "#in:1"),
            (q + "#out:1", qc + "#in:1"),
            (pc + "#rconn:1", load + "#lconn:2"),
            (qc + "#rconn:1", load + "#lconn:3"),
        ]
        if sensor is None:
            required.append((bus + "#" + pin, load + "#lconn:1"))
        else:
            if blocks[sensor].get("Name").replace("\n", " ") != spec["sensor"]:
                raise ValueError(f"{site}: sensor identity mismatch")
            required += [
                (bus + "#" + pin, sensor + "#lconn:1"),
                (sensor + "#rconn:1", load + "#lconn:1"),
            ]
        if any(edges.count(set(pair)) != 1 for pair in required):
            raise ValueError(f"{site}: physical edge or command path changed")

    def prop(sid, name):
        return blocks[sid].findtext(f".//P[@Name='{name}']")

    if (
        prop("1932", "Commented") != "on"
        or prop("1933", "Commented") == "on"
        or [float(prop(s, "Value")) / 1000 for s in ("3684", "3685")]
        != ports["IEEE13"]["anchor_kw_kvar"]
        or float(prop("3579", "Pbase")) != wiring["base_mva"] * 1e6
    ):
        raise ValueError("unexpected active loads or power base")
    return wiring
