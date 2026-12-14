"""Physical measurements from isolated OpenDSS feeder contexts."""

from copy import deepcopy
import math

import numpy as np

from scripts.check_lfc34_operating_point import phases_and_terminals


def node(bus, phase):
    return f"{bus.lower().split('.')[0]}.{int(phase)}"


def terminal_injections(devices):
    """Positive P/Q means absorption. Exclude source so PCC is an independent meter."""
    result = {}
    for device, terminals in devices.items():
        if device.startswith("vsource."):
            continue
        for terminal in terminals:
            for conductor in terminal["conductors"]:
                if conductor["node"] not in (1, 2, 3):
                    continue
                key = node(terminal["bus"], conductor["node"])
                pq = result.setdefault(key, [0.0, 0.0])
                pq[0] += conductor["p_kw"]
                pq[1] += conductor["q_kvar"]
    return result


def _peak_current(values):
    amps = np.asarray(values, dtype=float)
    if not amps.size or not np.isfinite(amps).all() or (amps < 0).any():
        raise ValueError("missing, nonfinite or negative conductor current")
    return float(amps.max())


def _positive_rating(value, label):
    if value is None or not math.isfinite(value) or value <= 0:
        raise ValueError(f"missing, nonfinite or nonpositive {label}")
    return float(value)


def thermal_evidence(circuit, *, detailed):
    """Meter enabled lines and physical windings at the solved action, in per unit."""
    loading = {}
    missing = {}
    details = {}
    line_count = winding_count = 0
    for name in circuit.AllElementNames:
        key = name.lower()
        if not key.startswith(("line.", "transformer.")):
            continue
        if circuit.SetActiveElement(name) < 0:
            raise ValueError(f"cannot select thermal element {name}")
        element = circuit.ActiveCktElement
        if not element.Enabled:
            continue
        if key.startswith("line."):
            line_count += 1
            try:
                rated = _positive_rating(element.NormalAmps, "model NormalAmps")
                amps = np.asarray(element.CurrentsMagAng).reshape(
                    element.NumTerminals, element.NumConductors, 2
                )[:, :, 0]
                peak = _peak_current(amps)
                loading[key] = peak / rated
                if detailed:
                    details[key] = dict(normal_a=rated, max_current_a=peak)
            except (ValueError, TypeError) as exc:
                loading[key] = None
                missing[key] = str(exc)
            continue

        xf = circuit.Transformers
        xf.Name = key.split(".", 1)[1]
        count, phases = int(xf.NumWindings), int(element.NumPhases)
        if count != element.NumTerminals or count < 1:
            raise ValueError(f"{key} winding/terminal count differs")
        winding_count += count
        try:
            terminals = phases_and_terminals(element)
            if len(terminals) != count:
                raise ValueError("missing winding terminal")
        except (ValueError, TypeError) as exc:
            for i in range(1, count + 1):
                loading[f"{key}:{i}"] = None
                missing[f"{key}:{i}"] = str(exc)
            continue
        for i, term in enumerate(terminals, 1):
            winding = f"{key}:{i}"
            xf.Wdg = i
            try:
                kva = _positive_rating(xf.kVA, "winding kVA")
                kv = _positive_rating(xf.kV, "winding kV")
                if phases not in (1, 3):
                    raise ValueError(f"unsupported {phases}-phase winding rating")
                rated_a = _positive_rating(
                    kva / (kv * (math.sqrt(3) if phases == 3 else 1)), "winding rated current"
                )
                phase_amps = [p["terminal_current_amp"] for p in term["conductors"] if p["node"] in (1, 2, 3)]
                if len(phase_amps) < phases:
                    raise ValueError("missing phase conductor current")
                peak = _peak_current(phase_amps)
                apparent = term["s_kva"]
                if not math.isfinite(apparent):
                    raise ValueError("nonfinite winding terminal kVA")
                loading[winding] = max(peak / rated_a, apparent / kva)
                if detailed:
                    details[winding] = dict(
                        rated_kva=kva,
                        rated_kv=kv,
                        rated_a=rated_a,
                        max_phase_current_a=peak,
                        terminal_kva=apparent,
                    )
            except (ValueError, TypeError) as exc:
                loading[winding] = None
                missing[winding] = str(exc)

    for key, ratio in loading.items():
        if ratio is not None and not math.isfinite(ratio):
            loading[key] = None
            missing[key] = "nonfinite loading ratio"
    if not line_count or not winding_count:
        missing["inventory"] = "expected enabled lines and transformer windings"
    coverage = dict(
        line_count=line_count,
        winding_count=winding_count,
        loading_pu=loading,
        missing=missing,
        complete=not missing,
    )
    if detailed:
        coverage["measurements"] = details
    return dict(max_loading=None if missing else max(loading.values()), thermal_coverage=coverage)


def topology(plant):
    """Return enabled conductor connections. Preserve neutral node 0 and native phase order."""
    circuit = plant.c
    elements = {}
    for name in circuit.AllElementNames:
        family = name.partition(".")[0].lower()
        if family not in {"line", "transformer", "storage", "pvsystem"}:
            continue
        if circuit.SetActiveElement(name) < 0:
            raise ValueError(f"cannot select {name}")
        element = circuit.ActiveCktElement
        if not element.Enabled:
            continue
        order = np.asarray(element.NodeOrder).reshape(element.NumTerminals, element.NumConductors)
        elements[name.lower()] = [
            [node(bus, phase) for phase in phases]
            for bus, phases in zip(element.BusNames, order, strict=True)
        ]
    return {
        "site": plant.site,
        "voltage_basis": "line_line" if plant.site == "IEEE37" else "phase",
        "voltage_channels": sorted(plant.last["voltage"]),
        "elements": elements,
    }


def device_observations(plant):
    """Return the last committed meter readings, independent of subsequent previews."""
    row = plant.last
    soc = row["soc_after"] if plant.s else row["soc"]
    return {
        "site": plant.site,
        "time_s": plant.s,
        "pcc_kw_kvar": list(row["pcc"]),
        "storage": {
            name: {"p_kw": power, "soc": level}
            for name, power, level in zip(plant.storage["devices"], row["battery_kw"], soc, strict=True)
        },
        "pv": {plant.pv["device"]: {"p_kw": row["pv_kw"]}},
        "voltage_pu": dict(row["voltage"]),
        "max_loading": row["max_loading"],
        "thermal_coverage": deepcopy(row["thermal_coverage"]),
    }
