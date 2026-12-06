"""Score actual three- or four-feeder holds against the registered native study protocol."""
from math import fsum, isclose, isfinite
from statistics import mean


RECOVERY_BAND_HZ = 0.00005
RECOVERY_DWELL_S = 2.0
GAP_KW = 0.05
GAP_HOLDS = 2
VOLTAGE_LIMITS_PU = (0.95, 1.05)
THERMAL_LIMIT_PU = 1.00001
TIME_EPS = 1e-7
POWER_EPS = 1e-8
VOLTAGE_CHANNELS = {"IEEE34": 95, "IEEE13": 41, "IEEE37": 117}


def _number(value, field):
    if not isinstance(value, (float, int)) or isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"invalid {field}: {value!r}")
    return float(value)


def _same(a, b, tol, field):
    if not isclose(_number(a, field), _number(b, field), abs_tol=tol, rel_tol=0):
        raise ValueError(f"{field}: {a} differs from {b}")


def _absolute_frequency_integral(samples, reference, start, horizon):
    area = 0.0
    for (t0, f0), (t1, f1) in zip(samples, samples[1:]):
        left, right = max(t0, start), min(t1, horizon)
        if right <= left:
            continue
        slope = (f1 - f0) / (t1 - t0)
        a = f0 - reference + slope * (left - t0)
        b = f0 - reference + slope * (right - t0)
        if a * b < 0:
            # The zero crossing splits the trapezoid into two triangles.
            average = (a * a + b * b) / (2 * (abs(a) + abs(b)))
        else:
            average = (abs(a) + abs(b)) / 2
        area += (right - left) * average
    return area


def _frequency_metrics(samples, reference, start, release, horizon):
    observed = [(t, f) for t, f in samples if start + TIME_EPS < t <= horizon + TIME_EPS]
    nadir_time, nadir = min(observed, key=lambda pair: pair[1])
    outside = [t for t, f in observed if abs(f - reference) > RECOVERY_BAND_HZ]
    entry = None
    if not outside:
        status = "never_left_band"
    else:
        # A temporary two-second crossing followed by a second excursion is not recovery.
        entry = next((t for t, _ in observed if t > release + TIME_EPS and t > outside[-1]), None)
        if entry is not None and horizon - entry >= RECOVERY_DWELL_S - TIME_EPS:
            status = "recovered"
        else:
            status, entry = "right_censored", None
    elapsed = entry - start if entry is not None else None
    after_release = entry - release if entry is not None else None
    if status == "recovered":
        restricted, restricted_after = elapsed, after_release
    elif status == "right_censored":
        restricted, restricted_after = horizon - start, horizon - release
    else:
        restricted = restricted_after = 0.0
    return dict(reference_hz=reference, nadir_hz=nadir, nadir_time_s=nadir_time,
                nadir_drop_hz=reference - nadir,
                iae_hz_s=_absolute_frequency_integral(samples, reference, start, horizon),
                recovery_status=status, recovery_s=elapsed,
                recovery_after_release_s=after_release, recovery_entry_s=entry,
                restricted_recovery_s=restricted, restricted_recovery_after_release_s=restricted_after)


def _check_times(frames, trace, cfg, event, reference):
    clock = cfg["clock"]
    first, horizon = clock["first_hold_s"], clock["stop_s"]
    period = clock["native_frequency_period_s"]
    _same(period, 0.2, TIME_EPS, "native frequency period")
    _same(clock["exchange_s"], 1.0, TIME_EPS, "native exchange period")
    if [h["slot"] for h in frames] != list(range(first, horizon)):
        raise ValueError("native hold slots incomplete or out of order")
    schedule = cfg["window_slots"]
    if (not schedule or schedule != sorted(set(schedule)) or schedule[0] < first + 2
            or schedule[-1] + cfg["slow_s"] >= horizon or set(schedule) - set(range(first, horizon))):
        raise ValueError("invalid slow command schedule")
    if not (schedule[0] <= event["start"] < event["stop"] < horizon and _number(event["kw"], "load event") > 0):
        raise ValueError("a positive pulse after the reference window and its release are required")
    by_slot = {h["slot"]: h for h in frames}
    if not trace:
        raise ValueError("empty native frequency series")
    for i, (t, f) in enumerate(trace):
        _same(t, i * period, TIME_EPS, "native frequency cadence")
        if _number(f, "native frequency") <= 0:
            raise ValueError("nonpositive native frequency")
    if trace[-1][0] < horizon - TIME_EPS:
        raise ValueError("native frequency trace does not reach the registered endpoint")
    _same(trace[0][1], 60.0, 0.01, "60 Hz native model at initialization")
    latency, lag = clock["report_latency_s"], clock["max_pause_lag_s"]
    for i, h in enumerate(frames):
        slot = h["slot"]
        for key, tick in (("write_s", slot), ("end_s", slot + 1)):
            pause = _number(h[key], key)
            if not tick - TIME_EPS <= pause <= tick + lag + TIME_EPS:
                raise ValueError(f"{key} outside native pause limits at {slot}")
        if i:
            _same(h["write_s"], frames[i - 1]["end_s"], TIME_EPS, "consecutive hold boundaries")
        _same(h["arrival_s"], h["end_s"] + latency, TIME_EPS, "meter arrival")
        used = frames[i - 2] if i >= 2 else None
        if h["used_slot"] != (used["slot"] if used else None):
            raise ValueError(f"incorrect native return source at slot {slot}")
        if used:
            _same(h["received_s"], used["arrival_s"], TIME_EPS, "arrival of consumed return")
            if not h["received_s"] < h["write_s"]:
                raise ValueError("noncausal return")
        elif h["received_s"] is not None:
            raise ValueError("unexpected return before the first report")
        t, f = h["frequency"]
        idx = round(_number(t, "online sample time") / period)
        if not 0 <= idx < len(trace) or not 0 < h["write_s"] - t <= period + TIME_EPS:
            raise ValueError("stale or future online frequency")
        _same(t, trace[idx][0], TIME_EPS, "online sample timestamp")
        _same(f, trace[idx][1], 1e-10, "online sample frequency")
        expected = event["kw"] if event["start"] <= slot < event["stop"] else 0.0
        _same(h["event_kw"], expected, POWER_EPS, "injected event")
    ref_end = by_slot[schedule[0]]["write_s"]
    ref_samples = [f for t, f in trace if ref_end - 2 < t < ref_end]
    _same(reference, mean(ref_samples), 1e-10, "measured pre-event frequency reference")
    return by_slot


def _command_ledger(by_slot, cfg, reference, sites, dispatches):
    schedule, span = cfg["window_slots"], cfg["slow_s"]
    records = {}
    if dispatches is not None:
        records = {d["sequence"]: d for d in dispatches}
        if len(records) != len(dispatches) or set(records) != set(schedule):
            raise ValueError("issued slow command coverage")
    effective = {}
    for slot in schedule:
        h = by_slot[slot]
        demand = min(cfg["max_request_kw"], max(0.0, (reference - h["frequency"][1]) * cfg["droop_kw_hz"]))
        if demand <= cfg.get("minimum_request_kw", 0.0):
            demand = 0.0
        command = records.get(slot)
        applied = by_slot[slot + 1]["request"]
        if set(applied) != sites:
            raise ValueError("allocated feeder IDs")
        total = fsum(_number(x, "allocated power") for x in applied.values())
        if min(applied.values()) < 0 or total > demand + POWER_EPS:
            raise ValueError("upward allocation exceeds effective droop demand")
        if command is not None:
            if set(command["data"]) != sites or len(command["ids"]) != len(sites) or set(command["ids"]) != sites:
                raise ValueError("issued feeder IDs")
            caps = dict(zip(command["ids"], command["caps_kw"], strict=True))
            if any(_number(caps[s], "reported capacity") < 0 or applied[s] > caps[s] + POWER_EPS
                   for s in sites):
                raise ValueError("allocation outside the shared reported capacity")
            _same(total, min(demand, fsum(caps.values())), POWER_EPS, "allocated cluster capacity")
            latency = cfg["clock"]["report_latency_s"]
            _same(command["sampled"], h["write_s"], TIME_EPS, "slow decision time")
            _same(command["arrival"], h["write_s"] + latency, TIME_EPS, "slow command arrival")
            _same(command["effective"], slot + 1, TIME_EPS, "slow command effective time")
            _same(command["expiry"], slot + span + 1, TIME_EPS, "slow command expiry")
            _same(command["frequency_sample_s"], h["frequency"][0], TIME_EPS, "slow frequency input")
            if command["report"] != h["used_slot"]:
                raise ValueError("slow command used a different telemetry packet")
            _same(command["demand_kw"], demand, POWER_EPS, "slow droop demand")
            for site in sites:
                _same(command["data"][site], applied[site], POWER_EPS, "issued and consumed allocation")
        for physical in range(slot + 1, slot + span + 1):
            if physical in effective:
                raise ValueError("overlapping slow commands")
            fast = by_slot[physical]
            if command is not None and not (command["arrival"] < fast["write_s"]
                    and command["effective"] <= fast["write_s"] < command["expiry"]):
                raise ValueError("command consumed outside its actual validity")
            effective[physical] = demand
            for site in sites:
                _same(fast["request"][site], applied[site], POWER_EPS, "fast hold allocation")
    return effective


def _thermal_readout(actual, initial):
    peak, receipt = actual.get("max_loading"), actual.get("thermal_coverage")
    if peak is not None and _number(peak, "model thermal loading") < 0:
        raise ValueError("negative thermal loading")
    if receipt is None:
        return peak, False
    channels = receipt["loading_pu"]
    if initial is None or set(channels) != set(initial["loading_pu"]):
        raise ValueError("thermal element/winding inventory changed")
    if receipt["complete"] != (not receipt["missing"]) or receipt["complete"] != (peak is not None):
        raise ValueError("inconsistent thermal coverage receipt")
    if not receipt["complete"]:
        return None, False
    lines = sum(k.startswith("line.") for k in channels)
    windings = sum(k.startswith("transformer.") for k in channels)
    if (not lines or not windings or len(channels) != lines + windings
            or lines != receipt["line_count"] or windings != receipt["winding_count"]):
        raise ValueError("incomplete thermal element/winding census")
    ratios = [_number(v, "line or winding loading") for v in channels.values()]
    if min(ratios) < 0:
        raise ValueError("negative line or winding loading")
    _same(peak, max(ratios), 1e-10, "thermal peak and element measurements")
    return peak, True


def score_episode(frames, trace, ref_hz, event, cfg, *, dispatches=None):
    """Return JSON-ready metrics; pass native dispatch rows to verify issuance as well as holds."""
    frames, trace = list(frames), list(trace)
    dispatches = list(dispatches) if dispatches is not None else None
    by_slot = _check_times(frames, trace, cfg, event, ref_hz)
    ids = cfg["sites"]
    sites = set(ids)
    if not sites or len(sites) != len(ids) or cfg["disturbance_site"] not in sites:
        raise ValueError("invalid physical feeder set")
    effective = _command_ledger(by_slot, cfg, ref_hz, sites, dispatches)
    initial = frames[0]
    start, release = (by_slot[event[k]]["write_s"] for k in ("start", "stop"))
    horizon = cfg["clock"]["stop_s"]
    frequency = _frequency_metrics(trace, ref_hz, start, release, horizon)
    per = {}
    bases, nodes = {}, {}
    for s in ids:
        a = initial["actual"][s]
        if initial["actions"][s] != 0 or abs(_number(a["delivered_kw"], "neutral PCC")) > 0.005:
            raise ValueError(f"missing neutral working point at {s}")
        bases[s] = (a["pcc"][0] + a["delivered_kw"], a["pcc"][1])
        nodes[s] = set(a["voltage"])
        expected = VOLTAGE_CHANNELS.get(s, cfg.get("expected_voltage_channels", {}).get(s))
        if not nodes[s] or (expected is not None and len(nodes[s]) != expected):
            raise ValueError(f"voltage inventory at {s}")
        per[s] = dict(unserved_wh=0.0, requested_wh=0.0, delivered_wh=0.0, peak_shortfall_kw=0.0,
                      voltage_min_pu=None, voltage_max_pu=None, voltage_violation_s=0.0,
                      peak_loading_pu=None, thermal_violation_s=0.0, thermal_observed_s=0.0,
                      longest_shortfall_holds=0, first_two_shortfall_slots=None,
                      voltage_channels=len(nodes[s]), voltage_inventory_verified=expected is not None,
                      thermal_inventory_verified=True)
    streak = dict.fromkeys(ids, 0)
    voltage_seconds = thermal_seconds = thermal_coverage = covered = 0.0
    net = unallocated = droop_wh = net_droop_shortfall = 0.0
    for i, h in enumerate(frames):
        if any(set(h[k]) != sites for k in ("pcc", "actual", "request", "actions", "target", "delivered")):
            raise ValueError("feeder ID coverage at native hold")
        if h["slot"] not in effective and any(h["request"].values()):
            raise ValueError("allocation outside the consumed command windows")
        dt = max(0.0, min(h["end_s"], horizon) - max(h["write_s"], start))
        covered += dt
        integrated = dt / 3.6  # kW * s -> Wh
        any_voltage = any_thermal = False
        all_thermal = True
        deliveries = []
        for s in ids:
            a, r = h["actual"][s], per[s]
            if h["actions"][s] != a["action"] or a["veto"]:
                raise ValueError(f"invalid executed action at {s}")
            _same(a["end_local_s"], i + 1, TIME_EPS, "local DSS clock")
            if len(a["pcc"]) != 2 or len(h["pcc"][s]) != 2 or len(h["target"][s]) != 2:
                raise ValueError("P/Q meter or target incomplete")
            for actual, recorded in zip(a["pcc"], h["pcc"][s]):
                _same(actual, recorded, POWER_EPS, "native PCC identity")
            delivered = bases[s][0] - a["pcc"][0]
            _same(delivered, a["delivered_kw"], POWER_EPS, "working-point PCC delivery")
            _same(delivered, h["delivered"][s], POWER_EPS, "recorded delivery")
            if (cfg.get("minimum_request_kw", 0.0) > 0 and h["slot"] <= event["start"]
                    and (a["action"] != 0 or abs(delivered) > 0.005)):
                raise ValueError(f"pre-event support at {s} before the load pulse could be observed")
            source = by_slot[h["used_slot"]]["pcc"][s] if h["used_slot"] is not None else bases[s]
            pulse = h["event_kw"] if s == cfg["disturbance_site"] else 0.0
            for axis, perturb in ((0, pulse), (1, 0.0)):
                expected = initial["target"][s][axis] + source[axis] - bases[s][axis] + perturb
                # Only Q lacks an explicit working-point field in historical raw files.
                _same(h["target"][s][axis], expected, POWER_EPS if axis == 0 else 0.005,
                      f"delayed P/Q target at {s}")
            if set(a["voltage"]) != nodes[s]:
                raise ValueError(f"changing voltage channel set at {s}")
            volts = [_number(v, "executed phase voltage") for v in a["voltage"].values()]
            low, high = min(volts), max(volts)
            loading, inventory = _thermal_readout(a, initial["actual"][s].get("thermal_coverage"))
            if dt <= 0:
                continue
            requested = _number(h["request"][s], "effective request")
            deliveries.append(delivered)
            gap = max(0.0, requested - delivered)
            r["requested_wh"] += requested * integrated
            r["delivered_wh"] += delivered * integrated
            r["unserved_wh"] += gap * integrated
            r["peak_shortfall_kw"] = max(r["peak_shortfall_kw"], gap)
            whole = abs(dt - (h["end_s"] - h["write_s"])) <= TIME_EPS
            streak[s] = streak[s] + 1 if whole and requested > 0 and gap > GAP_KW + POWER_EPS else 0
            r["longest_shortfall_holds"] = max(r["longest_shortfall_holds"], streak[s])
            if streak[s] == GAP_HOLDS and r["first_two_shortfall_slots"] is None:
                r["first_two_shortfall_slots"] = [h["slot"] - 1, h["slot"]]
            r["voltage_min_pu"] = low if r["voltage_min_pu"] is None else min(low, r["voltage_min_pu"])
            r["voltage_max_pu"] = high if r["voltage_max_pu"] is None else max(high, r["voltage_max_pu"])
            if low < VOLTAGE_LIMITS_PU[0] or high > VOLTAGE_LIMITS_PU[1]:
                r["voltage_violation_s"] += dt
                any_voltage = True
            r["thermal_inventory_verified"] &= inventory
            if loading is None:
                all_thermal = False
            else:
                r["thermal_observed_s"] += dt
                peak = r["peak_loading_pu"]
                r["peak_loading_pu"] = loading if peak is None else max(peak, loading)
                if loading > THERMAL_LIMIT_PU:
                    r["thermal_violation_s"] += dt
                    any_thermal = True
        if dt > 0:
            allocated, actual = fsum(h["request"].values()), fsum(deliveries)
            demand = effective.get(h["slot"], 0.0)
            net += max(0.0, allocated - actual) * integrated
            unallocated += max(0.0, demand - allocated) * integrated
            net_droop_shortfall += max(0.0, demand - actual) * integrated
            droop_wh += demand * integrated
            voltage_seconds += dt * any_voltage
            thermal_seconds += dt * any_thermal
            thermal_coverage += dt * all_thermal
    _same(covered, horizon - start, TIME_EPS, "event-to-horizon integration coverage")
    for r in per.values():
        if r["thermal_observed_s"] < covered - TIME_EPS:
            r["thermal_violation_s"] = r["peak_loading_pu"] = None
    complete = (abs(thermal_coverage - covered) < TIME_EPS
                and all(r["voltage_inventory_verified"] and r["thermal_inventory_verified"] for r in per.values()))
    return dict(**frequency, event_write_s=start, event_release_s=release, horizon_s=horizon,
                scored_duration_s=covered, unserved_wh=fsum(r["unserved_wh"] for r in per.values()),
                requested_wh=fsum(r["requested_wh"] for r in per.values()), net_unserved_wh=net,
                unallocated_wh=unallocated, droop_demand_wh=droop_wh,
                net_droop_shortfall_wh=net_droop_shortfall, per_feeder=per,
                under_delivery_observed=any(r["first_two_shortfall_slots"] for r in per.values()),
                voltage_violation_s=voltage_seconds, thermal_violation_s=thermal_seconds if complete else None,
                constraint_coverage_complete=complete, dispatch_verified=dispatches is not None)
