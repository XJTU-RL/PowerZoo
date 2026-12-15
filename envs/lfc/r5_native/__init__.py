"""IEEE9 private 50 Hz calibration and time-indexed incremental PCC replay.

Python power units are MW/MVAr. Positive PCC support reduces net grid demand.
Every replay uses one previously validated blank in the same MATLAB session.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

from envs.lfc.multifeeder.scenario import SITES, verify_topology


DT = 0.02
HORIZON = 100
START = 30
RELEASE = 60


def commands(step_mw, pcc=()):
    """Build [seconds,P8,Q8,P6,Q6,P5,Q5] in W/var, using right-continuous holds.

    Each optional change is (write_s, {site: (support_MW, support_MVAr)}).
    Supply all three sites at each change, including explicit zero on withdrawal.
    """
    if type(step_mw) not in (int, float) or not math.isfinite(step_mw) or step_mw < 0:
        raise ValueError("step must be finite and nonnegative")
    ports = verify_topology()["ports"]
    anchor = [float(v) * 1000 for name in SITES for v in ports[name]["anchor_kw_kvar"]]
    snapshots = {0.0: [0.0] * 6}
    last = 0
    for t, values in pcc:
        if type(t) not in (int, float) or not START <= t < HORIZON:
            raise ValueError("PCC writes must fall on the 20 ms service grid")
        tick = round(t / DT)
        if not (last < tick < round(HORIZON / DT) and abs(tick * DT - t) < 1e-9):
            raise ValueError(
                "PCC write times must increase on the 20 ms grid after warmup"
            )
        if set(values) != set(SITES) or any(len(values[s]) != 2 for s in SITES):
            raise ValueError("missing or malformed PCC site")
        support = [float(v) * 1e6 for s in SITES for v in values[s]]
        if not all(math.isfinite(v) for v in support):
            raise ValueError("nonfinite PCC change")
        snapshots[tick * DT] = support
        last = tick
    rows = []
    for t in sorted(set(snapshots) | {START, RELEASE, HORIZON}):
        if t in snapshots:
            held = snapshots[t]
        net = [a - b for a, b in zip(anchor, held, strict=True)]
        if START <= t < RELEASE:
            net[2] += step_mw * 1e6
        if not all(math.isfinite(v) for v in net):
            raise ValueError("nonfinite aggregate load")
        rows.append([float(t), *net])
    return rows


def measure(samples):
    """Check the complete native Bus8 trace. No resampling or offset correction."""
    rows = list(samples)
    if len(rows) != round(HORIZON / DT) + 1 or not all(
        abs(t - k * DT) < 1e-7 and math.isfinite(hz) and hz > 0
        for k, (t, hz) in enumerate(rows)
    ):
        raise ValueError("incomplete or invalid 20 ms native trace")
    warm = [hz for t, hz in rows if 20 <= t < START]
    center = math.fsum(warm) / len(warm)
    drift = max(warm) - min(warm)
    peak = max(abs(v - 50.0) for v in warm)
    tmin, nadir = min((p for p in rows if p[0] >= START), key=lambda p: p[1])
    return dict(
        warm_mean_hz=center,
        warm_max_error_hz=peak,
        warm_span_hz=drift,
        warm_ok=peak <= 0.005 and drift <= 0.001,
        nadir_hz=nadir,
        nadir_s=tmin,
        drop_hz=center - nadir,
        end_hz=rows[-1][1],
    )


def read_trace(path: Path):
    with path.open(encoding="utf-8") as f:
        return [(float(t), float(hz)) for t, hz in csv.reader(f)]
