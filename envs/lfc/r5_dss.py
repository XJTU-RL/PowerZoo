"""50 Hz snapshot response of identical feeder replicas for the R5 experiment.

A positive device setpoint increases active injection. PCC power retains the
opposite convention (positive import). The caller owns energy, ramp limits
and the clock. A preview changes the working solution, never time or taps.
"""

from contextlib import contextmanager
from hashlib import sha256
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .feeders import _DECKS
from .feeders.measurements import thermal_evidence
from .feeders.native import DESIGNS, phasors, tap_state, voltage


_ROOT = Path(__file__).resolve().parents[2] / "node_systems"
_34 = (
    "network.dss",
    {
        "network.dss": "97fa112cb3c9b1d8a726811b37d71955b0ef0774ac98b9bfe3182ec2eaee2427",
        "IEEELineCodes.dss": "f4cef900cd68b11959ab689082e5d579f56ebacde222389bf06f5baa5f46d5fc",
    },
)
_CHANNELS = {"IEEE13": 41, "IEEE34": 95, "IEEE37": 117}


def _snapshot_deck(site, ieee37, scratch):
    master, pins = _34 if site == "IEEE34" else _DECKS[site]
    directory = _ROOT / (site[-2:] + "Bus")
    if site == "IEEE37":
        if not ieee37 or Path(ieee37).name != master:
            raise ValueError("IEEE37 requires the original ieee37.dss path")
        directory = Path(ieee37).parent
    for filename, digest in pins.items():
        data = (directory / filename).read_bytes()
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"{site} source checksum mismatch: {filename}")
        if filename == master:
            # Set the fundamental before creating the circuit. Preserve each
            # LineCode's supplied impedance reference frequency. Let OpenDSS
            # evaluate its admittance at 50 Hz. Delay regulator action until
            # the intended load and PV operating point have been installed.
            data = re.sub(rb"(?im)^set defaultbasefrequency=60", b"", data)
            data = re.sub(rb"(?im)^clear", b"Clear\nSet DefaultBaseFrequency=50", data)
            data = re.sub(rb"(?im)^solve\s*$", b"", data)
        (scratch / filename).write_bytes(data)
    return scratch / master


def _initialize(ctx, site, deck):
    ctx.Text.Command = f"compile [{deck}]"
    c = ctx.ActiveCircuit
    ctx.Text.Command = "set mode=snapshot frequency=50 controlmode=static maxcontroliter=100 maxiterations=100 tolerance=1e-9"
    if site == "IEEE34":
        # Retain the source and compensation assumptions of the 34-bus study.
        ctx.Text.Command = "disable storage.batt1"
        ctx.Text.Command = "disable storage.batt2"
        ctx.Text.Command = "edit vsource.source pu=1.045"
        ctx.Text.Command = "new capacitor.study890 bus1=890.1.2.3 phases=3 conn=delta kv=4.16 kvar=75"
        multiplier = 0.75
        battery = [("890", 4.16), ("832", 24.9)]
        pv = ("832", 24.9)
    else:
        if site == "IEEE13":
            ctx.Text.Command = "disable generator.batt1"
        spec = DESIGNS[site]
        multiplier = spec["loadmult"]
        battery = [(bus, spec["kv"]) for bus in spec["buses"]]
        pv = (spec["pv_bus"], spec["kv"])
    ctx.Text.Command = "batchedit load..* model=1"
    ctx.Text.Command = f"set loadmult={multiplier}"
    gross_kw = 0.0
    for name in c.Loads.AllNames:
        c.Loads.Name = name
        gross_kw += c.Loads.kW * multiplier
    # Unity-PF constant-PQ equivalents. The original storage elements remain
    # disabled, so repeated previews cannot integrate or dispatch their SOC.
    for i, (bus, kv) in enumerate([*battery, pv]):
        ctx.Text.Command = (
            f"new generator.r5_{i} phases=3 bus1={bus}.1.2.3 conn=delta model=1 kv={kv} kw=0 kvar=0"
        )
    return gross_kw, len(battery)


class _Station:
    def __init__(self, ctx, site, deck, copies, pv_ratio):
        self._ctx = ctx
        self.site, self.copies = site, copies
        gross_kw, self._batteries = _initialize(ctx, site, deck)
        self.gross_load_mw = gross_kw * copies / 1000
        self.pv_rated_mw = self.gross_load_mw * pv_ratio
        self.pv_base_mw = self.pv_rated_mw * 0.5
        self._setpoints(0.0, self.pv_base_mw)
        c = ctx.ActiveCircuit
        c.Solution.Solve()
        if not c.Solution.Converged or not c.Solution.ControlActionsDone:
            raise ValueError(f"{site} failed to settle at 50 Hz")
        ctx.Text.Command = "set controlmode=off"
        self._taps = tap_state(c)
        self.base = self.preview(0.0, 0.0)

    def _setpoints(self, storage, pv):
        per_device = [storage / self._batteries] * self._batteries + [pv]
        for i, power in enumerate(per_device):
            self._ctx.Text.Command = f"edit generator.r5_{i} kw={power * 1000 / self.copies:.15g} kvar=0"
        return per_device

    def preview(self, battery_mw, pv_delta_mw):
        """Solve an absolute storage injection and an increment from baseline PV."""
        if not all(math.isfinite(v) for v in (battery_mw, pv_delta_mw)):
            raise ValueError("nonfinite device setpoint")
        pv = self.pv_base_mw + pv_delta_mw
        if not 0 <= pv <= self.pv_rated_mw:
            raise ValueError("PV output outside installed range")
        targets = self._setpoints(battery_mw, pv)
        c = self._ctx.ActiveCircuit
        c.Solution.SolveNoControl()
        if (
            not c.Solution.Converged
            or c.Solution.dblHour != 0
            or tap_state(c) != self._taps
            or c.Solution.Frequency != 50
            or c.Vsources.Frequency != 50
        ):
            raise ValueError(f"{self.site} invalid 50 Hz snapshot or changed time/taps")
        for i, target in enumerate(targets):
            if c.SetActiveElement(f"generator.r5_{i}") < 0:
                raise ValueError("missing device")
            actual = -sum(phasors(c.ActiveCktElement.Powers)) * self.copies / 1000
            if not abs(actual - target) <= 1e-5:
                raise ValueError(f"{self.site} device terminal power mismatch")
        p, q = (-float(v) * self.copies / 1000 for v in c.TotalPower)
        volts = voltage(c, self.site)
        thermal = thermal_evidence(c, detailed=False)
        coverage = thermal["thermal_coverage"]
        if (
            len(volts) != _CHANNELS[self.site]
            or not coverage["complete"]
            or not all(math.isfinite(v) for v in (p, q, *volts.values()))
        ):
            raise ValueError(f"{self.site} incomplete electrical measurements")
        low, high, loading = min(volts.values()), max(volts.values()), thermal["max_loading"]
        return dict(
            p_mw=p,
            q_mvar=q,
            vmin=low,
            vmax=high,
            loading=loading,
            safe=low >= 0.95 and high <= 1.05 and loading <= 1.0,
            frequency_hz=c.Solution.Frequency,
            voltage_channels=len(volts),
            gross_load_mw=self.gross_load_mw,
            pv_rated_mw=self.pv_rated_mw,
            pv_base_mw=self.pv_base_mw,
            line_count=coverage["line_count"],
            winding_count=coverage["winding_count"],
        )


@contextmanager
def open_station(site, ieee37, copies, pv_ratio):
    """Open one representative 50 Hz feeder. Aggregate powers only, never voltages.

    pv_ratio is installed PV / scaled gross nominal load. PV starts at half
    installed capacity. IEEE37 meters line pairs, IEEE13/34 meter phases.
    """
    import dss

    if site not in _CHANNELS or type(copies) is not int or copies < 1:
        raise ValueError("expected a known feeder and a positive integer replica count")
    if not math.isfinite(pv_ratio) or pv_ratio < 0:
        raise ValueError("expected a nonnegative PV ratio")
    with TemporaryDirectory() as tmp:
        deck = _snapshot_deck(site, ieee37, Path(tmp))
        ctx = dss.DSS.NewContext()
        ctx.AllowChangeDir = False
        try:
            yield _Station(ctx, site, deck, copies, pv_ratio)
        finally:
            ctx.ClearAll()
