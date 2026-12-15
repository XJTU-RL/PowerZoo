"""Causal BESS/PV actuation at a metered feeder port. Positive means support."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Resource:
    site: str
    copies: int
    pv_ratio: float
    rated_mw: float
    energy_mwh: float
    reserve_mw: float
    soc: float
    tau_battery_s: float
    tau_pv_s: float
    ramp_mw_s: float
    minimum_soc: float = 0.1
    maximum_soc: float = 0.9
    efficiency: float = 0.95
    solar_share: float = 0.2

    def __post_init__(self):
        if (
            not self.site
            or type(self.copies) is not int
            or self.copies <= 0
            or not all(
                math.isfinite(v) and v > 0
                for v in (
                    self.rated_mw,
                    self.energy_mwh,
                    self.reserve_mw,
                    self.tau_battery_s,
                    self.tau_pv_s,
                    self.ramp_mw_s,
                )
            )
            or not 0 <= self.minimum_soc <= self.soc <= self.maximum_soc <= 1
            or not 0 < self.solar_share < 1
            or not 0 < self.efficiency <= 1
            or not 0 <= self.pv_ratio <= 1
            or self.reserve_mw > self.rated_mw
        ):
            raise ValueError("invalid resource envelope")


@dataclass(frozen=True)
class Envelope:
    up: float
    down: float
    up_reason: str
    down_reason: str


def energy_bounds(spec, soc, seconds):
    """Nonnegative discharge/charge magnitudes sustained over seconds."""
    if (
        not math.isfinite(seconds)
        or seconds <= 0
        or not spec.minimum_soc <= soc <= spec.maximum_soc
    ):
        raise ValueError("invalid energy window or SOC")
    scale = spec.energy_mwh * 3600 / seconds
    return (
        (soc - spec.minimum_soc) * scale * spec.efficiency,
        (spec.maximum_soc - soc) * scale / spec.efficiency,
    )


def _toward(value, target, seconds, tau, limit):
    change = (target - value) * -math.expm1(-seconds / tau)
    return value + max(-limit, min(limit, change))


class Device:
    """The offer is a conservative ray (default 80% storage, 20% PV).

    Safety is rechecked on the exact pair after separate actuator dynamics.
    The offer is not the convex hull of a three-phase nonlinear feasible set.
    """

    def __init__(self, spec, plant, *, pv_extra_mw=0.0):
        self.spec, self.plant = spec, plant
        self.soc = spec.soc
        self.solar_share = spec.solar_share
        self.storage_share = 1 - self.solar_share
        self.battery = self.pv = 0.0
        self.pv_extra = pv_extra_mw
        self.base = plant.preview(0.0, pv_extra_mw)
        if not self.base["safe"]:
            raise ValueError(f"{spec.site}: infeasible initial flow")
        self.pv_headroom = plant.pv_rated_mw - plant.pv_base_mw - pv_extra_mw
        self.pv_reduction = plant.pv_base_mw + pv_extra_mw
        self.static = {
            direction: self._network_limit(direction) for direction in (1, -1)
        }

    def _network_limit(self, sign):
        high = min(
            self.spec.reserve_mw,
            (self.pv_headroom if sign > 0 else self.pv_reduction) / self.solar_share,
        )

        def trial(level):
            return self.plant.preview(
                self.storage_share * level * sign,
                self.pv_extra + self.solar_share * level * sign,
            )

        test = trial(high)
        if test["safe"]:
            return high, "reserve" if high == self.spec.reserve_mw else "pv"
        reason = "thermal" if test["loading"] > 1 else "voltage"
        low = 0.0
        for _ in range(16):
            mid = (low + high) / 2
            if trial(mid)["safe"]:
                low = mid
            else:
                high = mid
        return low, reason

    def _bounds(self, available, horizon_s, *, include_ramp):
        if not 0 <= available <= 1:
            raise ValueError("invalid availability")
        energy = energy_bounds(self.spec, self.soc, horizon_s)

        def bound(sign, e):
            return min(
                self.static[sign],
                (self.spec.reserve_mw * available, "availability"),
                (e / self.storage_share, "energy"),
                (
                    max(
                        0.0,
                        (
                            sign * (self.battery + self.pv)
                            + self.spec.ramp_mw_s * horizon_s
                        )
                        if include_ramp
                        else math.inf,
                    ),
                    "ramp",
                ),
                key=lambda x: x[0],
            )

        up, ur = bound(1, energy[0])
        down, dr = bound(-1, energy[1])
        return Envelope(up, down, ur, dr)

    def offer(self, available, horizon_s=1.0):
        return self._bounds(available, horizon_s, include_ramp=True)

    def advance(self, order, available, seconds):
        if not math.isfinite(order):
            raise ValueError("invalid order")
        spec = self.spec
        cap = self._bounds(available, seconds, include_ramp=False)
        target = max(-cap.down, min(cap.up, order))
        limit = spec.ramp_mw_s * seconds
        b = _toward(
            self.battery,
            self.storage_share * target,
            seconds,
            spec.tau_battery_s,
            self.storage_share * limit,
        )
        p = _toward(
            self.pv,
            self.solar_share * target,
            seconds,
            spec.tau_pv_s,
            self.solar_share * limit,
        )
        discharge, charge = energy_bounds(spec, self.soc, seconds)
        # Forced trips or an empty battery take precedence over a ramp command.
        b = min(b, discharge, self.storage_share * available * spec.reserve_mw)
        b = max(b, -charge, -self.storage_share * available * spec.reserve_mw)
        p = max(
            -self.solar_share * available * spec.reserve_mw,
            min(p, self.solar_share * available * spec.reserve_mw),
        )
        if abs(b) + abs(p) < 1e-10:
            b = p = 0.0
        flow = self.plant.preview(b, self.pv_extra + p) if b or p else self.base
        limited = not flow["safe"]
        if limited:
            # Never apply an unverified interpolation. Back off to the last safe pair.
            low, high = 0.0, 1.0
            flow = self.base
            for _ in range(14):
                fraction = (low + high) / 2
                candidate = self.plant.preview(
                    fraction * b, self.pv_extra + fraction * p
                )
                if candidate["safe"]:
                    low, flow = fraction, candidate
                else:
                    high = fraction
            b, p = b * low, p * low
        self.battery, self.pv = b, p
        cost = (b / spec.efficiency if b >= 0 else b * spec.efficiency) * seconds / 3600
        self.soc -= cost / spec.energy_mwh
        if not spec.minimum_soc - 1e-12 <= self.soc <= spec.maximum_soc + 1e-12:
            raise ValueError("storage energy imbalance")
        self.soc = min(spec.maximum_soc, max(spec.minimum_soc, self.soc))
        return dict(
            delivered_mw=self.base["p_mw"] - flow["p_mw"],
            delivered_mvar=self.base["q_mvar"] - flow["q_mvar"],
            order_mw=order,
            target_mw=target,
            battery_mw=b,
            pv_delta_mw=p,
            soc=self.soc,
            clipped_by_network=limited,
            **{key: flow[key] for key in ("vmin", "vmax", "loading", "p_mw", "q_mvar")},
        )
