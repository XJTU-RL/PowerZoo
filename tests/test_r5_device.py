"""R5 device physics. Analytic port fixtures isolate dynamics from feeder losses."""

from dataclasses import replace
import math

import pytest

from envs.lfc.r5_device import Device, Resource, energy_bounds


RESOURCE = Resource(
    site="IEEE13",
    copies=12,
    pv_ratio=0.30,
    rated_mw=2.0,
    energy_mwh=4.0,
    reserve_mw=1.0,
    soc=0.5,
    tau_battery_s=0.2,
    tau_pv_s=0.4,
    ramp_mw_s=100.0,
)


class Port:
    """Affine import meters and optional limits on two different electrical stresses."""

    pv_rated_mw = 2.0
    pv_base_mw = 1.0

    def __init__(self, thermal=math.inf, voltage=math.inf, imbalance=math.inf):
        self.thermal = thermal
        self.voltage = voltage
        self.imbalance = imbalance

    def preview(self, battery_mw, pv_delta_mw):
        injection = battery_mw + pv_delta_mw
        loading = max(0.0, injection / self.thermal)
        low = 1.0 + min(0.0, injection / self.voltage) * 0.05
        high = 1.0 + max(0.0, (battery_mw - 4 * pv_delta_mw) / self.imbalance) * 0.05
        return dict(
            p_mw=10.0 - 1.02 * injection,
            q_mvar=2.0 - 0.08 * injection,
            vmin=low,
            vmax=high,
            loading=loading,
            safe=loading <= 1.0 and low >= 0.95 and high <= 1.05,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("minimum_soc", 0.6),
        ("soc", 0.91),
        ("maximum_soc", 1.01),
        ("tau_pv_s", 0.0),
        ("tau_battery_s", -1.0),
        ("ramp_mw_s", math.inf),
        ("energy_mwh", 0.0),
        ("pv_ratio", math.nan),
        ("efficiency", 1.01),
        ("copies", True),
        ("reserve_mw", 3.0),
    ],
)
def test_reject_invalid_resources(field, value):
    with pytest.raises(ValueError):
        replace(RESOURCE, **{field: value})


@pytest.mark.parametrize(
    "bad",
    [
        (math.nan, 1.0, 0.02),
        (0.1, -0.01, 0.02),
        (0.1, 1.1, 0.02),
        (0.1, math.nan, 0.02),
        (0.1, 1.0, 0.0),
        (0.1, 1.0, -0.02),
        (0.1, 1.0, math.inf),
    ],
)
def test_invalid_order_availability_or_duration_never_mutates_state(bad):
    d = Device(RESOURCE, Port())
    d.advance(0.2, 1.0, 0.02)
    before = (d.soc, d.battery, d.pv)
    with pytest.raises(ValueError):
        d.advance(*bad)
    assert (d.soc, d.battery, d.pv) == before


def test_delay_and_power_meter_are_relative_to_the_operating_point():
    d = Device(RESOURCE, Port(), pv_extra_mw=0.3)
    for _ in range(3):
        assert d.advance(0.0, 1.0, 0.02)["delivered_mw"] == 0.0
    elapsed = 0.0
    for dt in (0.02, 0.02, 0.06, 0.1, 0.2):
        r = d.advance(0.75, 1.0, dt)
        elapsed += dt
        b = 0.6 * (1 - math.exp(-elapsed / 0.2))
        p = 0.15 * (1 - math.exp(-elapsed / 0.4))
        assert r["battery_mw"] == pytest.approx(b)
        assert r["pv_delta_mw"] == pytest.approx(p)
        assert r["delivered_mw"] == pytest.approx(1.02 * (b + p))
        assert r["delivered_mvar"] == pytest.approx(0.08 * (b + p))
        assert r["p_mw"] + r["delivered_mw"] == pytest.approx(d.base["p_mw"])
    release = d.advance(0.0, 1.0, 0.1)
    assert release["battery_mw"] == pytest.approx(b * math.exp(-0.1 / 0.2))
    assert release["pv_delta_mw"] == pytest.approx(p * math.exp(-0.1 / 0.4))


def test_storage_energy_tracks_terminal_power_with_both_efficiency_directions():
    d = Device(RESOURCE, Port())
    changes = []
    for order, dt in ((0.8, 0.02), (0.6, 0.08), (-0.8, 0.8), (-0.9, 3.0), (0.0, 0.1)):
        before = d.soc
        state = d.advance(order, 1.0, dt)
        b = state["battery_mw"]
        delta = (before - d.soc) * RESOURCE.energy_mwh
        changes.append(delta)
        assert delta == pytest.approx(b * dt / 3600 * (1 / 0.95 if b >= 0 else 0.95), abs=1e-14)
    assert min(changes) < 0 < max(changes)


@pytest.mark.parametrize("direction,boundary", [(1, 0.1), (-1, 0.9)])
def test_energy_depletion_and_reversal(direction, boundary):
    spec = replace(RESOURCE, energy_mwh=0.001, soc=boundary + direction * 0.01, tau_battery_s=0.001)
    d = Device(spec, Port())
    upper, lower = energy_bounds(spec, d.soc, 1.0)
    limit = upper if direction == 1 else lower
    expected = 0.01 * 0.001 * 3600 * (0.95 if direction == 1 else 1 / 0.95)
    assert limit == pytest.approx(expected)
    envelope = d.offer(1.0, 1.0)
    assert (envelope.up_reason if direction == 1 else envelope.down_reason) == "energy"
    r = d.advance(direction * spec.reserve_mw, 1.0, 1.0)
    assert r["battery_mw"] == pytest.approx(direction * limit)
    assert r["soc"] == pytest.approx(boundary)
    assert abs(d.advance(direction, 1.0, 1.0)["battery_mw"]) < 1e-12
    assert direction * d.advance(-direction, 1.0, 1.0)["battery_mw"] < 0


def test_availability_derates_reserve_and_a_trip_overrides_ramp():
    d = Device(replace(RESOURCE, ramp_mw_s=0.5), Port())
    assert d.offer(1.0, 0.1).up == pytest.approx(0.05)
    assert d.offer(1.0, 0.1).up_reason == "ramp"
    assert d.offer(0.35, 1.0).up_reason == "availability"
    assert d.offer(0.35, 1.0).down == pytest.approx(0.35)
    d.advance(1.0, 1.0, 3.0)
    reduced = d.advance(1.0, 0.35, 0.02)
    assert reduced["target_mw"] == pytest.approx(0.35)
    assert reduced["battery_mw"] == pytest.approx(0.28)
    assert reduced["pv_delta_mw"] == pytest.approx(0.07)
    before = d.soc
    off = d.advance(1.0, 0.0, 0.02)
    assert off["battery_mw"] == off["pv_delta_mw"] == off["delivered_mw"] == 0.0
    assert d.soc == before
    assert 0.0 < d.advance(1.0, 1.0, 0.02)["delivered_mw"] < 0.02


@pytest.mark.parametrize("direction", [-1, 1])
def test_ramp_bound_is_not_filtered_a_second_time(direction):
    # Both actuators stay on their slew limits for the entire first half second.
    # The physical slope cannot collapse when the simulation interval is refined.
    spec = replace(RESOURCE, ramp_mw_s=1.0, tau_pv_s=0.2)
    for steps in (5, 25, 50):
        d = Device(spec, Port())
        dt = 0.5 / steps
        for _ in range(steps):
            old = d.battery + d.pv
            d.advance(direction, 1.0, dt)
            assert abs(d.battery + d.pv - old) <= dt + 1e-12
        assert d.battery + d.pv == pytest.approx(direction * 0.5, abs=1e-10)


def test_static_voltage_thermal_and_pv_offers_are_directional():
    d = Device(RESOURCE, Port(thermal=0.60, voltage=0.30))
    cap = d.offer(1.0)
    assert (cap.up_reason, cap.down_reason) == ("thermal", "voltage")
    assert 0.60 - 2**-16 <= cap.up <= 0.60
    assert 0.30 - 2**-16 <= cap.down <= 0.30
    for order, expected in ((3.0, cap.up), (-3.0, -cap.down)):
        row = d.advance(order, 1.0, 1.0)
        assert row["target_mw"] == pytest.approx(expected)
        assert row["loading"] <= 1 and row["vmin"] >= 0.95
    for shift in (0.95, -0.95):
        cap = Device(RESOURCE, Port(), pv_extra_mw=shift).offer(1.0)
        assert (cap.up_reason if shift > 0 else cap.down_reason) == "pv"
        assert (cap.up if shift > 0 else cap.down) == pytest.approx(0.25)


def test_dynamic_projection_uses_verified_pair_for_meter_and_energy():
    # Every 80/20 ray point is safe, but fast storage transiently outpaces PV.
    port = Port(imbalance=0.1)
    spec = replace(RESOURCE, tau_battery_s=0.02, tau_pv_s=1.0)
    d = Device(spec, port)
    assert d.offer(1.0, 0.1).up == 1.0
    r = d.advance(1.0, 1.0, 0.1)
    b, p = r["battery_mw"], r["pv_delta_mw"]
    assert r["clipped_by_network"]
    assert 0.1 - 2**-14 <= b - 4 * p <= 0.1 + 1e-12
    flow = port.preview(b, p)
    assert flow["safe"] and r["vmax"] == flow["vmax"]
    assert r["delivered_mw"] == pytest.approx(d.base["p_mw"] - flow["p_mw"])
    assert spec.soc - r["soc"] == pytest.approx(b * 0.1 / 3600 / 0.95 / spec.energy_mwh)


@pytest.mark.requires_opendss
def test_ieee34_real_feeder_limits_downward_service_without_changing_time():
    from envs.lfc.r5_dss import open_station

    spec = replace(RESOURCE, site="IEEE34", copies=4, pv_ratio=0.2, reserve_mw=0.24)
    with open_station(spec.site, None, spec.copies, spec.pv_ratio) as plant:
        d = Device(spec, plant)
        cap = d.offer(1.0)
        assert cap.up == 0.24 and cap.down_reason == "voltage"
        assert 0 < cap.down < cap.up
        assert not plant.preview(-0.8 * 0.24, -0.2 * 0.24)["safe"]
        for request in (-0.24, 0.24, 0.0):
            r = d.advance(request, 1.0, 1.0)
            assert 0.95 <= r["vmin"] <= r["vmax"] <= 1.05
            assert r["loading"] <= 1.0
            assert r["delivered_mw"] == pytest.approx(plant.base["p_mw"] - r["p_mw"])


def test_halving_storage_preserves_pv_headroom():
    device = Device(replace(RESOURCE, reserve_mw=0.6, solar_share=1/3), Port())
    reading = device.advance(1.0, 1.0, 20.)
    assert reading["battery_mw"] == pytest.approx(.4)
    assert reading["pv_delta_mw"] == pytest.approx(.2)
    with pytest.raises(ValueError):
        replace(RESOURCE, solar_share=1.)
