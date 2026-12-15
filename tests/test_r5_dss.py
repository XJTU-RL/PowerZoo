"""R5 device previews with real OpenDSS. The IEEE37 deck is an external input."""

from contextlib import ExitStack
import math
import os

import pytest

from envs.lfc.r5_dss import open_station


@pytest.mark.requires_opendss
@pytest.mark.parametrize(
    "site,copies,ratio,rated,inventory,p_base,delta",
    [
        ("IEEE13", 12, 0.30, 0.84, (41, 12, 10), 21.546218, 0.860100),
        pytest.param(
            "IEEE37",
            8,
            0.55,
            0.72,
            (117, 36, 8),
            8.806466,
            0.743553,
            marks=pytest.mark.requires_external_case,
        ),
        ("IEEE34", 4, 0.20, 0.24, (95, 32, 16), 5.218298, 0.297148),
    ],
)
def test_station_preview(site, copies, ratio, rated, inventory, p_base, delta):
    external = os.environ.get("STUDY_IEEE37")
    if site == "IEEE37" and not external:
        pytest.skip("set STUDY_IEEE37 to the pinned IEEE37 master")
    with open_station(site, external, copies, ratio) as plant:
        initial = plant.base
        assert initial["safe"] and initial["frequency_hz"] == 50
        assert (initial["voltage_channels"], initial["line_count"], initial["winding_count"]) == inventory
        assert initial["p_mw"] == pytest.approx(p_base, abs=2e-5)
        assert plant.pv_base_mw == pytest.approx(0.5 * ratio * plant.gross_load_mw)
        discharge, charge = plant.preview(rated, 0), plant.preview(-rated, 0)
        raise_pv, lower_pv = plant.preview(0, rated), plant.preview(0, -rated)
        assert initial["p_mw"] - discharge["p_mw"] == pytest.approx(delta, abs=2e-5)
        assert discharge["safe"] and raise_pv["safe"]
        assert raise_pv["p_mw"] < initial["p_mw"] < lower_pv["p_mw"]
        assert discharge["p_mw"] < initial["p_mw"] < charge["p_mw"]
        for reading in (initial, charge, discharge, raise_pv, lower_pv):
            assert math.isfinite(reading["q_mvar"])
            assert 0 < reading["loading"] < 1
        if site == "IEEE34":
            assert charge["vmin"] < 0.95 and not charge["safe"]
            assert lower_pv["vmin"] < 0.95 and not lower_pv["safe"]
            combined = plant.preview(rated, rated)
            assert combined["vmax"] > 1.05 and not combined["safe"]
        else:
            assert charge["safe"] and lower_pv["safe"]
            assert plant.preview(rated, rated)["safe"]
            assert plant.preview(-rated, -rated)["safe"]
        with pytest.raises(ValueError, match="PV"):
            plant.preview(0.0, -plant.pv_base_mw - 0.01)
        with pytest.raises(ValueError, match="nonfinite"):
            plant.preview(float("nan"), 0.0)
        # A rejected action cannot alter the subsequent meter, clock or regulator state.
        repeat = plant.preview(0.0, 0.0)
        for key in ("p_mw", "q_mvar", "vmin", "vmax", "loading"):
            assert repeat[key] == pytest.approx(initial[key], abs=2e-7)


@pytest.mark.requires_opendss
def test_replication_only_scales_power_and_preserves_context_isolation():
    with ExitStack() as stack:
        single = stack.enter_context(open_station("IEEE13", None, 1, 0.30))
        fleet = stack.enter_context(open_station("IEEE13", None, 12, 0.30))
        a = single.preview(0.07, -0.02)
        b = fleet.preview(0.84, -0.24)
        for key in ("p_mw", "q_mvar", "pv_base_mw", "gross_load_mw"):
            assert a[key] * 12 == pytest.approx(b[key], abs=2e-7)
        for key in ("vmin", "vmax", "loading"):
            assert a[key] == pytest.approx(b[key], abs=1e-9)


def test_external_deck_requires_approved_bytes(tmp_path):
    bad = tmp_path / "ieee37.dss"
    bad.write_text("clear")
    with pytest.raises(ValueError, match="checksum"):
        with open_station("IEEE37", bad, 8, 0.55):
            pytest.fail("invalid master reached a live station")


@pytest.mark.parametrize(
    "args", [("IEEE13", 0, 0.3), ("IEEE13", 1.5, 0.3), ("IEEE34", 2, -1.0), ("unknown", 3, 0.4)]
)
def test_invalid_scenario(args):
    site, copies, ratio = args
    with pytest.raises(ValueError):
        with open_station(site, None, copies, ratio):
            pytest.fail("invalid station created")
