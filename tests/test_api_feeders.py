"""Use native OpenDSS for the redistributable feeder inputs, without MATLAB."""

from contextlib import contextmanager
from pathlib import Path

import pytest

from envs.lfc import feeders
from envs.lfc.diagnostics.ieee34_bus8 import ObservedReference
from envs.lfc.multifeeder import load_scenario
from scripts.check_lfc34_flexible_load import ROOT, native

MASTER13 = ROOT / "node_systems/13Bus/IEEE13Nodeckt.dss"


def test_ieee13_measurements_are_isolated_and_repeatable():
    cfg = load_scenario()
    cwd = Path.cwd()
    with feeders.local_plant(MASTER13, cfg, "IEEE13") as first, feeders.local_plant(
        MASTER13, cfg, "IEEE13"
    ) as second:
        assert first.ctx is not second.ctx
        initial = feeders.device_observations(first)
        assert initial == feeders.device_observations(second)
        assert initial["pcc_kw_kvar"] == pytest.approx([2113.74437, 642.84381], abs=1e-3)
        assert len(initial["voltage_pu"]) == 41
        assert initial["storage"]["Storage.lfc1"]["soc"] == pytest.approx(0.55)
        assert initial["thermal_coverage"]["complete"]
        assert first.ctx.AllowChangeDir is False
        topology = feeders.topology(first)
        assert topology["voltage_basis"] == "phase"
        assert topology["elements"]["storage.lfc1"] == [["680.1", "680.2", "680.3"]]
        assert topology["elements"]["pvsystem.lfc"] == [["675.1", "675.2", "675.3"]]
        assert topology["voltage_channels"] == sorted(initial["voltage_pu"])
        assert [r["veto"] for r in first.candidates()] == [[], [], [], ["inverter"], ["ramp"], ["inverter"]]
        assert feeders.device_observations(first) == initial
        rows = [first.execute(idx) for idx in (0, 2, 4, 0)]
        assert [row["delivered_kw"] for row in rows] == pytest.approx([0, 4.11746, 6.18162, 0], abs=0.001)
        reading = feeders.device_observations(first)
        assert reading["time_s"] == 4
        assert reading["storage"]["Storage.lfc1"]["soc"] < 0.55
        assert reading["storage"]["Storage.lfc1"]["soc"] == rows[-1]["soc_after"][0]
        assert feeders.device_observations(second) == initial
        reading["voltage_pu"].clear()
        assert len(first.last["voltage"]) == 41
        assert first.history == [0, 2, 4, 0]
    assert Path.cwd() == cwd


def test_ieee34_active_power_and_thermal_readback(tmp_path):
    # A live operating point is sufficient for this low-level plant regression.
    # open_plants separately enforces the approved external report's digest.
    cfg = load_scenario()
    deck = native.archived_deck(ROOT, tmp_path)
    snapshot, _ = native.run_arm(deck, (0.0, 0.0), 0)
    local = ObservedReference(
        "local regression only",
        tuple(sorted(name for name, _ in snapshot.phases_pu)),
        snapshot.taps,
        (-snapshot.source_terminal_kw, -snapshot.source_terminal_kvar),
    )
    with feeders.feeder(deck, local, cfg, "IEEE34") as plant:
        initial = feeders.device_observations(plant)
        assert initial["pcc_kw_kvar"] == pytest.approx([1493.31494, -135.86674], abs=0.001)
        assert len(initial["voltage_pu"]) == 95
        coverage = initial["thermal_coverage"]
        assert coverage["complete"]
        assert (coverage["line_count"], coverage["winding_count"]) == (32, 16)
        assert len(plant.last["phase_pq"]) > 0
        rows = [plant.execute(i) for i in (0, 2, 4, 0)]
        assert [row["delivered_kw"] for row in rows] == pytest.approx([0, 4.37124, 6.50482, 0], abs=0.001)
        assert plant.s == 4
        assert plant.soc() == rows[-1]["soc_after"]


def test_invalid_or_masked_action_cannot_advance_time():
    cfg = load_scenario()
    with feeders.local_plant(MASTER13, cfg, "IEEE13") as plant:
        for invalid in (True, -1, 6, 2.0, 3, 4):
            with pytest.raises(ValueError):
                plant.execute(invalid)
        cfg["storage_action_limit_kw"]["IEEE13"] = 0
        with pytest.raises(ValueError, match="inverter"):
            plant.execute(2)
        assert plant.s == 0 and plant.history == []
        assert plant.soc() == [0.55]


def test_input_integrity_before_engine_start(tmp_path):
    cfg = load_scenario()
    ref = tmp_path / "reference.json"
    ref.write_bytes(b"{}")
    altered = tmp_path / "ieee37.dss"
    altered.write_bytes(b"not the pinned circuit")
    with pytest.raises(ValueError, match="unapproved observed"):
        with feeders.open_plants(cfg, ref, altered):
            pytest.fail("unapproved reference accepted")
    with pytest.raises(ValueError, match="checksum mismatch"):
        with feeders.local_plant(altered, cfg, "IEEE37"):
            pytest.fail("unregistered IEEE37 master accepted")
    with pytest.raises(ValueError, match="master"):
        with feeders.local_plant(ref, cfg, "IEEE37"):
            pytest.fail("wrong circuit filename accepted")
    cfg["sites"] = list(reversed(cfg["sites"]))
    with pytest.raises(ValueError, match="IEEE34/13/37"):
        with feeders.open_plants(cfg, ref, altered):
            pytest.fail("wrong site order accepted")


def test_consumed_ieee13_dependency_is_verified(tmp_path):
    master = tmp_path / MASTER13.name
    master.write_bytes(MASTER13.read_bytes())
    (tmp_path / "IEEELineCodes.dss").write_bytes(b"wrong line codes")
    with pytest.raises(ValueError, match="IEEELineCodes"):
        with feeders.local_plant(master, load_scenario(), "IEEE13"):
            pytest.fail("unregistered line codes accepted")


def test_late_initialization_error_releases_prior_contexts(tmp_path, monkeypatch):
    # Contract-only test of the resource stack, independent of proprietary inputs.
    seen = []

    @contextmanager
    def context(path, *args):
        site = args[-1]
        if site == "IEEE37":
            raise ValueError("missing external inputs")
        seen.append(("open", site))
        try:
            yield object()
        finally:
            seen.append(("close", site))

    ref = tmp_path / "reference.json"
    ref.write_bytes(b"{}")
    monkeypatch.setattr(ObservedReference, "read_report", lambda _: object())
    monkeypatch.setattr(feeders, "feeder", context)
    monkeypatch.setattr(feeders, "local_plant", context)
    with pytest.raises(ValueError, match="missing external"):
        with feeders.open_plants(load_scenario(), ref, tmp_path / "ieee37.dss"):
            pytest.fail("partially initialized fleet was returned")
    assert seen == [("open", "IEEE34"), ("open", "IEEE13"), ("close", "IEEE13"), ("close", "IEEE34")]
