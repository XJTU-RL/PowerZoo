"""Synthetic contract checks for the independent 50 Hz replay adapter."""

from contextlib import contextmanager
import csv
import json
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree
import re

import pytest

from envs.lfc.multifeeder.scenario import ROOT, _source
from envs.lfc import r5_native
from envs.lfc.r5_native import DT, commands, measure
from envs.lfc.r5_native.batch import run_batch


def test_50hz_adapter_accounts_for_all_nominal_frequency_fields():
    fields = set()
    with ZipFile(ROOT / _source()["model"]) as archive:
        for name in archive.namelist():
            if not name.startswith("simulink/systems/") or not name.endswith(".xml"):
                continue
            xml = ElementTree.fromstring(archive.read(name))
            for block in xml.findall("Block"):
                for p in block.iter("P"):
                    if p.text == "60" and p.get("Name") not in {
                        "Position",
                        "ZOrder",
                        "Port",
                    }:
                        fields.add((int(block.get("SID")), p.get("Name")))
    setup = Path(r5_native.__file__).with_name("r5_setup.m").read_text()
    parsed = {
        (int(s), key)
        for key, numbers in re.findall(
            r"'(\w+)',\s*\[?([0-9 ]+)", setup.split("groups = {")[1].split("};")[0]
        )
        for s in numbers.split()
    }
    assert len(fields) == 58 and fields == parsed


def test_absolute_dynamic_load_sign_units_and_timestamps():
    added = {"IEEE13": (1.0, 0.5), "IEEE34": (2.0, 0.0), "IEEE37": (0.25, -0.05)}
    rows = commands(18.0, [(30.02, added), (60.02, dict.fromkeys(added, (0.0, 0.0)))])
    assert [r[0] for r in rows] == pytest.approx([0, 30, 30.02, 60, 60.02, 100])
    assert rows[0][3:] == [90e6, 30e6, 20000.0, 20000.0]
    assert rows[1][3] == 108e6
    assert rows[2][1] == pytest.approx(rows[0][1] - 2e6)
    assert rows[2][3:] == [107e6, 29.5e6, -230000.0, 70000.0]
    assert rows[3][3] == 89e6
    assert rows[4][1:] == rows[5][1:] == rows[0][1:]


def test_bad_replay_fails_before_opening_engine():
    with pytest.raises(ValueError, match="site"):
        commands(18.0, [(35.0, {"IEEE13": (0, 0)})])
    with pytest.raises(ValueError, match="20 ms"):
        commands(18.0, [(30.01, {})])
    with pytest.raises(ValueError, match="nonnegative"):
        commands(-1.0)


def test_trace_gates_do_not_recenter_samples():
    rows = [(k * DT, 50.004) for k in range(5001)]
    rows[1550] = (31.0, 49.906)
    result = measure(rows)
    assert result["warm_ok"] and result["nadir_s"] == 31.0
    assert result["drop_hz"] == pytest.approx(0.098)
    rows[1050] = (21.0, 50.002)
    assert not measure(rows)["warm_ok"]
    with pytest.raises(ValueError, match="20 ms"):
        measure(rows[:-1])


def test_invalid_blank_prevents_step_and_keeps_evidence(tmp_path):
    calls = []

    @contextmanager
    def simulated():
        def run(rows, dest):
            calls.append(rows)
            with dest.open("x") as f:
                csv.writer(f).writerows((i * DT, 49.99) for i in range(5001))

        yield run

    dest = tmp_path / "invalid"
    with pytest.raises(ValueError, match="warmup"):
        run_batch(dest, {"step18": (18.0, [])}, session=simulated)
    assert len(calls) == 1 and not (dest / "step18.csv").exists()
    assert not json.loads((dest / "blank.json").read_bytes())["warm_ok"]


def test_reject_two_timestamps_mapped_to_same_solver_tick():
    zero = {"IEEE13": (0.0, 0.0), "IEEE34": (0.0, 0.0), "IEEE37": (0.0, 0.0)}
    with pytest.raises(ValueError, match="20 ms"):
        commands(3, [(30, zero), (30.00000000001, zero)])


def test_batch_checks_the_prefix_in_addition_to_own_stability(tmp_path):
    @contextmanager
    def simulated():
        def run(rows, dest):
            initial = 50.0 if dest.stem == "blank" else 50.001
            with dest.open("x") as f:
                csv.writer(f).writerows((i * DT, initial) for i in range(5001))

        yield run

    with pytest.raises(ValueError, match="common prefix"):
        run_batch(tmp_path / "different", {"step6": (6.0, [])}, session=simulated)
