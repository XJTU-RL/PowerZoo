"""纯电气量测，覆盖中性线、不同绕组、缺测与停电相。"""

from types import SimpleNamespace

import pytest

from envs.grid_common.measurements import (
    line_loading,
    summarize_branch_stats,
    transformer_loading,
    voltage_summary,
)
from envs.grid_common.session import DSSSession
from envs.grid_common.state import GridState


def test_legacy_snapshot_does_not_imply_convergence_or_zero_load():
    frame = GridState(0, {}, {}, (0, 0), (0, 0), {}, None)
    assert frame.converged is None
    assert frame.total_load_kw is None
    assert frame.active_balance_error_kw is None


def test_line_excludes_neutral_and_rejects_misaligned_phases():
    line = {"normal_amps": 50, "currents_a": [40, 80, 60, 85], "nodes": [1, 0, 1, 0]}
    assert line_loading(line) == pytest.approx(1.2)
    assert line_loading({**line, "normal_amps": 0}) is None
    assert line_loading({**line, "normal_amps": float("nan")}) is None
    assert line_loading({**line, "nodes": [0] * 4}) is None
    with pytest.raises(ValueError):
        line_loading({**line, "nodes": [1]})


def test_transformer_uses_peak_phase_per_winding_and_own_rating():
    info = {"phases": 3, "conductors": 4, "currents_a": [3, 4, 5, 500, 7, 8, 12, 900]}
    assert transformer_loading(info, [5, 10]) == pytest.approx(1.2)
    assert transformer_loading(info, [5, 0]) is None
    assert transformer_loading(info, [5, float("nan")]) is None
    branches = {"a": {"loading_pu": 1.0000005}, "b": {"loading_pu": None}}
    assert summarize_branch_stats(branches)["branch_overload_count"] == 1
    assert summarize_branch_stats(branches, tolerance=1e-6)["branch_overload_count"] == 0


def test_voltage_summary_excludes_missing_buses_and_retains_measured_zero():
    summary = voltage_summary({"a": [], "b": [0.0, 1.0]}, 0.95, 1.05)
    assert summary["voltage_violation_rate"] == 0.5
    assert summary["voltage_violations_per_bus"] == 1.0
    assert summary["voltage_min_pu"] == 0.0
    empty = voltage_summary({"a": []}, 0.95, 1.05)
    assert all(value is None for value in empty.values())


def test_batch_voltage_read_rejects_truncated_measurements():
    native = SimpleNamespace(AllNodeNames=["n.1", "n.2"], AllBusVmagPu=[1.0])
    with pytest.raises(RuntimeError, match="长度不一致"):
        DSSSession._batch_phase_voltages(SimpleNamespace(native=native))
