"""共享可视化协议的合成多网络夹具和边界。"""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from powerzoo.contracts.visualization import SCHEMA, validate_visualization


@pytest.fixture
def example():
    path = Path(__file__).resolve().parents[1] / "studio/examples/visualization.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_shared_device_ids_are_scoped_and_zero_is_preserved(example):
    original = deepcopy(example)
    assert validate_visualization(example) is example
    assert example == original
    frame = example["runs"][0]["frames"][2]
    west = frame["networks"]["West"]
    east = frame["networks"]["East"]
    assert west["readings"]["Storage.s"]["active"] is False
    assert west["readings"]["Storage.s"]["powers"] == [[-4, 0]]
    assert east["readings"]["Storage.s"]["powers"] == [[4, 0]]
    assert west["agents"]["West/storage"]["credit"] is None


def test_sparse_frames_allow_unequal_issue_times(example):
    frame = example["runs"][1]["frames"][1]
    frame["issued_s"] = None
    frame["received_s"] = 2
    frame["networks"]["East"] = {"readings": {}}
    west = frame["networks"]["West"]
    west["readings"]["Storage.s"] = {"powers": [[None, 0]], "agent_id": None}
    west["agents"] = {"上下层": {"action": 0, "observation": [None, 0]}}
    validate_visualization(example)
    assert frame["networks"]["East"] == {"readings": {}}
    assert "active" not in west["readings"]["Storage.s"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", "unknown"),
        ("networks", {}),
        ("runs", []),
        ("runs/1/id", "A"),
        ("runs/0/source", "unknown"),
        ("runs/1/frames", []),
        ("runs/0/frames/1/t_s", 0),
        ("runs/1/frames/1/t_s", 1.5),
        ("runs/0/frames/0/t_s", -1),
        ("runs/0/frames/0/issued_s", 1),
        ("runs/0/frames/1/received_s", 0),
        ("runs/0/frames/1/networks", {}),
        ("networks/West/devices/Line.main/parents", ["Bus.1", "Bus.none"]),
        ("networks/West/devices/Storage.s/kind", "PVSystem"),
        ("networks/West/devices/Storage.s/parents", ["Bus.1", "Bus.2"]),
        ("networks/West/devices/Bus.1/parents", ["Bus.2"]),
        ("networks/West/devices/Line.main/parents", ["Bus.2", "Bus.2"]),
        ("runs/0/frames/1/networks/East/readings", {"Bus.other": {}}),
        ("runs/0/frames/1/networks/East/agents", {"a": {"reward": True}}),
        ("runs/0/frames/1/networks/East/agents", {"a": {"action": [1, "2"]}}),
        ("runs/0/frames/1/networks/East/weather", {"cloud_pct": 101}),
    ],
)
def test_invalid_input(example, field, value):
    obj = example
    *parts, last = field.split("/")
    for part in parts:
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    obj[last] = value
    with pytest.raises(ValueError):
        validate_visualization(example)


@pytest.mark.parametrize(
    "fields",
    [
        {"powers": [[1]]},
        {"powers": [[1, 0], [-1, 0]]},
        {"powers": [[0, float("nan")]]},
        {"target_kw": float("inf")},
        {"set_kw": True},
        {"set_kvar": "0"},
        {"loading_pu": -1},
        {"active": 1},
        {"closed": 0},
        {"agent_id": ""},
        {"voltage_pu": {"A": -1}},
        {"soc": 1.1},
    ],
)
def test_invalid_measurements(example, fields):
    row = example["runs"][0]["frames"][0]["networks"]["East"]["readings"]["Storage.s"]
    row.update(fields)
    with pytest.raises(ValueError, match="Storage.s"):
        validate_visualization(example)


def test_network_and_run_bounds():
    devices = {f"Bus.{i}": {"kind": "Bus"} for i in range(256)}
    networks = {f"N{i}": {"devices": devices} for i in range(32)}
    frame = {"t_s": 0, "networks": {name: {"readings": {}} for name in networks}}
    runs = [{"id": str(i), "source": "observed", "frames": [frame]} for i in range(4)]
    doc = {"schema": SCHEMA, "networks": networks, "runs": runs}
    validate_visualization(doc)
    with pytest.raises(ValueError):
        validate_visualization(dict(doc, runs=runs + [dict(runs[0], id="5")]))
    with pytest.raises(ValueError):
        validate_visualization(
            dict(doc, networks={**networks, "extra": {"devices": devices}})
        )
    devices["Bus.extra"] = {"kind": "Bus"}
    with pytest.raises(ValueError):
        validate_visualization(doc)


def test_loading_ids_are_case_insensitive_within_one_network(example):
    west = example["networks"]["West"]["devices"]
    west["Storage.S"] = west["Storage.s"]
    with pytest.raises(ValueError, match="Storage.S"):
        validate_visualization(example)
