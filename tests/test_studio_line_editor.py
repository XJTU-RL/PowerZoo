"""Studio 双端线路地图编辑：资产注册与真实 13Bus 副本事务定向验证。"""

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from studio.adapters.powerzoo import NETWORKS, create
from studio.backend import ASSETS, WEB, Sessions

ROOT = Path(__file__).resolve().parents[1]


def _case_hashes(case_name="13Bus"):
    return {
        path: sha256(path.read_bytes()).digest()
        for path in (ROOT / "node_systems" / case_name).rglob("*")
        if path.is_file()
    }


def test_line_editor_asset_registered():
    assert ASSETS.get("/line_editor.js") == "line_editor.js"
    assert (WEB / "line_editor.js").is_file()


@pytest.mark.parametrize(
    "name, bus1, bus2, phases, length",
    [
        ("studio_tie", "Bus.671", "Bus.675", [1, 2, 3], 0.35),
        ("studio_tie_1p", "Bus.671", "Bus.652", [1], 0.2),
    ],
)
def test_13bus_line_editor_transaction_and_reread(name, bus1, bus2, phases, length):
    before_files = _case_hashes("13Bus")
    pool = Sessions(create, NETWORKS)
    opened = deepcopy(pool.handle("open", network="13Bus", wind=False))
    token = opened["token"]
    base_model = opened["model"]
    key = f"Line.{name}"

    def apply(changes, version):
        plan = dict(base_model["plan"], changes=changes)
        return pool.handle("model", token, version, plan=plan)

    line = dict(
        kind="Line",
        name=name,
        bus=bus1,
        bus2=bus2,
        phases=phases,
        values={"Length": length},
    )
    try:
        added = apply([line], opened["frame"]["version"])
        result_model = added["model"]
        result_frame = added["frame"]

        assert result_frame["converged"] is True
        assert result_model["sha"] != base_model["sha"]
        assert result_model["devices"].keys() == base_model["devices"].keys() | {key}

        device = result_model["devices"][key]
        assert device["kind"] == "Line"
        assert device["parents"] == [bus1, bus2]
        assert device["nodes"] == phases * 2
        suffix = "." + ".".join(map(str, phases))
        assert device["buses"] == [bus1[4:] + suffix, bus2[4:] + suffix]

        params = result_model["parameters"][key]
        assert params["Length"] == pytest.approx(length)
        assert params["units"] == "km"

        reading = result_frame["readings"][key]
        assert reading["closed"] is True
        assert len(reading["powers"]) == 2
        assert result_frame["losses"] != opened["frame"]["losses"]

        # 撤回后应恢复基线指纹与读数
        restored = apply([], result_frame["version"])
        assert restored["model"]["sha"] == base_model["sha"]
        assert restored["model"]["devices"] == base_model["devices"]
        assert restored["frame"]["readings"] == opened["frame"]["readings"]
    finally:
        pool.handle("close", token)

    assert _case_hashes("13Bus") == before_files


def test_13bus_line_editor_rejections_leave_no_partial_state():
    before_files = _case_hashes("13Bus")
    pool = Sessions(create, NETWORKS)
    opened = deepcopy(pool.handle("open", network="13Bus", wind=False))
    token = opened["token"]
    base_model = opened["model"]
    version = opened["frame"]["version"]
    active = pool.active[token][1]

    invalid_cases = [
        # 同一母线
        dict(kind="Line", name="bad_same", bus="Bus.671", bus2="Bus.671", phases=[1, 2, 3], values={"Length": 0.2}),
        # 不兼容相别：Bus.652 仅 A 相，Bus.611 仅 C 相
        dict(kind="Line", name="bad_phase", bus="Bus.652", bus2="Bus.611", phases=[1], values={"Length": 0.2}),
        # 电压基准不匹配：Bus.633 (2.4018 kV) vs Bus.634 (0.2771 kV)
        dict(kind="Line", name="bad_kv", bus="Bus.633", bus2="Bus.634", phases=[1, 2, 3], values={"Length": 0.2}),
        # 与既有线路重名
        dict(kind="Line", name="671680", bus="Bus.671", bus2="Bus.680", phases=[1, 2, 3], values={"Length": 0.2}),
        # 非法单位/字段
        dict(kind="Line", name="bad_unit", bus="Bus.671", bus2="Bus.675", phases=[1, 2, 3], values={"Length": 0.2, "units": "mi"}),
        # 非法长度
        dict(kind="Line", name="bad_len", bus="Bus.671", bus2="Bus.675", phases=[1, 2, 3], values={"Length": 0}),
    ]

    try:
        for bad in invalid_cases:
            plan = dict(base_model["plan"], changes=[bad])
            with pytest.raises(ValueError):
                pool.handle("model", token, version, plan=plan)
            assert pool.active[token][1] is active
            assert active.frame == opened["frame"]
            assert active.description() == base_model
            assert set(active.devices) == set(base_model["devices"])
            if bad["name"] != "671680":
                assert f"Line.{bad['name']}" not in active.devices
    finally:
        pool.handle("close", token)

    assert _case_hashes("13Bus") == before_files
