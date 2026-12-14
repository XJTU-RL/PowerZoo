"""多独立 DSSSession 并发隔离、精确快照恢复与同前缀反事实分岔回归测试。"""

from pathlib import Path
import numpy as np
import pytest

from envs.grid_common.multi_session import (
    FeederSpec,
    MultiFeederSessionManager,
    read_feeder_summary,
)

ROOT = Path(__file__).resolve().parents[1]


def _two_feeder_specs():
    return [
        FeederSpec("f13", ROOT / "node_systems/13Bus", "network.dss", step_seconds=3600),
        FeederSpec("f34", ROOT / "node_systems/34Bus", "network.dss", step_seconds=3600),
    ]


def test_multi_feeder_contexts_are_isolated_and_restore_snapshot_exactly():
    """改动一条馈线不得串扰另一条；snapshot -> step -> restore 必须逐相电压精确复原。"""
    with MultiFeederSessionManager(_two_feeder_specs()) as mgr:
        base_13 = read_feeder_summary(mgr.session("f13"))
        base_34 = read_feeder_summary(mgr.session("f34"))
        snaps = mgr.snapshot_all()

        # 仅向 f34 施加大幅度动作（所有电容关、调压器拉低、储能大功率充电），f13 保持无指令
        s34 = mgr.session("f34")
        f34_cmd = {
            **{f"Capacitor.{n}": {"state": 0} for n in s34.capacitors},
            **{f"RegControl.{n}": {"tap": dev.mintap} for n, dev in s34.regulators.items()},
            **{f"Storage.{n}": {"kw": -50.0} for n in s34.batteries},
        }
        after = mgr.step_feeders({"f34": f34_cmd})

        # f13 无任何控制动作，相电压与 PCC 功率必须与基态零偏差（无跨上下文串扰）
        assert np.allclose(
            after["f13"]["phase_voltages_pu"],
            base_13["phase_voltages_pu"],
            atol=1e-7,
            rtol=0.0,
        )
        assert after["f13"]["pcc_import_kw"] == pytest.approx(base_13["pcc_import_kw"], abs=1e-5)

        # f34 物理状态必须显著改变
        assert abs(after["f34"]["v_mean_pu"] - base_34["v_mean_pu"]) > 0.05
        assert after["f34"]["bat_soc"] != base_34["bat_soc"]

        # 精确恢复到分岔前快照
        mgr.restore_all(snaps)
        restored_13 = read_feeder_summary(mgr.session("f13"))
        restored_34 = read_feeder_summary(mgr.session("f34"))
        assert np.allclose(
            restored_13["phase_voltages_pu"],
            base_13["phase_voltages_pu"],
            atol=1e-7,
            rtol=0.0,
        )
        assert np.allclose(
            restored_34["phase_voltages_pu"],
            base_34["phase_voltages_pu"],
            atol=1e-7,
            rtol=0.0,
        )
        assert restored_34["bat_soc"] == base_34["bat_soc"]
        assert restored_34["time_s"] == base_34["time_s"]


def test_branch_counterfactual_produces_divergent_physics_and_restores_prefix():
    """同前缀分岔执行 Arm A（放电/升压）vs Arm B（充电/降压），并自动复原前缀。"""
    with MultiFeederSessionManager(_two_feeder_specs()) as mgr:
        prefix_snaps = mgr.snapshot_all()
        before_34 = read_feeder_summary(mgr.session("f34"))
        s34 = mgr.session("f34")

        arm_a = {
            "f34": {
                **{f"Capacitor.{n}": {"state": 0} for n in s34.capacitors},
                **{f"RegControl.{n}": {"tap": dev.mintap} for n, dev in s34.regulators.items()},
                **{f"Storage.{n}": {"kw": -60.0} for n in s34.batteries},
            }
        }
        arm_b = {
            "f34": {
                **{f"Capacitor.{n}": {"state": 1} for n in s34.capacitors},
                **{f"RegControl.{n}": {"tap": dev.maxtap} for n, dev in s34.regulators.items()},
                **{f"Storage.{n}": {"kw": 60.0} for n in s34.batteries},
            }
        }
        result = mgr.branch_counterfactual(prefix_snaps, arm_a, arm_b)
        assert result["arm_a"]["f34"]["converged"] is True
        assert result["arm_b"]["f34"]["converged"] is True
        assert result["delta_b_minus_a"]["f34"]["v_mean_pu_diff"] > 0.1
        assert abs(result["delta_b_minus_a"]["f34"]["pcc_import_kw_diff"]) > 50.0

        # 分岔调用完成后必须自动恢复到 prefix_snaps
        after_call_34 = read_feeder_summary(mgr.session("f34"))
        assert np.allclose(
            after_call_34["phase_voltages_pu"],
            before_34["phase_voltages_pu"],
            atol=1e-7,
            rtol=0.0,
        )
        assert after_call_34["bat_soc"] == before_34["bat_soc"]


def test_three_heterogeneous_feeders_with_pv_and_deterministic_replay():
    """三异构馈线（13Bus/34Bus_PV/123Bus）并发隔离、PV 快照恢复与重放确定性。"""
    specs = [
        FeederSpec("f13", ROOT / "node_systems/13Bus", "network.dss", step_seconds=60),
        FeederSpec(
            "f34pv",
            ROOT / "node_systems/34Bus_PV",
            "network.dss",
            overlays=("pv_systems_base.dss",),
            step_seconds=60,
        ),
        FeederSpec("f123", ROOT / "node_systems/123Bus", "network.dss", step_seconds=60),
    ]
    with MultiFeederSessionManager(specs) as mgr:
        assert mgr.feeder_ids == ["f13", "f34pv", "f123"]
        s34pv = mgr.session("f34pv")
        assert len(s34pv.pvs) > 0
        s34pv.set_pv_conditions(0.8, 25.0)
        s34pv.solve()

        snaps = mgr.snapshot_all()
        base_123 = read_feeder_summary(mgr.session("f123"))
        pv_name = next(iter(s34pv.pvs))
        cmd = {"f34pv": {f"PVSystem.{pv_name}": {"kw": 10.0, "kvar": -5.0}}}

        run1 = mgr.step_feeders(cmd)
        # f123 不受 f34pv 改动影响
        assert np.allclose(
            run1["f123"]["phase_voltages_pu"],
            base_123["phase_voltages_pu"],
            atol=1e-7,
            rtol=0.0,
        )

        # 恢复后再执行同指令，物理结果必须完全一致
        mgr.restore_all(snaps)
        run2 = mgr.step_feeders(cmd)
        for fid in ("f13", "f34pv", "f123"):
            assert np.allclose(
                run2[fid]["phase_voltages_pu"],
                run1[fid]["phase_voltages_pu"],
                atol=1e-7,
                rtol=0.0,
            )
            assert run2[fid]["pcc_import_kw"] == pytest.approx(run1[fid]["pcc_import_kw"], abs=1e-6)


def test_multi_feeder_rejects_empty_or_duplicate_ids():
    with pytest.raises(ValueError, match="不能为空"):
        MultiFeederSessionManager([])
    dup = [
        FeederSpec("same", ROOT / "node_systems/13Bus"),
        FeederSpec("same", ROOT / "node_systems/34Bus"),
    ]
    with pytest.raises(ValueError, match="重复"):
        MultiFeederSessionManager(dup)
