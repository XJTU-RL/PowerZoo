"""多独立 DSSSession 并发管理与物理状态快照/回滚轻原语（纯 OpenDSS，不绑定 MATLAB）。

适用于多馈线协调仿真、同前缀反事实动作分岔对照与并行物理核验。
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from envs.grid_common.session import DSSSession


@dataclass(frozen=True)
class FeederSpec:
    """单条独立配网馈线的会话构造描述。"""

    feeder_id: str
    folder: Path
    master: str = "network.dss"
    overlays: tuple[str, ...] = ()
    step_seconds: int = 3600


@dataclass(frozen=True)
class SessionSnapshot:
    """单个 DSSSession 的确定性物理与控制状态快照。"""

    feeder_id: str
    time_s: float
    capacitors: dict[str, tuple[int, ...]]
    regulators: dict[str, float]
    batteries: dict[str, dict[str, Any]]
    loads: dict[str, tuple[float, float]]
    pvs: dict[str, dict[str, Any]]
    svgs: dict[str, float]


def capture_snapshot(session: DSSSession, feeder_id: str = "default") -> SessionSnapshot:
    """捕获当前 DSSSession 的全部核心电气控制与负荷/储能/光伏/SVG 状态。"""
    capacitors = {
        name: tuple(int(x) for x in session.capacitor_state(name))
        for name in session.capacitors
    }
    regulators = {
        name: float(session.regulator_tap(name))
        for name in session.regulators
    }
    batteries = {}
    for name in session.batteries:
        element = f"Storage.{name}"
        pct_stored = float(session.read_property(element, "%stored"))
        batteries[name] = {
            "soc": pct_stored / 100.0,
            "pct_stored": pct_stored,
            "state": session.read_property(element, "State"),
            "kw": float(session.read_property(element, "kW")),
            "kvar": float(session.read_property(element, "kvar")),
        }
    loads = {}
    for name in session.loads:
        element = f"Load.{name}"
        loads[name] = (
            float(session.read_property(element, "kW")),
            float(session.read_property(element, "kvar")),
        )
    pvs = {}
    for name, dev in session.pvs.items():
        element = f"PVSystem.{name}"
        pvs[name] = {
            "irradiance": float(session.read_property(element, "Irradiance")),
            "temperature": float(session.read_property(element, "Temperature")),
            "pv_state": session._pv_snapshot(name),
            "fraction": float(dev.fraction),
            "q_fraction": float(dev.q_fraction),
        }
    svgs = {
        name: float(session.read_property(f"Generator.{name}", "kvar"))
        for name in session.svgs
    }
    return SessionSnapshot(
        feeder_id=feeder_id,
        time_s=float(session.time_s),
        capacitors=capacitors,
        regulators=regulators,
        batteries=batteries,
        loads=loads,
        pvs=pvs,
        svgs=svgs,
    )


def restore_snapshot(session: DSSSession, snapshot: SessionSnapshot) -> None:
    """将 DSSSession 精确恢复到指定快照并重解静态潮流验证一致性。"""
    session._pending = False
    session._solved = False
    session._failed = False
    session.trace.clear()
    session.native.Solution.dblHour = float(snapshot.time_s) / 3600.0

    for name, (kw, kvar) in snapshot.loads.items():
        session.command(f"Edit Load.{name} kW={kw:.15g} kvar={kvar:.15g}")
    for name, pdata in snapshot.pvs.items():
        session.command(
            f"Edit PVSystem.{name} Irradiance={pdata['irradiance']:.15g} "
            f"Temperature={pdata['temperature']:.15g}"
        )
        session._restore_pv(name, pdata["pv_state"])
        session.pvs[name].fraction = float(pdata["fraction"])
        session.pvs[name].q_fraction = float(pdata["q_fraction"])
    for name, states in snapshot.capacitors.items():
        vec = " ".join(str(int(x)) for x in states)
        session.command(f"Edit Capacitor.{name} states=[{vec}]")
    for name, tap in snapshot.regulators.items():
        dev = session.regulators[name]
        session.command(f"Edit Transformer.{dev.transformer} wdg={dev.tap_winding} tap={tap:.15g}")
    for name, bdata in snapshot.batteries.items():
        state_str = (bdata["state"] or "IDLING").strip()
        pct = float(bdata["pct_stored"])
        kw = float(bdata["kw"])
        kvar = float(bdata["kvar"])
        if state_str.lower() == "idling":
            session.command(
                f"Edit Storage.{name} %stored={pct:.15g} kW=0 kvar={kvar:.15g} State=IDLING"
            )
        else:
            session.command(
                f"Edit Storage.{name} %stored={pct:.15g} State={state_str} "
                f"kW={kw:.15g} kvar={kvar:.15g}"
            )
        session.batteries[name].soc = float(bdata["soc"])
    for name, kvar in snapshot.svgs.items():
        session.command(f"Edit Generator.{name} kvar={kvar:.15g}")

    session.solve()


def read_feeder_summary(session: DSSSession) -> dict[str, Any]:
    """读取单条馈线的标准化物理摘要（源端 PCC 功率、网损、相电压极值与储能 SOC）。"""
    names = list(session.native.AllNodeNames)
    vals = list(session.native.AllBusVmagPu)
    phase_v = [
        float(v)
        for node, v in zip(names, vals)
        if node.rpartition(".")[2] in ("1", "2", "3")
    ]
    total_p, total_q = session.total_power()
    loss_p, loss_q = session.total_loss()
    return {
        "converged": bool(session.native.Solution.Converged),
        "time_s": float(session.time_s),
        "pcc_import_kw": round(float(-total_p), 6),
        "pcc_import_kvar": round(float(-total_q), 6),
        "loss_kw": round(float(loss_p), 6),
        "loss_kvar": round(float(loss_q), 6),
        "phase_nodes": len(phase_v),
        "v_min_pu": round(min(phase_v), 6) if phase_v else None,
        "v_max_pu": round(max(phase_v), 6) if phase_v else None,
        "v_mean_pu": round(float(np.mean(phase_v)), 6) if phase_v else None,
        "bat_soc": {n: round(float(b.soc), 6) for n, b in session.batteries.items()},
        "phase_voltages_pu": phase_v,
    }


class MultiFeederSessionManager:
    """管理多条独立 OpenDSS 馈线上下文，支持统一快照、回滚与同前缀反事实对照。"""

    def __init__(self, specs: list[FeederSpec]):
        if not specs:
            raise ValueError("specs 不能为空")
        ids = [s.feeder_id for s in specs]
        if len(set(ids)) != len(ids):
            raise ValueError(f"feeder_id 存在重复：{ids}")
        self._specs = {s.feeder_id: s for s in specs}
        self._sessions: dict[str, DSSSession] = {}
        try:
            for spec in specs:
                session = DSSSession(
                    spec.folder,
                    spec.master,
                    overlays=spec.overlays,
                    step_seconds=spec.step_seconds,
                )
                session.reset(seconds=0)
                session.solve()
                self._sessions[spec.feeder_id] = session
        except Exception:
            self.close()
            raise

    def reset_all(self, seconds: float = 0.0) -> None:
        """将全部馈线会话重设到指定时刻并重解初始潮流基态。"""
        for sess in self._sessions.values():
            sess.reset(seconds=seconds)
            sess.solve()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    @property
    def feeder_ids(self) -> list[str]:
        return list(self._sessions)

    def session(self, feeder_id: str) -> DSSSession:
        if feeder_id not in self._sessions:
            raise KeyError(f"未知馈线 ID：{feeder_id}")
        return self._sessions[feeder_id]

    def snapshot_all(self) -> dict[str, SessionSnapshot]:
        return {
            fid: capture_snapshot(sess, feeder_id=fid)
            for fid, sess in self._sessions.items()
        }

    def restore_all(self, snapshots: Mapping[str, SessionSnapshot]) -> None:
        missing = set(self._sessions) - set(snapshots)
        if missing:
            raise ValueError(f"快照缺少馈线：{sorted(missing)}")
        for fid, sess in self._sessions.items():
            restore_snapshot(sess, snapshots[fid])

    def step_feeders(
        self,
        commands_by_feeder: Mapping[str, Mapping[str, Mapping[str, Any]]],
        *,
        step_seconds: Optional[int] = None,
    ) -> dict[str, dict[str, Any]]:
        """对指定馈线同步施加控制指令、推进一个步长并返回各馈线物理摘要。"""
        unknown = set(commands_by_feeder) - set(self._sessions)
        if unknown:
            raise KeyError(f"包含未知馈线 ID：{sorted(unknown)}")
        summaries = {}
        for fid, sess in self._sessions.items():
            if step_seconds is not None:
                sess.step_seconds = int(step_seconds)
            sess.begin_interval(sess.time_s)
            req = commands_by_feeder.get(fid)
            if req:
                sess.apply(req)
            sess.solve()
            sess.finish_interval()
            summaries[fid] = read_feeder_summary(sess)
        return summaries

    def branch_counterfactual(
        self,
        snapshots: Mapping[str, SessionSnapshot],
        arm_a: Mapping[str, Mapping[str, Mapping[str, Any]]],
        arm_b: Mapping[str, Mapping[str, Mapping[str, Any]]],
        *,
        step_seconds: Optional[int] = None,
    ) -> dict[str, Any]:
        """从同一物理前缀快照分岔执行 Arm A 与 Arm B，并在完成后恢复原快照。"""
        self.restore_all(snapshots)
        res_a = self.step_feeders(arm_a, step_seconds=step_seconds)
        self.restore_all(snapshots)
        res_b = self.step_feeders(arm_b, step_seconds=step_seconds)
        self.restore_all(snapshots)

        deltas = {}
        for fid in self._sessions:
            sa, sb = res_a[fid], res_b[fid]
            deltas[fid] = {
                "pcc_import_kw_diff": round(sb["pcc_import_kw"] - sa["pcc_import_kw"], 6),
                "loss_kw_diff": round(sb["loss_kw"] - sa["loss_kw"], 6),
                "v_mean_pu_diff": round(sb["v_mean_pu"] - sa["v_mean_pu"], 6)
                if sa["v_mean_pu"] is not None and sb["v_mean_pu"] is not None
                else None,
            }
        return {"arm_a": res_a, "arm_b": res_b, "delta_b_minus_a": deltas}

    def close(self) -> None:
        for sess in self._sessions.values():
            try:
                sess.close()
            except Exception:
                pass
        self._sessions.clear()
