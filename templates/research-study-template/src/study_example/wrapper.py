"""外层科研 Wrapper 示例：不修改 PowerZoo 源码即可注入自定义遥测账本与奖励 shaping。"""

import numpy as np


class StudyTelemetryWrapper:
    """包装 PowerZoo VVCEnv，记录每步原生 OpenDSS 物理账本并支持可选外层奖励项。"""

    def __init__(self, env, extra_voltage_penalty: float = 0.0):
        self._env = env
        self.extra_voltage_penalty = float(extra_voltage_penalty)
        self.ledger = []

    def __getattr__(self, name):
        return getattr(self._env, name)

    def reset(self, *args, **kwargs):
        self.ledger = []
        return self._env.reset(*args, **kwargs)

    def step(self, actions):
        obs, s_obs, rewards, dones, infos, avail = self._env.step(actions)
        info = infos[0] if isinstance(infos, (list, tuple)) else infos
        snapshot = self._read_physics(info)
        self.ledger.append(snapshot)

        if self.extra_voltage_penalty > 0.0:
            over = max(0.0, snapshot["v_max"] - 1.05) + max(0.0, 0.95 - snapshot["v_min"])
            shaped = np.asarray(rewards, dtype=np.float32) - self.extra_voltage_penalty * over
            return obs, s_obs, shaped, dones, infos, avail
        return obs, s_obs, rewards, dones, infos, avail

    def _read_physics(self, info):
        core = self._env.env
        circuit = core.circuit
        names = list(circuit.native.AllNodeNames)
        vals = list(circuit.native.AllBusVmagPu)
        phase_v = [
            float(v)
            for node, v in zip(names, vals)
            if node.rpartition(".")[2] in ("1", "2", "3")
        ]
        return {
            "dss_converged": bool(info.get("dss_converged")),
            "active_balance_error_kw": round(
                float(info.get("active_balance_error_kw", 0.0)), 6
            ),
            "cap_status": {
                n: [int(x) for x in circuit.capacitor_state(n)] for n in core.cap_names
            },
            "reg_taps": {
                n: round(float(circuit.regulator_tap(n)), 5) for n in core.reg_names
            },
            "bat_soc": {
                n: round(float(b.soc), 5) for n, b in circuit.batteries.items()
            },
            "phase_nodes": len(phase_v),
            "v_min": round(min(phase_v), 5),
            "v_max": round(max(phase_v), 5),
            "v_mean": round(float(np.mean(phase_v)), 5),
            "native_reward": round(float(info.get("reward_total", 0.0)), 5),
        }

    def close(self):
        return self._env.close()
