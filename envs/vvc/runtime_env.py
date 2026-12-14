"""经典VVC任务：原生机械/Storage控制与独立电压、损耗、操作成本。"""

from envs.grid_common.control_env import DeviceControlEnv
from envs.vvc.vvc.vvc_config import VVCConfig


class Env(DeviceControlEnv):
    def __init__(self, folder_path, config):
        if not isinstance(config, VVCConfig):
            raise TypeError("VVC需要唯一加载器构造的VVCConfig")
        super().__init__(
            folder_path,
            config,
            config.overlays,
            pv_control_mode="fixed" if config.continuous_storage_only else "legacy",
            control_mechanics=not config.continuous_storage_only,
            light_state_read=getattr(config, "light_state_read", False),
            observation_mode=getattr(config, "observation_mode", "global"),
            components=getattr(config, "components", ()),
        )
        if config.continuous_storage_only and not self.bat_names:
            self.close()
            raise ValueError("continuous_storage_only 需要原生 Storage 设备")

    def monitored_voltages(self, kind, name):
        """返回上一步已解算的监测母线电压，供确定性对照使用。"""
        bus = self._device_bus(kind, name)
        return tuple(self.physical_state.voltages_pu.get(bus, {}).values())

    def raise_direction(self, name):
        """一次侧分接头反向调档才能提高二次侧电压。"""
        return -1 if self.circuit.regulators[name].tap_winding == 1 else 1

    def step_native_reference(self):
        """独立对照使用 DSS 原生机械控制与空闲储能，仅返回物理信息。"""
        if self.t >= self.horizon or self._diverged:
            raise RuntimeError("回合已结束，请先 reset")
        before = self.obs
        circuit = self.circuit
        try:
            circuit.begin_interval(float(self.profile[self.t, 0]))
            self._apply_data(self.t)
            circuit.apply({"Storage." + n: {"kw": 0.0} for n in self.bat_names})
            circuit.solve(native_controls=True)
            circuit.finish_interval()
        except RuntimeError as exc:
            if not circuit._failed:
                raise
            self._diverged = True
            return {"physical_failure": True, "failure_reason": str(exc)}
        self.t += 1
        self._observe()
        info = self._info()
        # 区间首末的净位置变化，无法推断内部控制迭代中的动作次数。
        info["capacitor_ctrl"] = sum(
            abs(self.obs["cap_statuses"][n] - before["cap_statuses"][n])
            for n in self.controlled_caps
        )
        info["regulator_ctrl"] = sum(
            abs(self.obs["reg_statuses"][n] - before["reg_statuses"][n]) * reg.numtaps
            for n, reg in circuit.regulators.items()
        )
        return info

    def _reward(self, capdiff, regdiff, soc_err, dis_err, pvdiff):
        c = self.config
        # 保留旧VVC的逐母线最差相上下界越限定义；真实失电相不被过滤，仅跳过无读数母线（如线间口径下的单相母线）。
        violations = {
            name: min(0, c.voltage_max - max(values))
            + min(0, min(values) - c.voltage_min)
            for name, values in self.obs["bus_voltages"].items()
            if values
        }
        voltage = sum(violations.values())
        power = -c.power_w * min(1, max(0, self.obs["power_loss_ratio"]))
        # regdiff是整个Tap范围的比例，换成原生实际档位数后计机械操作成本。
        taps = sum(
            d * r.numtaps for d, r in zip(regdiff, self.circuit.regulators.values())
        )
        control = -(
            c.cap_w * sum(capdiff)
            + c.reg_w * taps
            + c.dis_w * sum(dis_err)
            + (c.soc_w * sum(soc_err) if self.t == self.horizon else 0)
        )
        return power + voltage + control, {
            "vol_reward": voltage,
            "powerloss_reward": power,
            "ctrl_reward": control,
            "violated_nodes": [name for name, value in violations.items() if value < 0],
        }
