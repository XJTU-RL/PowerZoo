"""固定动作、反馈规则和 VVC 原生控制参考。均不接管训练路径。"""

import numpy as np


FIXED_TARGETS = {
    "hold": lambda n: n // 2,
    "all_low": lambda n: 0,
    "all_high": lambda n: n - 1,
}
VVC_REFERENCES = ("voltage_rule", "native")
BASELINES = (*FIXED_TARGETS, *VVC_REFERENCES)


def _valid_indices(space, mask):
    if mask is None:
        return np.arange(space.n)
    flat = np.asarray(mask).reshape(-1)
    if len(flat) < space.n:
        raise ValueError("动作掩码长度不足")
    valid = np.flatnonzero(flat[: space.n] > 0.5)
    if not valid.size:
        raise ValueError("动作掩码没有可行动作")
    return valid


def check_vvc_reference(core):
    if not core.controlled_regs or core.pv_names or core.svg_names:
        raise ValueError("当前 VVC 参考要求可控调压器且不含 PV/SVG")
    if not all(hasattr(space, "n") for space in core.agent_spaces):
        raise ValueError("当前 VVC 参考仅支持离散设备")


def _mechanical_targets(core, name):
    """仅用上一步监测母线电压。升压侧低压时上调一档，高压时下调一档。"""

    def direction(kind, device):
        if name == "hold":
            return 0
        values = core.monitored_voltages(kind, device)
        if not values:
            raise ValueError(f"电压规则缺少 {device} 监测母线的有效量测")
        under = max(0.0, core.config.voltage_min - min(values))
        over = max(0.0, max(values) - core.config.voltage_max)
        return int(under > over) - int(over > under)

    targets = []
    for cap in core.controlled_caps:
        current = core.obs["cap_statuses"][cap]
        change = direction("capacitor", cap)
        targets.append(int(change > 0) if change else current)
    for reg in core.controlled_regs:
        tap = core.obs["reg_statuses"][reg]
        change = direction("regcontrol", reg)
        if change:
            change *= core.raise_direction(reg)
        targets.append(round(tap * (core.reg_act_num - 1)) + change)
    return targets


def _continuous_choice(space, name):
    if name == "all_low":
        return np.where(np.isfinite(space.low), space.low, -1.0)
    if name == "all_high":
        return np.where(np.isfinite(space.high), space.high, 1.0)
    return np.clip(np.zeros(space.shape), space.low, space.high)


def policy_for(name, core, spaces, *, family):
    if name == "voltage_rule":
        check_vvc_reference(core)
    elif name not in FIXED_TARGETS:
        raise ValueError(f"未注册的动作基线：{name}")

    # 故障恢复各组的 0 是等待，VVC 的储能中位对应空闲。
    pick = FIXED_TARGETS.get(name, FIXED_TARGETS["hold"])
    if family == "dsr" and name == "hold":
        pick = FIXED_TARGETS["all_low"]
    mechanical = name in ("hold", "voltage_rule") and hasattr(core, "controlled_regs")

    def act(obs, avail, reset_flag):
        targets = _mechanical_targets(core, name) if mechanical else []
        actions = []
        for index, space in enumerate(spaces):
            if hasattr(space, "n"):
                valid = _valid_indices(space, avail[index] if avail is not None else None)
                target = targets[index] if index < len(targets) else pick(space.n)
                choice = valid[np.argmin(abs(valid - target))]
                actions.append([int(choice)])
            elif hasattr(space, "low"):
                actions.append(np.asarray(_continuous_choice(space, name), dtype=np.float32))
            else:
                raise ValueError(f"固定基线不支持动作空间 {space}")
        return actions

    return act


def sequential_actions(name, spaces):
    if name not in FIXED_TARGETS:
        raise ValueError(f"顺序任务不支持的基线：{name}")
    picks = [int(FIXED_TARGETS[name](space.n)) for space in spaces]
    return picks[0], picks[1:]
