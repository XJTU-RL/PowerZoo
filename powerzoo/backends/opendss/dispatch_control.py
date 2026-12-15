"""控制权和控制前后同一时刻的物理对照。"""

from dataclasses import replace
from powerzoo.core.assessment import indicators, owned


def decide(box, point, before):
    if point.mode == "native":
        session = box.session
        session.solve(native_controls=True)
        actions = {}
        for name, reg in session.regulators.items():
            ratio = (session.regulator_tap(name) - reg.mintap) / (
                reg.maxtap - reg.mintap
            )
            actions["RegControl." + name] = round(ratio * reg.numtaps)
        for name, states in session.capacitors.items():
            if states:
                actions["Capacitor." + name] = int(sum(session.capacitor_state(name)))
        info = dict(commands=actions)
    elif point.mode == "rule":
        from powerzoo.core.operations import rule

        info = rule(point, before, box.specs, box.devices)
    else:
        info = box.policies[point.mode].decide(before)
    commands = info["commands"]
    if not commands.keys() <= set(owned(point.mode, box.specs)):
        raise ValueError("控制器输出了不属于该模式的设备")
    info.update(
        before=indicators(before),
        previous={k: point.values[k] for k in commands},
        previous_acted={k: point.acted[k] for k in commands if k in point.acted},
    )
    acted = {
        **point.acted,
        **{k: point.seconds for k, v in commands.items() if v != point.values[k]},
    }
    return replace(
        point, acted=acted, values={**point.values, **commands}, decision=info
    )
