"""同刻重放规则控制时，闭锁时钟只保留此前已生效的动作。"""

from contextlib import closing

import pytest

from powerzoo.api import open_distribution
from powerzoo.backends.opendss.studies import hold


def test_rule_self_comparison_restores_deadtime():
    key = "RegControl.reg1"
    with closing(open_distribution()) as backend, closing(
        backend.create(step_s=60, mode="rule")
    ) as box:
        for seconds, prior, tap in [(0, None, 17), (60, 0, 17), (120, 0, 18)]:
            if seconds:
                box.run("step")
            point = box.history[-1]
            assert point.seconds == seconds
            assert point.values[key] == tap
            report = box.study(backend.create, "compare")
            replay = report["arms"]["rule"]
            assert replay["commands"] == point.decision["commands"]
            for field in ("grid_kw", "loss_kw", "violations"):
                assert replay["result"][field] == pytest.approx(report["baseline"][field])
            held = hold(point, key)
            if prior is None:
                assert key not in held.acted
            else:
                assert held.acted[key] == prior
            assert held.acted == {
                **{k: v for k, v in point.acted.items() if k != key},
                **({key: prior} if prior is not None else {}),
            }
            assert point.acted[key] == (120 if seconds == 120 else 0)
