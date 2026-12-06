"""Masks and role pooling at the shared device-policy entry point."""
import unittest

from .clock_graph import Message
from .test_unified_marl import SITES, fixture
from .unified_marl import UnifiedPolicy


class EmptyRoleTests(unittest.TestCase):
    def test_missing_role_has_only_idle_action(self):
        ids = SITES[:2]
        ctrl, plants, _ = fixture(UnifiedPolicy(), ids, greedy=True)
        ctrl.graphs[ids[0]].pools[0] = []
        ctrl.graphs[ids[1]].pools[1] = []
        ctrl.commands.append(Message(22, 22., 22.1, 23., 25., dict.fromkeys(ids, 5.)))
        _, actions = ctrl.dispatch(23, 23., 22.8, .0001, plants)
        table = ctrl.cfg["actions_battery_pv_kw"]
        self.assertEqual(table[actions[ids[0]]][0], 0)
        self.assertEqual(table[actions[ids[1]]][1], 0)
        plants[ids[0]].candidates = lambda: [dict(veto=["voltage"]) for _ in table]
        with self.assertRaisesRegex(ValueError, "no physically admissible action"):
            ctrl.dispatch(23, 23., 22.8, .0001, plants)
