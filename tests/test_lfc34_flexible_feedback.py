from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.lfc.check_lfc34_bus8_loop import MANIFEST, ROOT, import_receiver, support


class FlexibleDemandPolicy(unittest.TestCase):
    def test_underfrequency_reduces_demand_and_ramps_back(self):
        cfg = json.loads(MANIFEST.read_text())["controller"]
        self.assertEqual(support(59.99, 60., 0., cfg), 5.)
        self.assertEqual(support(60., 60., 5., cfg), 0.)
        self.assertEqual(support(60.01, 60., 0., cfg), -5.)
        self.assertEqual(support(59.99, 60., 9., cfg), 10.)


class ReceiverProvenance(unittest.TestCase):
    def test_grid_common_rename_is_the_only_adapter_change(self):
        content = (ROOT / "envs/lfc/native_feeder_123.py").read_bytes()
        current = b"from envs.grid_common.session import DSSSession"
        self.assertEqual(content.count(current), 1)
        archived = content.replace(current, b"from envs.powergrid.session import DSSSession")
        self.assertEqual(
            sha256(archived).hexdigest(),
            "a8c3a7c93366288e775a1706ba92749088cf78f5ccd93f998a1d58312a79ad0a",
        )
        runtime = json.loads(MANIFEST.read_bytes())["runtime"]
        self.assertTrue(callable(import_receiver(ROOT, runtime)))

    def test_receiver_rejects_unregistered_adapter_bytes(self):
        runtime = json.loads(MANIFEST.read_bytes())["runtime"]
        original = Path.read_bytes

        def changed(path):
            content = original(path)
            if path == ROOT / "envs/lfc/native_feeder_123.py":
                return content + b"\n"
            return content

        with patch.object(Path, "read_bytes", changed):
            with self.assertRaisesRegex(ValueError, "receiver source mismatch envs/lfc/native_feeder_123"):
                import_receiver(ROOT, runtime)
