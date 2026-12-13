"""资源仓可独立执行的标准库测试。"""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pack import build


class CatalogTest(unittest.TestCase):
    def setUp(self):
        self.catalog = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))

    def test_stable(self):
        original = build(self.catalog)
        self.assertEqual(original, build(json.loads(original)))

    def test_invalid_number(self):
        self.catalog["presets"][0]["values"]["kW"] = float("nan")
        with self.assertRaises(ValueError):
            build(self.catalog)

    def test_invalid_color(self):
        self.catalog["palettes"][0]["roofs"] = ["url(external)"]
        with self.assertRaises(ValueError):
            build(self.catalog)

    def test_duplicate(self):
        self.catalog["presets"].append(self.catalog["presets"][0])
        with self.assertRaises(ValueError):
            build(self.catalog)
