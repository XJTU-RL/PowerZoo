"""Check model ampacity, terminal conventions and incomplete thermal coverage."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import dss

from scripts.check_lfc34_flexible_load import ROOT, native
from .case_a_plant import thermal_evidence


class ThermalMeasurements(unittest.TestCase):
    def test_native_ieee34_lines_and_windings(self):
        ctx = dss.DSS.NewContext()
        ctx.AllowChangeDir = False
        self.addCleanup(ctx.ClearAll)
        with TemporaryDirectory() as scratch:
            circuit = native._configure(ctx, native.archived_deck(ROOT, Path(scratch)), (0., 0.))
            self.assertTrue(circuit.Solution.Converged)
            result = thermal_evidence(circuit, detailed=True)
            cover = result["thermal_coverage"]
            self.assertTrue(cover["complete"])
            self.assertEqual((cover["line_count"], cover["winding_count"]), (32, 16))
            self.assertEqual(set(cover["loading_pu"]), set(cover["measurements"]))
            self.assertEqual(result["max_loading"], max(cover["loading_pu"].values()))
            for key, row in cover["measurements"].items():
                if key.startswith("line."):
                    self.assertEqual(cover["loading_pu"][key], row["max_current_a"] / row["normal_a"])
                else:
                    self.assertEqual(cover["loading_pu"][key], max(row["max_phase_current_a"] / row["rated_a"],
                                                                 row["terminal_kva"] / row["rated_kva"]))
            for key, expected in (("transformer.xfm1:2", 500. / (4.16 * math.sqrt(3))),
                                  ("transformer.reg2b:1", 20000. / 14.376)):
                self.assertAlmostEqual(cover["measurements"][key]["rated_a"], expected)

            # A reduced model rating introduces an overload that must remain visible.
            ctx.Text.Command = "Edit Line.L1 NormAmps=1"
            circuit.Solution.SolveNoControl()
            overloaded = thermal_evidence(circuit, detailed=False)
            self.assertGreater(overloaded["thermal_coverage"]["loading_pu"]["line.l1"], 1.)
            self.assertGreater(overloaded["max_loading"], 1.)
            self.assertNotIn("measurements", overloaded["thermal_coverage"])

    def test_unusable_measurements_preserve_missing_channel(self):
        line = SimpleNamespace(Enabled=True, NumTerminals=2, NumConductors=1, NormalAmps=10.,
                               CurrentsMagAng=[4., 0., 3., 0.])
        xf = SimpleNamespace(Enabled=True, NumTerminals=2, NumConductors=1, NumPhases=1,
                             Powers=[1., 0., -1., 0.], CurrentsMagAng=[2., 0., 2., 0.],
                             NodeOrder=[1, 1], BusNames=["a.1", "b.1"])
        elements = {"Line.L": line, "Transformer.R": xf}
        circuit = SimpleNamespace(AllElementNames=list(elements), Transformers=SimpleNamespace(NumWindings=2, kVA=20., kV=4.))

        def select(name):
            circuit.ActiveCktElement = elements[name]
            return 1

        circuit.SetActiveElement = select
        clean = thermal_evidence(circuit, detailed=False)
        self.assertTrue(clean["thermal_coverage"]["complete"])
        for key, obj, prop, bad in (
            ("line.l", line, "NormalAmps", 0.),
            ("line.l", line, "NormalAmps", None),
            ("line.l", line, "NormalAmps", float("nan")),
            ("line.l", line, "CurrentsMagAng", [float("nan"), 0., 3., 0.]),
            ("line.l", line, "CurrentsMagAng", []),
            ("transformer.r:1", xf, "Powers", [float("nan"), 0., -1., 0.]),
            ("transformer.r:2", circuit.Transformers, "kV", float("inf")),
        ):
            with self.subTest(key=key, property=prop, invalid=bad):
                good = getattr(obj, prop)
                setattr(obj, prop, bad)
                try:
                    result = thermal_evidence(circuit, detailed=True)
                    self.assertIsNone(result["max_loading"])
                    cover = result["thermal_coverage"]
                    self.assertFalse(cover["complete"])
                    self.assertIn(key, cover["missing"])
                    self.assertIsNone(cover["loading_pu"][key])
                finally:
                    setattr(obj, prop, good)
