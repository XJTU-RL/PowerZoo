"""Presentation and publication checks using isolated synthetic data only."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import paper_tables as paper
from .report_study import PANELS, REFERENCES, decide_panel, digest_file
from .study_design import read_design
from .test_audit_final_admission import archive_fixture
from .test_report_study import rows_for_panel


def synthetic_report(zero_ppo=False):
    design = read_design()
    panels = {}
    for panel in PANELS:
        rows = rows_for_panel(design)
        for r in rows:
            r["panel"] = panel
            seed_index = design["seed_ids"].index(r["seed"])
            for k, full, gain in (("unserved_wh", 3.6, .41), ("net_droop_shortfall_wh", 2.7, .31)):
                gain += .02 * seed_index
                if r["reference_arm"] == "no_feedback":
                    gain = -.125
                base = full + gain
                if zero_ppo and panel == "replication" and r["reference_arm"] == "ppo":
                    base = 0.
                r["full_" + k], r["reference_" + k], r["delta_" + k] = full, base, full - base
            for k, v in (("nadir_hz", 59.967712345), ("iae_hz_s", .002000007), ("restricted_recovery_s", 6.125)):
                r["full_" + k] = r["reference_" + k] = v
                r["delta_" + k] = 0.
        panels[panel] = decide_panel(rows, design, panel)
    passed = {r: all(p[r]["passed"] for p in panels.values()) for r in REFERENCES}
    return dict(status="supported" if passed["rule"] and passed["ppo"] else "not_supported", issues=[],
                panels=panels, benchmark_passed=passed,
                ablations={"without_counterfactual": {"data_arm": "ppo", "passed": passed["ppo"]},
                           "without_delivery_feedback": {"data_arm": "no_feedback", "passed": passed["no_feedback"]}})


def save_pair_of_files(folder, report):
    (folder / "report.json").write_text(json.dumps(report, allow_nan=False))
    (folder / "pairs.csv").write_text("synthetic presentation fixture only\n")
    return dict(status=report["status"], report_sha256=digest_file(folder / "report.json"),
                pairs_sha256=digest_file(folder / "pairs.csv"))


class PaperTableTests(unittest.TestCase):
    def test_complete_archive_passes_actual_terminal_audit(self):
        with tempfile.TemporaryDirectory() as name:
            temporary = Path(name)
            root, original = temporary / "synthetic-native", temporary / "synthetic-report"
            archive_fixture(root, original)
            output = temporary / "draft" / "tables.tex"
            self.assertEqual(paper.write_tables(root, original, output), "supported")
            fragment = output.read_text()
            self.assertIn(digest_file(original / "report.json"), fragment)
            self.assertIn(digest_file(original / "pairs.csv"), fragment)
            self.assertEqual(fragment.count(r"\begin{table*}"), 2)
            self.assertEqual(fragment.count(r"\end{table*}"), 2)
            self.assertIn(r"Full method & $3.60000$ & $2.70000$", fragment)

    def test_two_panels_four_arms_and_gains_by_seed(self):
        report = synthetic_report()
        audit = dict(report_sha256="1" * 64, pairs_sha256="2" * 64)
        text = paper._render_tables(report, audit)
        absolute, paired = text.split(r"\end{table*}", 1)
        for arm in paper.METHODS.values():
            self.assertEqual(absolute.count(" & " + arm + " & "), 2)
        self.assertEqual(absolute.count("Matched rule & $4.03000$ & $3.03000$"), 2)
        self.assertEqual(absolute.count("$59.967712345$ & $6.125$ & $0.002000007$"), 8)
        self.assertIn(r"error (Hz$\cdot$s)", absolute)
        self.assertIn("the next two fast holds. Both are zero outside command windows.", absolute)
        self.assertEqual(paired.count("Matched rule & F & $+0.41000$ & $+0.43000$ & $+0.45000$ & Pass"), 2)
        self.assertEqual(paired.count("& D & $+0.31000$ & $+0.33000$ & $+0.35000$"), 4)
        self.assertEqual(paired.count("Masked delivery inputs & F & $-0.12500$"), 2)
        self.assertIn("primary hypothesis was supported", paired)
        self.assertIn("full-versus-PPO comparison passed", paired)
        self.assertIn("attribution comparison failed", paired)
        self.assertIn(r"$[0.95,1.05]$~p.u.", paired)
        self.assertIn("1.00001~p.u.", paired)
        self.assertEqual(paper.number(-0., 5, True), "$0.00000$")
        self.assertEqual(paper.number(-1e-8, 5, True), r"$-1.000\times 10^{-8}$")

    def test_negative_and_zero_denominator_publish_without_imputation(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            report = synthetic_report(zero_ppo=True)
            certificate = save_pair_of_files(folder, report)
            output = folder / "negative.tex"
            with patch.object(paper.audit_final_admission, "audit", return_value=certificate) as check:
                self.assertEqual(paper.write_tables(folder / "native", folder, output), "not_supported")
                check.assert_called_once_with(folder / "native", folder)
            text = output.read_text()
            self.assertIn("Fail (F1, F2, F3, D1, D2, D3). Undefined F2, D2", text)
            self.assertIn("primary hypothesis was not supported", text)
            self.assertIn("full-versus-PPO comparison failed", text)
            self.assertIn("attribution comparison failed", text)

    def test_all_gate_labels_and_a_missing_metric(self):
        r = synthetic_report()
        c = r["panels"]["primary"]["rule"]
        c["gates"] = dict.fromkeys(c["gates"], False)
        c["passed"] = False
        self.assertEqual(paper.panel_decision(c), "Fail (W, F1, F2, F3, D1, D2, D3, N, R, I, V, T)")
        c["overall"]["reference"]["nadir_hz"] = None
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            cert = save_pair_of_files(folder, r)
            output = folder / "draft" / "tables.tex"
            with patch.object(paper.audit_final_admission, "audit", return_value=cert):
                with self.assertRaisesRegex(ValueError, "missing or nonfinite"):
                    paper.write_tables(folder / "native", folder, output)
            self.assertFalse(output.parent.exists())

    def test_missing_or_incomplete_report_short_circuits_without_native_access(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            output = folder / "draft" / "tables.tex"
            args = ["--root", str(folder / "no-native"), "--report-dir", str(folder), "--out", str(output)]
            with patch.object(paper.audit_final_admission, "audit", side_effect=AssertionError("native access")), \
                    redirect_stderr(io.StringIO()):
                self.assertEqual(paper.main(args), 2)
                (folder / "report.json").write_text("null")
                self.assertEqual(paper.main(args), 2)
                (folder / "report.json").write_text('{"status":"incomplete","issues":["not yet available"]}')
                self.assertEqual(paper.main(args), 2)
                (folder / "report.json").write_text('{"status":"supported","issues":[]}')
                self.assertEqual(paper.main(args), 2)  # Missing pairs.csv.
            self.assertFalse(output.parent.exists())

    def test_rejected_or_changed_inputs_never_publish_or_replace(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            cert = save_pair_of_files(folder, synthetic_report())
            output = folder / "tables.tex"
            for bad in (dict(status="incomplete", issues=["no witness"]), dict(cert, status="not_supported"),
                        dict(cert, report_sha256="0" * 64), dict(cert, pairs_sha256="0" * 64)):
                with self.subTest(bad=bad), patch.object(paper.audit_final_admission, "audit", return_value=bad):
                    with self.assertRaises(ValueError):
                        paper.write_tables(folder / "native", folder, output)
                    self.assertFalse(output.exists())
            output.write_bytes(b"prior draft")
            with patch.object(paper.audit_final_admission, "audit", return_value=cert), self.assertRaises(FileExistsError):
                paper.write_tables(folder / "native", folder, output)
            self.assertEqual(output.read_bytes(), b"prior draft")


if __name__ == "__main__":
    unittest.main()
