"""Export two IEEEtran tables from a complete, independently admitted native study."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

from . import audit_final_admission
from .isolated_native_worker import publish_exclusive
from .report_study import PANELS, REFERENCES, digest_file, require
from .study_design import read_design


PANELS_EN = {"primary": "Primary", "replication": "Replication"}
METHODS = {"rule": "Matched rule", "ppo": "Ordinary PPO", "full": "Full method",
           "no_feedback": "Masked delivery inputs"}
GATES = {
    "sustained_underdelivery": "W",
    "absolute_shortage_gain": "F1", "relative_shortage_gain": "F2", "all_seed_directions": "F3",
    "absolute_net_droop_gain": "D1", "relative_net_droop_gain": "D2", "all_seed_net_directions": "D3",
    "nadir": "N", "recovery": "R", "integral": "I", "voltage": "V", "thermal": "T",
}
ABSOLUTE = (("unserved_wh", 5), ("net_droop_shortfall_wh", 5), ("nadir_hz", 9),
            ("restricted_recovery_s", 3), ("iae_hz_s", 9))
END_ROW = r" \\"


def number(value, digits, signed=False):
    """Keep the sign of a nonzero effect even if fixed-point rounding would hide it."""
    require(type(value) in (float, int) and math.isfinite(value), "missing or nonfinite table metric")
    if value == 0:
        value = 0.0  # A negative zero in a deficit gain denotes a tie.
    sign = "+" if value and signed else ""
    cell = format(value, f"{sign}.{digits}f")
    if value and float(cell) == 0:
        mantissa, exponent = format(value, f"{sign}.3e").split("e")
        cell = rf"{mantissa}\times 10^{{{int(exponent)}}}"
    return "$" + cell + "$"


def panel_decision(comparison):
    gates = comparison["gates"]
    require(gates.keys() == GATES.keys(), "unknown or missing registered panel gate")
    failed = [label for gate, label in GATES.items() if not gates[gate]]
    result = "Pass" if comparison["passed"] else "Fail (" + ", ".join(failed) + ")"
    undefined = [code for name, code in (("relative_gain", "F2"), ("net_relative_gain", "D2"))
                 if comparison["overall"][name] is None]
    if undefined:
        result += ". Undefined " + ", ".join(undefined)
    return result


def _render_tables(report, audited):
    design = read_design()
    seeds = design["seed_ids"]
    lines = [
        "% Generated from the independently admitted native study.",
        "% report.json SHA-256 " + audited["report_sha256"],
        "% pairs.csv SHA-256 " + audited["pairs_sha256"],
        r"\begin{table*}[!t]", r"\centering\footnotesize",
        r"\caption{Absolute outcomes on the two held-out native panels.}",
        r"\label{tab:native-heldout-absolute}",
        r"\begin{tabular}{@{}llrrrrr@{}}\toprule",
        r"Panel & Method & \shortstack{Feeder shortfall\\(Wh)} & \shortstack{Droop shortfall\\(Wh)}"
        r" & \shortstack{Bus 8 nadir\\(Hz)} & \shortstack{Restricted recovery\\(s)}"
        r" & \shortstack{Integrated absolute\\frequency error (Hz$\cdot$s)}" + END_ROW,
        r"\midrule",
    ]
    for panel in PANELS:
        if panel != PANELS[0]:
            lines.append(r"\midrule")
        for index, arm in enumerate(design["evaluation_arms"]):
            reference, side = ("rule", "full") if arm == "full" else (arm, "reference")
            means = report["panels"][panel][reference]["overall"][side]
            cells = [PANELS_EN[panel] if index == 0 else "", METHODS[arm]]
            cells.extend(number(means[key], precision) for key, precision in ABSOLUTE)
            lines.append(" & ".join(cells) + END_ROW)
    lines.extend([
        r"\bottomrule\end{tabular}\par\smallskip",
        r"\begin{minipage}{\textwidth}\footnotesize",
        "Each entry equally weights three seed means, each over 18 matched cases. The same trained models "
        "serve both panels. The primary load steps are 23 and 35~kW and the replication steps are 29 and "
        "41~kW. Each panel crosses three disturbance sites with three storage-constrained sites. "
        "Feeder shortfall (F) integrates the sum of positive gaps between each feeder's "
        "effective request and measured PCC delivery. Droop shortfall (D) integrates the positive gap between "
        "total droop demand and aggregate delivery. Each slow command sets feeder requests and droop demand for "
        "the next two fast holds. Both are zero outside command windows. Restricted recovery runs from disturbance onset. "
        "Right-censored cases receive the time from onset to the horizon. Cases that never leave the band receive zero.",
        r"\end{minipage}\end{table*}", "",
        r"\begin{table*}[!t]", r"\centering\footnotesize",
        r"\caption{Paired shortfall gains of the full method against each comparator.}",
        r"\label{tab:native-heldout-paired}",
        r"\begin{tabularx}{\textwidth}{@{}llcrrrX@{}}\toprule",
        r"Panel & Comparator & Endpoint & \multicolumn{3}{c}{Mean paired gain (Wh) by training seed} "
        r"& Panel decision" + END_ROW,
        r"\cmidrule(lr){4-6}",
        " & & & " + " & ".join(map(str, seeds)) + " & Failed gates in parentheses" + END_ROW, r"\midrule",
    ])
    for panel in PANELS:
        if panel != PANELS[0]:
            lines.append(r"\midrule")
        for index, arm in enumerate(REFERENCES):
            comparison = report["panels"][panel][arm]
            for endpoint, key in (("F", "gain_wh"), ("D", "net_gain_wh")):
                first = endpoint == "F"
                cells = [PANELS_EN[panel] if first and index == 0 else "", METHODS[arm] if first else "", endpoint]
                cells.extend(number(comparison["by_seed"][str(seed)][key], 5, True) for seed in seeds)
                cells.append(panel_decision(comparison) if first else "")
                lines.append(" & ".join(cells) + END_ROW)
    ablations = report["ablations"]
    decision = {"supported": "supported", "not_supported": "not supported"}[report["status"]]
    cf = "passed" if ablations["without_counterfactual"]["passed"] else "failed"
    feedback = "passed" if ablations["without_delivery_feedback"]["passed"] else "failed"
    lines.extend([
        r"\bottomrule\end{tabularx}\par\smallskip",
        r"\begin{minipage}{\textwidth}\footnotesize",
        "Each gain averages comparator minus full over the same 18 cases for one seed. Positive values favor "
        "the full method. Panel decisions use unrounded values. W requires sustained underdelivery in either "
        "member of at least one pair (a positive request and a gap above 0.05~kW on two consecutive complete "
        r"fast steps at one feeder, with a $10^{-8}$~kW tolerance). F1 and D1 require mean gains of at least "
        "0.05~Wh. F2 and D2 require at least "
        r"5\% of the respective positive comparator mean. A zero denominator leaves the relative gain undefined. "
        "F3 and D3 require a positive gain at every seed. N allows a mean nadir decrease of up to "
        r"10~$\mu$Hz, R a mean restricted recovery increase of up to 0.4~s, and I an integrated absolute "
        r"frequency error increase of up to 5\% in the panel mean. V (phase voltage outside $[0.95,1.05]$~p.u.) "
        "and T (thermal loading above 1.00001~p.u.) each require "
        r"zero newly violating pairs and no increase in total violation time (numerical tolerance $10^{-7}$~s).",
        r"\par The primary hypothesis was " + decision + ". It requires all gates against both the "
        "information-matched rule and ordinary PPO on each panel. Ordinary PPO also implements the "
        f"no-counterfactual ablation (full-versus-PPO comparison {cf} across panels). Masking direct delivery "
        "inputs at the slow controller retains shared capability and physical constraints. This attribution "
        f"comparison {feedback} the two-panel criterion.",
        r"\end{minipage}\end{table*}", "",
    ])
    return "\n".join(lines)


def write_tables(root, report_dir, output):
    report_path, pairs_path = report_dir / "report.json", report_dir / "pairs.csv"
    original = report_path.read_bytes()
    report = json.loads(original)
    require(isinstance(report, dict) and report.get("status") in ("supported", "not_supported")
            and report.get("issues") == [],
            "scientific report is incomplete")
    require(pairs_path.is_file(), "paired result table is missing")
    audited = audit_final_admission.audit(root, report_dir)
    require(audited["status"] == report["status"], "terminal admission did not confirm the scientific report. "
            + " ".join(audited.get("issues", [])))
    require(hashlib.sha256(original).hexdigest() == audited["report_sha256"] == digest_file(report_path)
            and digest_file(pairs_path) == audited["pairs_sha256"], "report or pairs changed after terminal verification")
    require(output.suffix == ".tex", "output must be a .tex file")
    content = _render_tables(report, audited).encode("ascii")
    output.parent.mkdir(parents=True, exist_ok=True)
    publish_exclusive(output, content, Path.write_bytes)
    return report["status"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="registered native-pairs directory")
    parser.add_argument("--report-dir", required=True, type=Path, help="scientific report directory")
    parser.add_argument("--out", required=True, type=Path, help="new .tex fragment for IEEEtran with booktabs and tabularx")
    args = parser.parse_args(argv)
    try:
        status = write_tables(args.root, args.report_dir, args.out)
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f"No tables written. {error}", file=sys.stderr)
        return 2
    print(status, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
