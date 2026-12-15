"""Read JSON mapping cases to [step_mw, [[time_s, {site:[p_mw,q_mvar]}], ...]]."""

import argparse
import json
from pathlib import Path

from functools import partial

from .batch import private_copy, run_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--listen",
        action="store_true",
        help="After calibration, accept support01.csv to support06.csv (absolute W/var, 0–100 s). Idle timeout 900 s.",
    )
    options = parser.parse_args()
    session = partial(
        private_copy, replay_folder=options.output if options.listen else None
    )
    results = run_batch(
        options.output, json.loads(options.plan.read_bytes()), session=session
    )
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
