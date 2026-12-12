"""评测产物序列化。禁止用 NaN 占位缺测。"""

import csv
import json
from pathlib import Path


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_ledger(ledger, output_dir):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "eval_ledger.json", ledger)
    rows = ledger["episodes"]
    with (out / "eval_episodes.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
