"""Determinism check of wall.evaluate_test (D32l): SHA-256 of every test_*.csv of the official pass vs the rerun,
and equality of the per-runner prediction files (compared in memory, nothing printed per runner).

Usage (after `python -m wall.evaluate_test` and `python -m wall.evaluate_test --out data/rerun`):
    python -m wall.determinism
"""
import json
import sys
from pathlib import Path

import pandas as pd

from wall.config import project_path
from wall.guard import sha256

PREDICTIONS = ("test_core.parquet", "test_external.parquet")


def compare(tables_a: Path, tables_b: Path, pred_a: Path, pred_b: Path) -> dict:
    """Compare two runs: table hashes (file by file) and prediction frames (exact equality)."""
    files = sorted(p.name for p in tables_a.glob("test_*.csv"))
    rows = []
    for f in files:
        ha = sha256(tables_a / f)
        hb = sha256(tables_b / f) if (tables_b / f).exists() else None
        rows.append(dict(file=f, sha256=ha, identical=ha == hb))
    extra = sorted({p.name for p in tables_b.glob("test_*.csv")} - set(files))
    pred = {}
    for name in PREDICTIONS:
        if (pred_a / name).exists() or (pred_b / name).exists():
            pred[name] = bool((pred_a / name).exists() and (pred_b / name).exists()
                              and pd.read_parquet(pred_a / name).equals(pd.read_parquet(pred_b / name)))
    ok = all(r["identical"] for r in rows) and not extra and all(pred.values())
    return dict(tables=len(rows), identical_tables=int(sum(r["identical"] for r in rows)), files_only_in_rerun=extra,
                predictions_identical=pred, all_identical=bool(ok), files=rows)


def main() -> int:
    res = compare(project_path("outputs", "tables"), project_path("data", "rerun", "tables"),
                  project_path("data", "predictions"), project_path("data", "rerun", "predictions"))
    project_path("outputs", "tables", "test_determinism.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1))
    return 0 if res["all_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
