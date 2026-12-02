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


def compare(tables_a: Path, tables_b: Path, pred_a: Path, pred_b: Path, pattern: str = "test_*.csv",
            predictions: tuple[str, ...] | None = PREDICTIONS, names: list[str] | None = None) -> dict:
    """Compare two runs: table hashes (file by file, tables matching `pattern`, or only `names`) and prediction
    frames (frame equality, not byte identity; `predictions=None` compares every parquet file found in either
    folder)."""
    files = sorted(names) if names is not None else sorted(p.name for p in tables_a.glob(pattern))
    rows = []
    for f in files:
        ha = sha256(tables_a / f)
        hb = sha256(tables_b / f) if (tables_b / f).exists() else None
        rows.append(dict(file=f, sha256=ha, identical=ha == hb))
    extra = sorted({p.name for p in tables_b.glob(pattern)} - set(files))
    if predictions is None:
        predictions = tuple(sorted({p.name for d in (pred_a, pred_b) if d.exists() for p in d.glob("*.parquet")}))
    pred = {}
    for name in predictions:
        if (pred_a / name).exists() or (pred_b / name).exists():
            pred[name] = bool((pred_a / name).exists() and (pred_b / name).exists()
                              and pd.read_parquet(pred_a / name).equals(pd.read_parquet(pred_b / name)))
    ok = all(r["identical"] for r in rows) and not extra and all(pred.values())
    return dict(tables=len(rows), identical_tables=int(sum(r["identical"] for r in rows)), files_only_in_rerun=extra,
                predictions_identical=pred, all_identical=bool(ok), files=rows)


def main() -> int:
    # Only the tables the evaluation itself writes (those of the rerun folder): outputs/tables also holds the
    # downstream post-hoc tables (D33, D34, D36), which the rerun never produces (second review, step 3c).
    rerun = project_path("data", "rerun", "tables")
    res = compare(project_path("outputs", "tables"), rerun, project_path("data", "predictions"),
                  project_path("data", "rerun", "predictions"), names=[p.name for p in rerun.glob("test_*.csv")])
    project_path("outputs", "tables", "test_determinism.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "files"}, indent=1))
    return 0 if res["all_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
