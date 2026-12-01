"""Helpers for the reading notebooks (notebooks/00_feasibility.ipynb and following).

Notebooks only read aggregated tables (outputs/tables) or call wall functions; these helpers keep
them thin and enforce the ethics rules on what is displayed:
- `table(name)`: an aggregated CSV of outputs/tables;
- `small_cells(df, cols)`: counts in (0, 10) replaced by NA (D12);
- `training_only(df)`: rows of the training period, for tables that carry a `period` column;
- `check_notebook(path)`: scans saved outputs for row-level content (identifier columns, long tables,
  person-id-like strings) before a notebook is committed.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from wall.config import project_path
from wall.feasibility import MIN_CELL, suppress

ID_COLUMNS = {"id", "person_id", "bib", "name", "first_name", "last_name", "source_url", "record_id",
              "runner_id", "source_db"}
MAX_TABLE_ROWS = 120


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(project_path("outputs", "tables", f"{name}.csv"))


def small_cells(df: pd.DataFrame, cols: list[str], min_n: int = MIN_CELL) -> pd.DataFrame:
    return suppress(df, cols, min_n)


def training_only(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["period"] == "train"].reset_index(drop=True)


def _texts(cell: dict) -> list[str]:
    out = []
    for o in cell.get("outputs", []):
        if "text" in o:
            out.append("".join(o["text"]))
        for k, v in o.get("data", {}).items():
            if k.startswith("text/"):
                out.append("".join(v) if isinstance(v, list) else v)
    return out


def write_notebook(cells: list, out: Path, execute: bool = False, timeout: int = 600) -> list[str]:
    """Writes a notebook built by scripts/build_notebook_*.py; with `execute`, runs it in place (below-normal
    priority, few BLAS threads) and returns the problems found by `check_notebook` (empty list = clean)."""
    import os
    import nbformat as nbf
    nb = nbf.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}})
    if execute:
        from nbclient import NotebookClient
        from wall.runctl import set_low_priority
        os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
        set_low_priority()
        NotebookClient(nb, timeout=timeout, kernel_name="python3",
                       resources={"metadata": {"path": str(Path(out).parent)}}).execute()
    nbf.write(nb, out)
    return check_notebook(out) if execute else []


def check_notebook(path: Path | str) -> list[str]:
    """Problems found in the saved outputs (empty list = clean)."""
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = []
    for i, cell in enumerate(nb["cells"]):
        for t in _texts(cell):
            for col in ID_COLUMNS:
                if re.search(rf"<th>{col}</th>", t) or re.search(rf"^\s*{col}\s", t, flags=re.M):
                    problems.append(f"cell {i}: identifier column {col!r} in an output")
            rows = len(re.findall(r"<tr>", t))
            if rows > MAX_TABLE_ROWS + 1:
                problems.append(f"cell {i}: table with {rows - 1} rows (> {MAX_TABLE_ROWS})")
            if re.search(r"\b[0-9a-f]{32}\b", t):
                problems.append(f"cell {i}: identifier-like hex string")
    return problems
