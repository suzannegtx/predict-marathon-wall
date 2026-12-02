"""Diagnostic of the second review (I-5): effect of same-date ties on the history features of the test runners.

The frozen history code orders a person's results on the same date with an unstable sort. This diagnostic
rebuilds the history of the main test runners twice from the same inputs: with the frozen code (which must
reproduce the frozen test frame exactly) and with a stable, outcome-independent tie rule (results on the same
date ordered by their keys). It counts the runners whose history features differ. No model is scored; nothing
frozen changes. Aggregates only.

Output: outputs/tables/history_ties_test.csv (one row per history feature, plus "any feature" and
"has_history").

Usage:
    python -m wall.history_ties
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from wall import features as FT
from wall import guard as G
from wall import posthoc as PH
from wall.config import load_run, project_path
from wall.data import KEYS

STATUS = "diagnostic decided after the second independent review (I-5), descriptive; frozen models unchanged"


def differences(ref: pd.DataFrame, other: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Per column: rows whose value differs between `ref` and `other` (same KEYS, NaN equal to NaN)."""
    m = ref[[*KEYS, *cols]].merge(other[[*KEYS, *cols]], on=KEYS, suffixes=("_a", "_b"), validate="one_to_one")
    rows, anyd = [], np.zeros(len(m), bool)
    for c in cols:
        a, b = m[f"{c}_a"], m[f"{c}_b"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            av, bv = a.to_numpy("float64"), b.to_numpy("float64")
            d = ~((av == bv) | (np.isnan(av) & np.isnan(bv)) | np.isclose(av, bv, rtol=1e-6, atol=0, equal_nan=True))
        else:
            sa, sb = a.astype("string").fillna("<NA>"), b.astype("string").fillna("<NA>")
            d = (sa != sb).to_numpy()
        anyd |= d
        rows.append(dict(feature=c, runners_changed=int(d.sum())))
    rows.append(dict(feature="any history feature", runners_changed=int(anyd.sum())))
    out = pd.DataFrame(rows)
    out["runners"] = len(m)
    out["share"] = out["runners_changed"] / len(m)
    return out


def suppress(t: pd.DataFrame, min_cell: int = 10) -> pd.DataFrame:
    """Counts between 1 and min_cell - 1 are suppressed (ethics rule: cells < 10 runners)."""
    t = t.copy()
    small = (t["runners_changed"] > 0) & (t["runners_changed"] < min_cell)
    t["suppressed"] = small
    t["runners_changed"] = t["runners_changed"].astype("Int64").mask(small)
    t["share"] = t["share"].mask(small)
    return t


def main() -> int:
    from wall.test_frames import load_test_frame
    G.assert_test_access()
    cfg = load_run()
    t = load_test_frame("test", cfg=cfg)
    main_ = t[t["in_main_test"]].reset_index(drop=True)
    cols = [c for c in FT.history_names() if c.startswith("hist_")] + ["has_history"]
    periods = ["train", "validation", "test"]
    frozen = PH.history(main_[[*KEYS, "year"]], periods, include_test=True, exclude_years=())
    rep = differences(main_, frozen, cols)
    if rep.loc[rep.feature == "any history feature", "runners_changed"].iloc[0]:
        raise RuntimeError(f"the frozen code does not reproduce the frozen test history: {rep.to_dict('records')}")
    stable = PH.history(main_[[*KEYS, "year"]], periods, include_test=True, exclude_years=(), stable=True)
    out = suppress(differences(frozen, stable, cols))
    out["runners_with_history"] = int(main_["has_history"].sum())
    out["status"] = STATUS
    out.to_csv(project_path("outputs", "tables", "history_ties_test.csv"), index=False)
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
