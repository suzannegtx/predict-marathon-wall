# Vendored from Project 01 (The Performance Paradox), commit 48226a2, file src/audit/selection_check.py.
# Logic unchanged. Project 06 changes are I/O only and marked 'P06 I/O': imports, data paths,
# and removal of the command-line main() (orchestration lives in wall.data).
"""Within-edition selection check and linkage diagnostics (session 2, protocol §6 fallback).

Every comparison is made INSIDE one edition: no statistic is compared across years.
Outputs only gaps and test statistics (no finish-time levels).

Selection check, per edition and comparison:
  strict_vs_finisher     strict rows vs all finisher rows            } protocol §6 fallback:
  r20_usable_vs_finisher pace_ok_r20 rows vs all finisher rows       } flag if |median gap| > 5 min
  full_usable_vs_finisher pace_ok_full rows vs all finisher rows     }
  r20_usable_vs_not      pace_ok_r20 rows vs the other rows
  full_usable_vs_not     pace_ok_full rows vs the other rows
  sex_missing_vs_present rows with missing sex vs rows with sex
  -> median gap (minutes, group A minus group B) and two-sample KS statistic.
  A comparison is reported only when both groups have >= small_cell_min rows.

Linkage diagnostics: share of high-confidence links by within-edition finish-time decile.

Outputs: data/analytics/audit/selection_check.csv, linkage_by_decile.csv

Usage:
    python -m src.audit.selection_check
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

COMPARISONS = {
    # name: (mask for group A, mask for group B) built from the edition frame
    "strict_vs_finisher": (lambda d: d["in_strict_sample"], lambda d: pd.Series(True, index=d.index)),
    "r20_usable_vs_finisher": (lambda d: d["pace_ok_r20"], lambda d: pd.Series(True, index=d.index)),
    "full_usable_vs_finisher": (lambda d: d["pace_ok_full"], lambda d: pd.Series(True, index=d.index)),
    "r20_usable_vs_not": (lambda d: d["pace_ok_r20"], lambda d: ~d["pace_ok_r20"]),
    "full_usable_vs_not": (lambda d: d["pace_ok_full"], lambda d: ~d["pace_ok_full"]),
    "sex_missing_vs_present": (lambda d: d["sex"].isna(), lambda d: d["sex"].notna()),
}


def compare(a: np.ndarray, b: np.ndarray, min_n: int) -> dict:
    if len(a) < min_n or len(b) < min_n:
        return dict(n_a=len(a), n_b=len(b), median_gap_min=np.nan, ks_stat=np.nan, ks_p=np.nan)
    ks = ks_2samp(a, b)
    return dict(n_a=len(a), n_b=len(b), median_gap_min=(np.median(a) - np.median(b)) / 60.0,
                ks_stat=ks.statistic, ks_p=ks.pvalue)


def selection_table(base: pd.DataFrame, min_n: int = 10) -> pd.DataFrame:
    rows = []
    for (race, year), d in base.groupby(["race", "year"]):
        t = d["finish_s"].to_numpy()
        for name, (fa, fb) in COMPARISONS.items():
            ma, mb = fa(d).to_numpy(bool), fb(d).to_numpy(bool)
            rows.append(dict(race=race, year=year, comparison=name, **compare(t[ma], t[mb], min_n)))
    return pd.DataFrame(rows)


def linkage_by_decile(base: pd.DataFrame) -> pd.DataFrame:
    """Share of high-confidence links per within-edition finish-time decile (1 = fastest)."""
    d = base[["race", "year", "finish_s", "link_main"]].copy()
    d["decile"] = (d.groupby(["race", "year"])["finish_s"]
                   .transform(lambda s: pd.qcut(s.rank(method="first"), 10, labels=False)) + 1).astype(int)
    return (d.groupby(["race", "year", "decile"])["link_main"].mean()
            .rename("share_link_main").reset_index())

# P06 I/O: main() removed (orchestration in wall.data).
