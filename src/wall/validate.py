"""Validation helpers of the modelling phase (session 2, step 2; analysis plan v1 §5).

Validation editions (2021-2022) are used only for:
- Platt recalibration of M2 and M2-H (`platt_fit`, `platt_apply`);
- the decision thresholds "top 10 % predicted risk" (`top_share_threshold`, `capture`);
- the leakage alarm (wall.evaluate.leakage_alarm).
The other helpers turn validation predictions into aggregated tables for the report and notebook 01:
binned calibration curves, down-sampled PR / ROC curves (points with < 10 flagged runners dropped,
D12), and the leave-one-race-out dispersion of log O/E (H4b). Nothing here returns per-runner rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from wall.evaluate import logit

MIN_CELL = 10
TOP_SHARE = 0.10


def platt_fit(y, p) -> dict[str, float]:
    """Platt scaling on the logit scale: P(y=1) = expit(a + b * logit(p)), unpenalised ML fit."""
    y = np.asarray(y, dtype="float64")
    X = sm.add_constant(logit(p))
    a, b = sm.GLM(y, X, family=sm.families.Binomial()).fit().params
    return dict(a=float(a), b=float(b))


def platt_apply(p, a: float, b: float) -> np.ndarray:
    z = a + b * logit(p)
    return 1.0 / (1.0 + np.exp(-z))


def platt_cross_edition(y, p, edition) -> np.ndarray:
    """Leave-one-edition-out Platt predictions: each validation edition is recalibrated with
    parameters fitted on the other validation editions. Gives an honest (not in-sample) view of the
    calibration after Platt; the deployed parameters are still those fitted on all editions."""
    y, p, e = np.asarray(y, dtype="float64"), np.asarray(p, dtype="float64"), np.asarray(edition)
    out = np.empty_like(p)
    for ed in np.unique(e):
        m = e == ed
        par = platt_fit(y[~m], p[~m])
        out[m] = platt_apply(p[m], **par)
    return out


def top_share_threshold(p, share: float = TOP_SHARE) -> float:
    """Risk threshold that flags the top `share` of runners (quantile 1 - share of the scores)."""
    return float(np.quantile(np.asarray(p, dtype="float64"), 1 - share))


def capture(y, p, threshold: float) -> dict[str, float]:
    """Runners flagged (score >= threshold): share flagged, share of walls captured, precision."""
    y = np.asarray(y, dtype="float64")
    f = np.asarray(p, dtype="float64") >= threshold
    pos = y.sum()
    return dict(flagged_share=float(f.mean()), walls_captured=float(y[f].sum() / pos) if pos else np.nan,
                precision_flagged=float(y[f].mean()) if f.any() else np.nan)


def calibration_bins(y, p, n_bins: int = 10, min_n: int = MIN_CELL) -> pd.DataFrame:
    """Calibration curve: mean predicted risk vs observed rate in bins of equal size (by rank)."""
    y = np.asarray(y, dtype="float64")
    p = np.asarray(p, dtype="float64")
    b = pd.qcut(pd.Series(p).rank(method="first"), n_bins, labels=False)
    t = (pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin")
         .agg(n=("y", "size"), mean_predicted=("p", "mean"), observed_rate=("y", "mean")).reset_index())
    small = t["n"] < min_n
    t.loc[small, ["mean_predicted", "observed_rate"]] = np.nan
    t.loc[small, "n"] = np.nan
    return t


def curve_points(y, p, n_points: int = 200, min_n: int = MIN_CELL) -> pd.DataFrame:
    """PR and ROC curves down-sampled to `n_points` thresholds (equal steps of flagged runners).
    Each point aggregates every runner above its threshold; points with < `min_n` flagged runners are
    dropped (D12)."""
    y = np.asarray(y, dtype="float64")
    p = np.asarray(p, dtype="float64")
    order = np.argsort(-p, kind="mergesort")
    ps, ys = p[order], y[order]
    tp, fp = np.cumsum(ys), np.cumsum(1 - ys)
    pos, neg = ys.sum(), len(ys) - ys.sum()
    ks = np.unique(np.linspace(min_n, len(ys), n_points).astype(int)) - 1
    # with ties, a threshold flags every runner whose score equals it: move k to the last tie
    last = np.searchsorted(-ps, -ps[ks], side="right") - 1
    ks = np.unique(last)
    ks = ks[ks + 1 >= min_n]
    return pd.DataFrame({"flagged": ks + 1, "recall": tp[ks] / pos, "precision": tp[ks] / (ks + 1),
                         "fpr": fp[ks] / neg, "tpr": tp[ks] / pos})


def log_oe_dispersion(loro: pd.DataFrame) -> pd.DataFrame:
    """H4b: SD (ddof = 1) of log O/E across held-out races, per model and label, with the number of
    races whose calibration is 'acceptable' (slope 0.8-1.2 and |intercept| < 0.1)."""
    d = loro.assign(log_oe=np.log(loro["observed_expected"]))
    return (d.groupby(["model", "label"])
            .agg(races=("held_out_race", "nunique"), sd_log_oe=("log_oe", "std"),
                 min_log_oe=("log_oe", "min"), max_log_oe=("log_oe", "max"),
                 acceptable_races=("calibration_acceptable", "sum"))
            .reset_index())
