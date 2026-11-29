# Vendored from Project 01 (The Performance Paradox), commit 48226a2, file src/analytics/kpis.py.
# Logic unchanged. Project 06 changes are I/O only and marked 'P06 I/O': imports, data paths,
# and removal of the command-line main() (orchestration lives in wall.data).
"""Race-level KPIs (protocol §4) computed on base-layer rows of ONE edition.

Phase 0: these functions are exercised end-to-end on a single edition (protocol §7 check 10).
They take a DataFrame of `data/base/results_core.parquet` rows and return aggregates only.

Functions
  finishers_by_sex       counts by published sex, small cells suppressed
  finish_percentiles     time-based percentiles within sex (P10 = fastest 10 %)
  r20                    pace after 20 km / pace over the first 20 km (primary, D11)
  pacing_ratio           second-half / first-half time (half interpolated 20-25 km; robustness)
  sustained_slowdown     >= threshold x baseline pace over >= min_km after 20 km
  pacing_cv              coefficient of variation of the eight 5 km segment paces
  bunching               excess mass in [T-2, T) vs a polynomial counterfactual
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEG_KM = [5, 10, 15, 20, 25, 30, 35, 40]
SPLITS = [f"split_{k}km_s" for k in SEG_KM]


def suppress_small(counts: pd.Series, min_n: int = 10) -> pd.Series:
    """Replace counts below `min_n` (but > 0) by NA (CLAUDE.md small-cell rule)."""
    return counts.astype("Int64").mask((counts > 0) & (counts < min_n))


def sex_group(sex: pd.Series) -> pd.Series:
    return sex.astype("string").where(sex.isin(["M", "F"]), "other/unknown").fillna("other/unknown")


def finishers_by_sex(df: pd.DataFrame, min_n: int = 10) -> pd.Series:
    counts = sex_group(df["sex"]).value_counts().reindex(["F", "M", "other/unknown"], fill_value=0)
    counts.loc["total"] = len(df)
    return suppress_small(counts, min_n).rename("finishers")


def finish_percentiles(df: pd.DataFrame, percentiles=(1, 5, 10, 25, 50, 75, 90)) -> pd.DataFrame:
    """Finish-time percentiles (seconds) within sex; only M and F."""
    out = {}
    for sex, g in df[df["sex"].isin(["M", "F"])].groupby("sex"):
        out[sex] = np.percentile(g["finish_s"].to_numpy(), list(percentiles))
    res = pd.DataFrame(out, index=[f"P{p}" for p in percentiles]).T
    res.index.name = "sex"
    return res


def r20(df: pd.DataFrame, marathon_km: float = 42.195) -> pd.Series:
    """D11 primary pacing ratio on r20-usable rows: ((finish - t20) / 22.195) / (t20 / 20).

    1.00 = even pace; > 1 = slower after 20 km."""
    d = df[df["pace_ok_r20"]]
    late = (d["finish_s"] - d["split_20km_s"]) / (marathon_km - 20.0)
    early = d["split_20km_s"] / 20.0
    return (late / early).rename("r20")


def pacing_ratio(df: pd.DataFrame) -> pd.Series:
    """Second-half / first-half time for ratio-usable rows. 1.00 = even, > 1 = positive split."""
    d = df[df["pace_ok_half"]]
    return ((d["finish_s"] - d["half_s"]) / d["half_s"]).rename("pacing_ratio")


def describe_ratio(r: pd.Series) -> pd.Series:
    q = r.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    return pd.Series({
        "n": len(r), "mean": r.mean(), "p05": q[0.05], "p25": q[0.25], "median": q[0.5],
        "p75": q[0.75], "p95": q[0.95],
        "share_below_1": (r < 1).mean(), "share_ge_1.10": (r >= 1.10).mean(),
    })


def segment_paces(df: pd.DataFrame) -> np.ndarray:
    """Pace (s/km) of the eight 5 km segments 0-5 ... 35-40 km."""
    t = df[SPLITS].to_numpy(dtype="float64")
    seg = np.diff(np.column_stack([np.zeros(len(df)), t]), axis=1)
    return seg / 5.0


def sustained_slowdown(df: pd.DataFrame, threshold: float = 1.25, min_km: float = 5) -> pd.Series:
    """True if pace is >= threshold x the 5-20 km baseline over >= min_km after 20 km.

    Baseline = mean pace over 5-20 km = (t20 - t5) / 15 (the first 5 km, often congested,
    is left out, as in the protocol definition). With 5 km splits, 'sustained over >= 5 km' = at least one whole segment among 20-25,
    25-30, 30-35, 35-40 at >= threshold x baseline (the 40-42.2 km stub is too short alone).
    Uses full-profile pacing-usable rows only.
    """
    d = df[df["pace_ok_full"]]
    base = (d["split_20km_s"] - d["split_5km_s"]) / 15.0
    late = segment_paces(d)[:, 4:]                     # segments 20-25 .. 35-40
    n_seg = int(np.ceil(min_km / 5.0))
    slow = late >= threshold * base.to_numpy()[:, None]
    run = np.zeros(len(d), dtype=bool)
    for start in range(late.shape[1] - n_seg + 1):
        run |= slow[:, start:start + n_seg].all(axis=1)
    return pd.Series(run, index=d.index, name="sustained_slowdown")


def pacing_cv(df: pd.DataFrame) -> pd.Series:
    d = df[df["pace_ok_full"]]
    p = segment_paces(d)
    return pd.Series(p.std(axis=1, ddof=0) / p.mean(axis=1), index=d.index, name="pacing_cv")


# --------------------------------------------------------------------------- bunching
def _fit_counterfactual(centers, counts, excluded, degree):
    poly = np.polynomial.Polynomial.fit(centers[~excluded], counts[~excluded], degree)
    return poly(centers)


def bunching(finish_s: pd.Series, targets_min, window_min: float = 2, bin_min: float = 1,
             fit_range_min=(150, 330), degree: int = 7, exclude_after_min: float = 2,
             n_boot: int = 200, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Excess mass just below round-number targets.

    Finish times (minutes) are binned in `bin_min` bins over `fit_range_min`. A degree-`degree`
    polynomial is fitted to the bin counts EXCLUDING, for every target T in range, the bins in
    [T - window, T + exclude_after) (bunching below T and the missing mass just above it).
    For each T: excess = observed - counterfactual summed over [T - window, T);
    relative excess = excess / counterfactual over the same bins.
    CI: parametric bootstrap (Poisson resampling of bin counts, refit), 2.5-97.5 %.
    Returns (per-target table, histogram with counterfactual).
    """
    lo, hi = fit_range_min
    m = finish_s.to_numpy(dtype="float64") / 60.0
    m = m[(m >= lo) & (m < hi)]
    edges = np.arange(lo, hi + bin_min, bin_min)
    counts, _ = np.histogram(m, bins=edges)
    counts = counts.astype("float64")
    left = edges[:-1]
    centers = left + bin_min / 2
    targets = [t for t in targets_min if lo + window_min <= t <= hi - exclude_after_min]
    excluded = np.zeros(len(left), dtype=bool)
    windows = {}
    for t in targets:
        excluded |= (left >= t - window_min) & (left < t + exclude_after_min)
        windows[t] = (left >= t - window_min) & (left < t)

    cf = _fit_counterfactual(centers, counts, excluded, degree)
    rng = np.random.default_rng(seed)
    boot = {t: [] for t in targets}
    for _ in range(n_boot):
        c_b = rng.poisson(counts).astype("float64")
        cf_b = _fit_counterfactual(centers, c_b, excluded, degree)
        for t in targets:
            w = windows[t]
            boot[t].append((c_b[w].sum() - cf_b[w].sum()) / cf_b[w].sum())
    rows = []
    for t in targets:
        w = windows[t]
        obs, exp = counts[w].sum(), cf[w].sum()
        ci = np.percentile(boot[t], [2.5, 97.5]) if n_boot else (np.nan, np.nan)
        rows.append(dict(target_min=t, target=f"{t // 60}:{t % 60:02d}", observed=obs,
                         counterfactual=exp, excess=obs - exp, relative_excess=(obs - exp) / exp,
                         rel_ci_low=ci[0], rel_ci_high=ci[1]))
    hist = pd.DataFrame({"bin_left_min": left, "count": counts, "counterfactual": cf, "excluded": excluded})
    return pd.DataFrame(rows), hist


def edition_kpis(df: pd.DataFrame, cfg: dict) -> dict:
    """All KPIs for one edition's base rows, using constants from config `analysis`."""
    a = cfg["analysis"]
    ratio = pacing_ratio(df)
    r = r20(df, a["marathon_km"])
    slow = sustained_slowdown(df, a["slowdown_threshold"], a["slowdown_min_km"])
    sex_pace = sex_group(df.loc[slow.index, "sex"])
    bunch, hist = bunching(
        df["finish_s"], a["bunching_targets_min"], a["bunching_window_min"], a["bunching_bin_min"],
        a["bunching_fit_range_min"], a["bunching_poly_degree"], a["bunching_exclude_after_min"],
        a["bunching_bootstrap_reps"])
    return {
        "finishers_by_sex": finishers_by_sex(df, a["small_cell_min"]),
        "finish_percentiles_s": finish_percentiles(df, a["percentiles"]),
        "r20_summary": describe_ratio(r),
        "r20": r,
        "half_ratio_summary": describe_ratio(ratio),
        "pacing_ratio": ratio,
        "sustained_slowdown_share": pd.Series({
            "all": slow.mean(), **slow.groupby(sex_pace).mean().to_dict(), "n": len(slow)}),
        "pacing_cv_summary": pacing_cv(df).describe(),
        "bunching": bunch,
        "bunching_hist": hist,
    }
