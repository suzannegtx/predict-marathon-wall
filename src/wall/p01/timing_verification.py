# Vendored from Project 01 (The Performance Paradox), commit 48226a2, file src/transformation/timing_verification.py.
# Logic unchanged. Project 06 changes are I/O only and marked 'P06 I/O': imports, data paths,
# and removal of the command-line main() (orchestration lives in wall.data).
"""D25: timing basis verified from splits.

With chip (net) timing every runner's clock starts when they cross the start line, so the first
5 km takes about as long as the next 5 km at every level of the field. With gun timing the clock
starts at the gun: runners at the back cross the line minutes later, and that wait is added to t5
only. The implied start delay

    delay = t5 - (t10 - t5)        (seconds)

is therefore close to 0 at every finish-time decile under chip timing. Under gun timing it grows
towards the back of the field by several minutes. Pacing itself moves the chip value a little
(often negative at the back), so the reference is not 0 but the race's own published-chip
editions: the calibration range is the min-max of their bottom-decile (slowest) medians.

Only within-edition quantities are used: no outcome is compared across years.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CLASS_PUBLISHED = "published"
CHIP_VERIFIED, GUN_SUSPECTED, INCONCLUSIVE = "chip_verified", "gun_suspected", "inconclusive"


def delay_by_decile(df: pd.DataFrame, vcfg: dict) -> pd.DataFrame:
    """Median implied start delay per edition x finish-time decile (1 = fastest).

    `df` needs race, year, finish_s and split_{start_km}km_s, split_{next_km}km_s.
    Valid rows: 0 < t5 < t10 and finish present. Deciles are formed among valid rows."""
    t5c, t10c = f"split_{vcfg['start_km']}km_s", f"split_{vcfg['next_km']}km_s"
    d = df[["race", "year", "finish_s", t5c, t10c]].copy()
    d = d[(d[t5c] > 0) & (d[t10c] > d[t5c]) & d["finish_s"].notna()]
    if d.empty:
        return pd.DataFrame(columns=["race", "year", "decile", "n", "median_delay_s"])
    d["delay"] = d[t5c] - (d[t10c] - d[t5c])
    k = vcfg["n_deciles"]
    rank = d.groupby(["race", "year"])["finish_s"].rank(method="first")
    size = d.groupby(["race", "year"])["finish_s"].transform("size")
    d["decile"] = np.ceil(rank * k / size).astype(int).clip(1, k)
    out = (d.groupby(["race", "year", "decile"])["delay"]
           .agg(n="size", median_delay_s="median").reset_index())
    return out


def _edition_summary(dec: pd.DataFrame, k: int) -> pd.DataFrame:
    rows = []
    for (race, year), g in dec.groupby(["race", "year"]):
        g = g.sort_values("decile")
        bottom = g.loc[g["decile"] == k, "median_delay_s"]
        varies = len(g) >= 3 and g["median_delay_s"].nunique() > 1
        rho = spearmanr(g["decile"], g["median_delay_s"]).statistic if varies else np.nan
        rows.append(dict(race=race, year=year, n_valid=int(g["n"].sum()),
                         bottom_decile_delay_s=float(bottom.iloc[0]) if len(bottom) else np.nan,
                         top_decile_delay_s=float(g["median_delay_s"].iloc[0]),
                         delay_rank_corr=float(rho)))
    return pd.DataFrame(rows, columns=["race", "year", "n_valid", "bottom_decile_delay_s",
                                       "top_decile_delay_s", "delay_rank_corr"])


def calibration(summary: pd.DataFrame, published: pd.Series, vcfg: dict) -> pd.DataFrame:
    """Per race: range of bottom-decile delay over published-chip editions with enough rows."""
    s = summary[published.reindex(summary.index).eq("chip").to_numpy()
                & (summary["n_valid"] >= vcfg["min_valid_rows"])]
    return (s.groupby("race")["bottom_decile_delay_s"]
            .agg(cal_n_editions="size", cal_lo_s="min", cal_hi_s="max").reset_index())


def classify(row: pd.Series, vcfg: dict) -> str:
    if not (row["n_valid"] >= vcfg["min_valid_rows"]) or pd.isna(row["bottom_decile_delay_s"]):
        return INCONCLUSIVE
    b, tol = row["bottom_decile_delay_s"], vcfg["tolerance_s"]
    if pd.notna(row["cal_lo_s"]) and row["cal_lo_s"] - tol <= b <= row["cal_hi_s"] + tol:
        return CHIP_VERIFIED
    if b > vcfg["gun_min_bottom_delay_s"] and row["delay_rank_corr"] >= vcfg["gun_min_rank_corr"]:
        return GUN_SUSPECTED
    return INCONCLUSIVE


def verify_timing(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Edition-level D25 table and the decile table it is based on.

    `df` (row level) needs race, year, finish_s, the two split columns and timing_basis (published value).
    Returns (editions, deciles). editions columns: race, year, timing_basis_published, n_valid,
    bottom_decile_delay_s, top_decile_delay_s, delay_rank_corr, cal_n_editions, cal_lo_s, cal_hi_s,
    timing_verification_class, timing_basis_verified, timing_sensitivity_flag."""
    vcfg = cfg["timing"]["verification"]
    k = vcfg["n_deciles"]
    ed = df.groupby(["race", "year"], as_index=False)["timing_basis"].first()
    ed["timing_basis_published"] = ed["timing_basis"].astype("string").str.strip().str.lower()
    ed = ed.drop(columns="timing_basis")
    dec = delay_by_decile(df, vcfg)
    summ = ed.merge(_edition_summary(dec, k), on=["race", "year"], how="left")
    summ["n_valid"] = summ["n_valid"].fillna(0).astype(int)
    cal = calibration(summ, summ["timing_basis_published"], vcfg)
    summ = summ.merge(cal, on="race", how="left")
    published = summ["timing_basis_published"].isin(vcfg["published_values"]).fillna(False).astype(bool)
    cls = [CLASS_PUBLISHED if p else classify(r, vcfg) for p, (_, r) in zip(published, summ.iterrows())]
    summ["timing_verification_class"] = pd.array(cls, dtype="string")
    verified = np.where(published, summ["timing_basis_published"].astype(object),
                        np.select([summ["timing_verification_class"].eq(CHIP_VERIFIED).to_numpy(bool),
                                   summ["timing_verification_class"].eq(GUN_SUSPECTED).to_numpy(bool)],
                                  ["chip", "gun"], "unverified"))
    summ["timing_basis_verified"] = pd.array(verified, dtype="string")
    summ["timing_sensitivity_flag"] = summ["timing_basis_verified"].ne("chip").astype(bool)
    return summ.sort_values(["race", "year"]).reset_index(drop=True), dec
