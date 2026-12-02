"""Feature registry and feature builders (protocol §6, §7; leakage harness F11).

Every feature declares `available_at_km`: 0 = known before the start, 20 = known at the 20 km split.
Nothing above MAX_KM is allowed. `check_registry` and `check_columns` are the harness: any model
input goes through `check_columns`, which raises LeakageError on an unregistered, forbidden or
late feature (e.g. an injected finish time).

History features follow D26: only marathons strictly earlier than the current race (earlier race
date when both are known; with a missing date, only strictly earlier calendar years count).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_KM = 20
FINISH_KM = 42.195


class LeakageError(ValueError):
    """A model input is not knowable at 20 km (or before the start)."""


@dataclass(frozen=True)
class Feature:
    name: str
    block: str
    available_at_km: float
    kind: str                 # "num" or "cat"
    cold_start: bool = True   # also part of the history model unless history_only
    model_feature: bool = True  # False: registered for traceability, never a model input (D28)
    variant: bool = False       # True: robustness-model input only (D35), never in the main feature lists


F = Feature
REGISTRY: tuple[Feature, ...] = (
    F("pace_0_5", "pacing_0_20", 5, "num"),
    F("pace_5_10", "pacing_0_20", 10, "num"),
    F("pace_10_15", "pacing_0_20", 15, "num"),
    F("pace_15_20", "pacing_0_20", 20, "num"),
    F("drift_15_20_vs_5_10", "pacing_0_20", 20, "num"),
    F("cv_pace_0_20", "pacing_0_20", 20, "num"),
    F("t20_s", "level_20", 20, "num"),
    F("t20_pct_rank_edition_sex", "level_20", 20, "num"),
    F("sex", "profile", 0, "cat"),
    F("age_band_race", "profile", 0, "cat", model_feature=False),     # not a model feature (D28)
    F("age_band_common", "profile", 0, "cat"),
    F("temp_c", "conditions", 0, "num"),
    F("race", "conditions", 0, "cat"),
    F("year", "conditions", 0, "num", model_feature=False),           # not a model feature (D28)
    F("covid_era", "conditions", 0, "cat", model_feature=False),      # not a model feature (D28)
    F("edition_median_drift", "field_realtime", 20, "num"),
    F("goal_gap_min", "implicit_goal", 20, "num"),
    # history model only (D7, D26)
    F("hist_n_earlier", "history", 0, "num", cold_start=False),
    F("hist_best_finish_s", "history", 0, "num", cold_start=False),
    F("hist_prev_finish_s", "history", 0, "num", cold_start=False),
    F("hist_years_since_last", "history", 0, "num", cold_start=False),
    F("hist_prev_wall_smyth30", "history", 0, "cat", cold_start=False),
    F("hist_prev_wall_v2", "history", 0, "cat", cold_start=False),
    F("hist_over_ambition", "over_ambition", 20, "num", cold_start=False),
    # robustness only (D35 b-prime): t20 percentile rank within edition, all sexes
    F("t20_pct_rank_edition", "level_20", 20, "num", variant=True),
)

# Known post-20 km or outcome-derived columns (protocol §6, non-exhaustive): rejected by name.
FORBIDDEN = {
    "finish_s", "half_s", "split_25km_s", "split_30km_s", "split_35km_s", "split_40km_s", "place",
    "finish_band", "r20", "age_graded_finish", "temp_c_win_mean", "temp_c_win_max", "severity",
    "late_excess", "typology", "onset_v2", "onset_smyth20", "onset_smyth30",
}

GOAL_TARGETS_S = np.arange(2.5, 6.01, 0.5) * 3600   # 2:30, 3:00, ..., 6:00 (plan v1 §4, D29)
GOAL_CLIP_MIN = 15.0                                 # signed distance clipped to [-15, +15] min


def registry(names: list[str] | None = None, reg: tuple[Feature, ...] = REGISTRY) -> dict[str, Feature]:
    d = {f.name: f for f in reg}
    return d if names is None else {n: d[n] for n in names}


def check_registry(reg: tuple[Feature, ...] = REGISTRY, max_km: float = MAX_KM) -> None:
    late = [f.name for f in reg if f.available_at_km > max_km]
    if late:
        raise LeakageError(f"features available after {max_km} km: {late}")
    bad = [f.name for f in reg if f.name in FORBIDDEN]
    if bad:
        raise LeakageError(f"forbidden features registered: {bad}")


def check_columns(cols, reg: tuple[Feature, ...] = REGISTRY, max_km: float = MAX_KM) -> None:
    """Harness: every model input column must be a registered feature with available_at_km <= max_km."""
    check_registry(reg, max_km)
    d = registry(reg=reg)
    forbidden = [c for c in cols if c in FORBIDDEN]
    unknown = [c for c in cols if c not in d and c not in FORBIDDEN]
    late = [c for c in cols if c in d and d[c].available_at_km > max_km]
    excluded = [c for c in cols if c in d and not d[c].model_feature]
    if forbidden or unknown or late or excluded:
        raise LeakageError(f"rejected inputs - forbidden: {forbidden}, unregistered: {unknown}, late: {late}, "
                           f"not a model feature (D28): {excluded}")


def cold_start_names(reg: tuple[Feature, ...] = REGISTRY) -> list[str]:
    """Cold-start model features (plan v1 §4)."""
    return [f.name for f in reg if f.cold_start and f.model_feature and not f.variant]


def history_names(reg: tuple[Feature, ...] = REGISTRY) -> list[str]:
    """History-model features: cold start + history (plan v1 §4)."""
    return [f.name for f in reg if f.model_feature and not f.variant]


def goal_gap_min(t20_s: pd.Series) -> pd.Series:
    """Implicit goal (plan v1 §4): projected finish t20 x 42.195 / 20, signed distance in minutes to the
    nearest target in {2:30, ..., 6:00}, clipped to [-15, +15]."""
    proj = t20_s.astype("float64") * FINISH_KM / 20
    nearest = GOAL_TARGETS_S[np.abs(proj.to_numpy()[:, None] - GOAL_TARGETS_S[None, :]).argmin(axis=1)]
    return ((proj - nearest) / 60).clip(-GOAL_CLIP_MIN, GOAL_CLIP_MIN).rename("goal_gap_min")


def build_cold_start(df: pd.DataFrame) -> pd.DataFrame:
    """Cold-start features from base columns. Uses only splits up to 20 km and pre-race fields."""
    t = df[["split_5km_s", "split_10km_s", "split_15km_s", "split_20km_s"]].astype("float64")
    p = pd.DataFrame({"pace_0_5": t["split_5km_s"] / 5,
                      "pace_5_10": (t["split_10km_s"] - t["split_5km_s"]) / 5,
                      "pace_10_15": (t["split_15km_s"] - t["split_10km_s"]) / 5,
                      "pace_15_20": (t["split_20km_s"] - t["split_15km_s"]) / 5}, index=df.index)
    out = p.copy()
    out["drift_15_20_vs_5_10"] = p["pace_15_20"] / p["pace_5_10"]
    out["cv_pace_0_20"] = p.std(axis=1, ddof=0) / p.mean(axis=1)
    out["t20_s"] = t["split_20km_s"]
    out["t20_pct_rank_edition_sex"] = t["split_20km_s"].groupby(
        [df["race"], df["year"], df["sex"].fillna("NA")]).rank(pct=True)
    for c in ["sex", "age_band_common", "race"]:
        out[c] = df[c].astype("string")
    out["temp_c"] = df["temp_c"].astype("float64")
    out["edition_median_drift"] = out["drift_15_20_vs_5_10"].groupby([df["race"], df["year"]]).transform("median")
    out["goal_gap_min"] = goal_gap_min(t["split_20km_s"])
    return out[cold_start_names()]


def _dated(df: pd.DataFrame, fill: str) -> pd.Series:
    """D26 date: race_date, or 1 Jan / 31 Dec of the year when missing (see history_features)."""
    d = pd.to_datetime(df["race_date"]).astype("datetime64[ns]")
    return d.fillna(pd.to_datetime(df["year"].astype(int).astype(str) + fill).astype("datetime64[ns]"))


def history_features(rows: pd.DataFrame, universe: pd.DataFrame, stable: bool = False) -> pd.DataFrame:
    """History features (D7, D26) for `rows` (columns person_id, link_main, race_date, year, and the
    cold-start paces) from `universe` (one row per person x earlier result: person_id, race_date, year,
    finish_s, and optional wall_smyth30 / wall_v2 when the earlier edition is labelled).

    D26: a universe result counts only if strictly earlier. A missing universe date is set to 31 Dec of
    its year and a missing row date to 1 Jan, so with a missing date only strictly earlier years count.
    Rows without a main link get NA history (n_earlier = 0).

    `stable=True` (diagnostic of the second review, I-5; never used by the frozen models): results of a person
    on the same date are ordered by the result keys with a stable sort, so the features no longer depend on
    the row order of the universe. The default keeps the frozen behaviour."""
    u = universe.copy()
    u["race_date"] = _dated(u, "-12-31")
    for c in ["wall_smyth30", "wall_v2"]:
        if c not in u:
            u[c] = pd.NA
    if stable:
        tie = [c for c in ("source_db", "id") if c in u.columns]
        u = u.sort_values(["person_id", "race_date", *tie], kind="mergesort")
    else:
        u = u.sort_values(["person_id", "race_date"])
    u["k"] = u.groupby("person_id").cumcount() + 1
    u["best"] = u.groupby("person_id")["finish_s"].cummin()
    u = u.sort_values("race_date", kind="mergesort") if stable else u.sort_values("race_date")
    linked = rows["link_main"].astype(bool) & rows["person_id"].notna()
    q = rows.loc[linked, ["person_id", "race_date", "year"]].copy()
    q["race_date"] = _dated(q, "-01-01")
    q = q.reset_index().sort_values("race_date")
    m = pd.merge_asof(q, u[["person_id", "race_date", "k", "best", "finish_s", "wall_smyth30", "wall_v2"]]
                      .rename(columns={"race_date": "prev_date"}),
                      left_on="race_date", right_on="prev_date", by="person_id",
                      allow_exact_matches=False, direction="backward").set_index("index")
    out = pd.DataFrame(index=rows.index)
    out["hist_n_earlier"] = 0.0
    out.loc[m.index, "hist_n_earlier"] = m["k"].fillna(0).to_numpy()
    out["hist_best_finish_s"] = m["best"].reindex(rows.index)
    out["hist_prev_finish_s"] = m["finish_s"].reindex(rows.index)
    out["hist_years_since_last"] = ((m["race_date"] - m["prev_date"]).dt.days / 365.25).reindex(rows.index)
    for c in ["wall_smyth30", "wall_v2"]:
        out[f"hist_prev_{c}"] = m[c].reindex(rows.index).astype("string")
    if {"split_5km_s", "split_20km_s"} <= set(rows.columns):
        base_pace = (rows["split_20km_s"] - rows["split_5km_s"]) / 15
        out["hist_over_ambition"] = base_pace / (out["hist_best_finish_s"] / FINISH_KM)
    else:
        out["hist_over_ambition"] = np.nan
    return out
