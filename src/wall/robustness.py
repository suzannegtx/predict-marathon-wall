"""Robustness analyses of analysis plan v1 §8 (session 4, pre-specified; decisions D35).

This module holds the single definition of every robustness variant (R1-R9) and the data transforms they
need. Training code (wall.run_robustness) and the test evaluation (wall.evaluate_robustness) both read it,
so a variant cannot be trained one way and scored another.

| R  | Variant                                   | Models refitted                 |
|----|-------------------------------------------|---------------------------------|
| R1 | no sex; t20 rank within edition, all sexes | B1 (age x decile), M1, M2      |
| R2 | no start temperature                      | M1, M2                          |
| R3 | no field context (t20 rank, edition drift) | B1 (fixed deciles), M1, M2     |
| R4 | trained without Boston                    | B1, M1, M2, M1-H, M2-H          |
| R5 | history from medium links too             | M1-H, M2-H                      |
| R6 | wall_v2 with peers stratified by sex      | B1, M1, M2                      |
| R7 | wall_v2 with gamma = delta/4 and delta    | B1, M1                          |
| R8 | M2 monotone increasing in the 20 km drift | M2                              |
| R9 | runners present in training removed      | none (main models)              |

Hyperparameters come from the main models (D35 a): no new search. Nothing here reads test rows unless a
caller passes `include_test=True`, which goes through the guard.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from wall import features as FT
from wall import labels as L
from wall.config import load_labels, project_path
from wall.data import KEYS
from wall.guard import load_base_rows, load_labelled_rows
from wall.matrices import PRIMARY

STATUS = "pre-specified robustness (plan v1 §8, D35)"
RANK_ALL = "t20_pct_rank_edition"
R6_LABEL = "wall_v2_r6"
R7_LABELS = {"wall_v2_g00625": 0.25 / 4, "wall_v2_g025": 0.25}   # gamma = delta / 4 and delta (delta = 0.25)
ROB_LABELS = [R6_LABEL, *R7_LABELS]
PACE_COLS = ["pace_0_5", "pace_5_10", "pace_10_15", "pace_15_20", "pace_20_25", "pace_25_30", "pace_30_35",
             "pace_35_40", "pace_40_F"]

SPECS: dict[str, dict] = {
    "R1": dict(desc="without the sex feature", labels=PRIMARY, models=("B1", "M1", "M2"),
               drop=("sex", "t20_pct_rank_edition_sex"), extra=(RANK_ALL,),
               b1=dict(keys=("t20_decile", "age_band_common"), fallback=("t20_decile",), fixed=False)),
    "R2": dict(desc="without start temperature (New York 2026 added at test)", labels=PRIMARY,
               models=("M1", "M2"), drop=("temp_c",)),
    "R3": dict(desc="without field-context features", labels=PRIMARY, models=("B1", "M1", "M2"),
               drop=("t20_pct_rank_edition_sex", "edition_median_drift"),
               b1=dict(keys=("sex", "t20_decile", "age_band_common"), fallback=("sex", "t20_decile"), fixed=True)),
    "R4": dict(desc="trained without Boston", labels=PRIMARY, models=("B1", "M1", "M2", "M1-H", "M2-H"),
               exclude_race="Boston"),
    "R5": dict(desc="history with medium links (link_robust)", labels=PRIMARY, models=("M1-H", "M2-H"),
               history="robust"),
    "R6": dict(desc="wall_v2 with peers stratified by sex", labels=[R6_LABEL], base_label="wall_v2",
               models=("B1", "M1", "M2")),
    "R7": dict(desc="wall_v2 with gamma = delta/4 and gamma = delta", labels=list(R7_LABELS),
               base_label="wall_v2", models=("B1", "M1")),
    "R8": dict(desc="M2 with a monotone increasing constraint on the 20 km drift", labels=PRIMARY,
               models=("M2",), monotone=("drift_15_20_vs_5_10",)),
    "R9": dict(desc="test runners present in training removed (grouping by person)", labels=PRIMARY, models=()),
}


def base_label(r: str, label: str) -> str:
    return SPECS[r].get("base_label", label)


def model_name(r: str, model: str, label: str) -> str:
    return f"{r}_{model.lower().replace('-', '')}_{label}"


def model_list() -> list[dict]:
    """Every robustness model to train (D35): r, model, label, base label, history flag, file name."""
    out = []
    for r, s in SPECS.items():
        for label in s["labels"]:
            for m in s["models"]:
                ext = {"B1": ".json", "M1": ".joblib", "M1-H": ".joblib"}.get(m, ".txt")
                out.append(dict(r=r, model=m, label=label, base_label=base_label(r, label), history=m.endswith("-H"),
                                name=model_name(r, m, label), file=model_name(r, m, label) + ext))
    return out


def main_settings(tasks_dir: Path, label: str) -> dict:
    """Hyperparameters of the main models for `label` (D35 a), read from the session-2 task results."""
    res = lambda t: json.loads((tasks_dir / f"{t}.json").read_text(encoding="utf-8"))["result"]  # noqa: E731
    return dict(m1_C=res(f"m1__{label}__final")["selected_C"], m1h_C=res(f"m1h__{label}__final")["selected_C"],
                m2=res(f"m2__{label}__final"), m2h=res(f"m2h__{label}__final"))


def columns(r: str, history: bool) -> dict:
    """Feature arguments of a variant: drop / extra for wall.ladder (M1 and LightGBM)."""
    s = SPECS[r]
    return dict(drop=tuple(s.get("drop", ())), extra=tuple(s.get("extra", ())))


# ---------------------------------------------------------------- data transforms


def add_rank_all(frame: pd.DataFrame) -> pd.DataFrame:
    """R1: percentile rank of t20 within edition, all sexes, on the frame's rows."""
    f = frame.copy()
    f[RANK_ALL] = (f["t20_s"].astype("float64")
                   .groupby([f["race"].astype(str), f["year"]]).rank(pct=True).astype("float32"))
    return f


def peer_groups_by_sex(lab: pd.DataFrame, labels: dict | None = None) -> pd.Series:
    """R6: D18 peer groups within edition x sex (M, F); other rows and editions without a valid q -> NA.
    Group codes are made distinct across sexes (F groups + 100)."""
    labels = labels or load_labels()
    out = pd.Series(pd.NA, index=lab.index, dtype="Int64")
    for offset, sx in ((0, "M"), (100, "F")):
        sub = lab[lab["sex"] == sx]
        if len(sub):
            g, _ = L.peer_groups(sub, labels)
            out.loc[sub.index] = (g + offset).astype("Int64")
    return out.rename("peer_group")


def wall_v2_from_paces(lab: pd.DataFrame, group: pd.Series, labels: dict | None = None,
                       gamma: float | None = None) -> pd.Series:
    """wall_v2 from segment paces and a peer-group assignment (§4.5 steps 1-3, frozen delta)."""
    labels = labels or load_labels()
    p = lab[PACE_COLS].astype("float64")
    med = p.groupby([lab["race"].astype(str), lab["year"], group], dropna=False).transform("median")
    r = p / med
    r[group.isna().to_numpy()] = np.nan
    r.columns = [c.replace("pace_", "r_", 1) for c in PACE_COLS]
    d = L.excess_slowdown(r, labels)
    w = labels["wall_v2"]
    return L.wall_v2(d, w["delta"], w["gamma"] if gamma is None else gamma, labels)["wall_v2"]


def wall_v2_gamma(lab: pd.DataFrame, gamma: float, labels: dict | None = None) -> pd.Series:
    """R7: wall_v2 from the frozen excess slowdowns D with another gamma."""
    labels = labels or load_labels()
    d = lab[[c.replace("pace_", "D_", 1) for c in PACE_COLS]].astype("float64")
    return L.wall_v2(d, labels["wall_v2"]["delta"], gamma, labels)["wall_v2"]


def variant_labels(lab: pd.DataFrame, labels: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """R6 and R7 labels for labelled rows (columns KEYS, race, year, sex, split_20km_s, pace_*, D_*,
    peer_group, wall_v2). Returns (KEYS + labels, checks): the same code with the frozen peer groups and
    gamma must reproduce the frozen wall_v2 (agreement shares)."""
    labels = labels or load_labels()
    lab = lab.reset_index(drop=True)
    ref = lab["wall_v2"].astype("Float64")
    same = lambda v: float((v.astype("Float64") == ref).fillna(v.isna() & ref.isna()).mean())  # noqa: E731
    checks = dict(rows=int(len(lab)),
                  reproduce_peers=same(wall_v2_from_paces(lab, lab["peer_group"].astype("Int64"), labels)),
                  reproduce_gamma=same(wall_v2_gamma(lab, labels["wall_v2"]["gamma"], labels)))
    out = lab[KEYS].copy()
    out[R6_LABEL] = wall_v2_from_paces(lab, peer_groups_by_sex(lab, labels), labels).astype("float32")
    for name, g in R7_LABELS.items():
        out[name] = wall_v2_gamma(lab, g, labels).astype("float32")
    for c in ROB_LABELS:
        checks[f"{c}_positives"] = int(np.nansum(out[c]))
        checks[f"{c}_defined"] = int(out[c].notna().sum())
    return out, checks


LABEL_INPUT = [*KEYS, "race", "year", "sex", "split_20km_s", *PACE_COLS,
               *[c.replace("pace_", "D_", 1) for c in PACE_COLS], "peer_group", "wall_v2"]


def load_variant_labels(periods, include_test: bool = False) -> tuple[pd.DataFrame, dict]:
    """R6 / R7 labels for the core labelled rows of `periods` (test only through the guard)."""
    lab = load_labelled_rows(list(periods), LABEL_INPUT)
    parts, checks = [], {}
    for p, g in lab.groupby("period", sort=False):      # peer groups are per edition: periods are independent
        out, c = variant_labels(g.drop(columns="period"))
        parts.append(out)
        checks[p] = c
    return pd.concat(parts, ignore_index=True), checks


HIST_BASE = [*KEYS, "person_id", "link_robust", "race_date", "split_5km_s", "split_20km_s"]


def robust_history(keys: pd.DataFrame, label_periods, include_test: bool = False) -> pd.DataFrame:
    """R5: history features (D26 rules) with `link_robust` links for the rows and the universe.
    `keys` holds KEYS and year of the frame's rows; returns KEYS + history features + has_history."""
    rows = keys[[*KEYS, "year"]].merge(load_base_rows("core", HIST_BASE, include_test=include_test)
                                       .drop(columns="year"), on=KEYS, how="left", validate="one_to_one")
    uni = load_base_rows("extended", [*KEYS, "person_id", "link_robust", "race_date", "finish_s"],
                         include_test=include_test)
    uni = uni[uni["link_robust"].fillna(False).astype(bool) & uni["person_id"].notna()]
    walls = load_labelled_rows(list(label_periods), [*KEYS, *PRIMARY])
    uni = uni.merge(walls[[*KEYS, *PRIMARY]], on=KEYS, how="left")
    rows = rows.assign(link_main=rows["link_robust"].fillna(False).astype(bool))
    h = FT.history_features(rows, uni)
    out = pd.concat([rows[KEYS], h], axis=1)
    out["has_history"] = out["hist_n_earlier"] >= 1
    return out


def training_persons() -> set:
    """R9: persons (main links) with at least one row in the main training sample."""
    from wall.matrices import load_frame
    tr = load_frame("train", columns=KEYS)
    b = load_base_rows("core", [*KEYS, "person_id", "link_main"])
    b = tr.merge(b.drop(columns="year"), on=KEYS, how="left")
    b = b[b["link_main"].fillna(False).astype(bool) & b["person_id"].notna()]
    return set(b["person_id"].astype(str))


def cache_dir() -> Path:
    d = project_path("data", "cache", "robustness")
    d.mkdir(parents=True, exist_ok=True)
    return d
