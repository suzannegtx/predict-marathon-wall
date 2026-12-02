"""D37: complementary checks decided after the independent review (2026-12-01), declared as post hoc.

Single definition of the three checks, read by the training chain (wall.run_posthoc) and the single test
evaluation (wall.evaluate_posthoc):

| Check | Question | Model trained                                   | Compared with              |
|-------|----------|-------------------------------------------------|----------------------------|
| P2a   | H2 with the 2020 results removed from the history (review I1) | M1-H, history without 2020, main C | main M1, on runners with a 2020-free history |
| P2b   | H2 without the whole-field inputs (review B1) | M1-H without the field-context features, main C  | R3 M1 (frozen robustness model), runners with history |
| P2c   | Attribution of H1 (review I5)             | M1 on the 0-20 km paces, drift, CV, t20, sex and age only, main C | main B1, all test runners |

Same discipline as session 4: hyperparameters of the main models (no search), training rows for fitting,
validation rows for the leakage alarm only, frozen by models/posthoc/manifest.json and the tag
`p06-posthoc-frozen` before the single test evaluation (run twice). Status on every output: post hoc.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from wall import features as FT
from wall import robustness as RB
from wall.config import project_path
from wall.data import KEYS
from wall.guard import load_base_rows, load_labelled_rows
from wall.matrices import PRIMARY

STATUS = "post-hoc check decided after the independent review (D37), not pre-specified"
EXCLUDED_YEARS = (2020,)
FIELD_CONTEXT = tuple(RB.SPECS["R3"]["drop"])                     # t20 rank within edition x sex, edition drift
ABLATION_DROP = ("t20_pct_rank_edition_sex", "edition_median_drift", "goal_gap_min", "temp_c", "race")

SPECS: dict[str, dict] = {
    "P2a": dict(desc="H2 with the 2020 results removed from the history", labels=PRIMARY, models=("M1-H",),
                history="no2020", drop=()),
    "P2b": dict(desc="H2 without the two whole-field inputs: M1-H and M1 both without field-context features (still evaluated retrospectively on finishers)",
                labels=PRIMARY, models=("M1-H",), drop=FIELD_CONTEXT),
    "P2c": dict(desc="H1 ablation: M1 on the 0-20 km paces, drift, CV, t20, sex and age only", labels=PRIMARY,
                models=("M1",), drop=ABLATION_DROP),
}


def model_name(p: str, model: str, label: str) -> str:
    return f"{p}_{model.lower().replace('-', '')}_{label}"


def model_list() -> list[dict]:
    return [dict(p=p, model=m, label=label, history=m.endswith("-H"), name=model_name(p, m, label),
                 file=model_name(p, m, label) + ".joblib")
            for p, s in SPECS.items() for label in s["labels"] for m in s["models"]]


def columns(p: str) -> dict:
    return dict(drop=tuple(SPECS[p]["drop"]), extra=())


HIST_ROWS = [*KEYS, "person_id", "link_main", "race_date", "split_5km_s", "split_20km_s"]


def history(keys: pd.DataFrame, label_periods, include_test: bool = False,
            exclude_years=EXCLUDED_YEARS, stable: bool = False) -> pd.DataFrame:
    """History features (D26 rules, main links) of the rows in `keys` (KEYS + year), with the results of
    `exclude_years` removed from the universe of earlier races. With exclude_years=() it rebuilds the main
    history (used as a reproduction check). Returns KEYS + history features + has_history."""
    rows = keys[[*KEYS, "year"]].merge(load_base_rows("core", HIST_ROWS, include_test=include_test)
                                       .drop(columns="year"), on=KEYS, how="left", validate="one_to_one")
    uni = load_base_rows("extended", [*KEYS, "person_id", "link_main", "race_date", "finish_s"],
                         include_test=include_test)
    uni = uni[uni["link_main"].astype(bool) & uni["person_id"].notna() & ~uni["year"].isin(list(exclude_years))]
    walls = load_labelled_rows(list(label_periods), [*KEYS, *PRIMARY])
    uni = uni.merge(walls[[*KEYS, *PRIMARY]], on=KEYS, how="left")
    rows = rows.assign(link_main=rows["link_main"].fillna(False).astype(bool))
    h = FT.history_features(rows, uni, stable=stable)
    out = pd.concat([rows[KEYS], h], axis=1)
    out["has_history"] = out["hist_n_earlier"] >= 1
    return out


def replace_history(frame: pd.DataFrame, h: pd.DataFrame) -> pd.DataFrame:
    """`frame` with its history columns replaced by those of `h` (same KEYS)."""
    cols = [c for c in h.columns if c.startswith("hist_")] + ["has_history"]
    f = frame.drop(columns=cols).merge(h, on=KEYS, how="left", validate="one_to_one")
    f["has_history"] = f["has_history"].fillna(False).astype(bool)
    return f


def history_changes(before: pd.DataFrame, after: pd.DataFrame) -> dict:
    """Counts of rows whose number of earlier races or eligibility changes (aggregates only)."""
    b = before[[*KEYS, "hist_n_earlier", "has_history"]].merge(
        after[[*KEYS, "hist_n_earlier", "has_history"]], on=KEYS, suffixes=("_before", "_after"))
    changed = (b["hist_n_earlier_before"].fillna(0) != b["hist_n_earlier_after"].fillna(0))
    lost = b["has_history_before"].astype(bool) & ~b["has_history_after"].astype(bool)
    gained = ~b["has_history_before"].astype(bool) & b["has_history_after"].astype(bool)
    return dict(rows=int(len(b)), count_changed=int(changed.sum()), lost_history=int(lost.sum()),
                gained_history=int(gained.sum()), history_before=int(b["has_history_before"].sum()),
                history_after=int(b["has_history_after"].sum()))


def cache_dir() -> Path:
    d = project_path("data", "cache", "posthoc")
    d.mkdir(parents=True, exist_ok=True)
    return d
