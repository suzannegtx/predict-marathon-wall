"""Feasibility step 6: F11 feature coverage, F13 pipeline smoke test, F14 compute (protocol §10).

TRAINING editions only (guard: wall.splits.assert_training_only). No performance on the true label is
computed anywhere:
- F13: end-to-end run (features -> leakage harness -> pipeline fitted inside GroupKFold-by-edition
  folds -> PR-AUC) with a PERMUTED label; expected PR-AUC = prevalence.
- F14: fit time of the smoke LightGBM (and logistic) pipeline on the full training set with the true
  label; fit only, nothing is predicted or scored.
- F11 (data side): missing share per registered feature on training rows.

Outputs: outputs/tables/f11_feature_coverage_train.csv, f13_permuted_label_smoke_train.csv,
f14_compute_train.csv.

Usage:
    python -m wall.f13f14
"""
from __future__ import annotations

import os
import platform
import time

import numpy as np
import pandas as pd

from wall import features as FT
from wall.config import project_path
from wall.data import EDITION, KEYS, load_base
from wall.evaluate import permuted_label_ok, pr_auc
from wall.models import as_input, smoke_lgbm, smoke_logistic
from wall.samples import main_rows
from wall.splits import assert_training_only, edition_id, group_kfold

LABELS = ["wall_smyth30", "wall_v2"]
BASE = [*KEYS, "split_5km_s", "split_10km_s", "split_15km_s", "split_20km_s", "age_band_common", "temp_c",
        "person_id", "link_main", "race_date"]


def training_frame() -> pd.DataFrame:
    """Training pacing rows of the main sample (D24 sex M/F, D29 complete cold-start cases) with labels
    and every model feature of analysis plan v1 (14 cold start + 7 history)."""
    lab = pd.read_parquet(project_path("data", "labels", "labels_core.parquet"),
                          columns=[*KEYS, *EDITION, "sex", "period", *LABELS])
    train = lab[lab["period"] == "train"].drop(columns="period")
    df = train.merge(load_base("core", BASE), on=KEYS, how="left", validate="one_to_one")
    df = df[main_rows(df)].reset_index(drop=True)
    assert_training_only(df)
    # history universe: every release marathon result (D26 strictly earlier), walls from labelled
    # TRAINING editions only (an earlier edition of a training row is itself a training edition)
    uni = load_base("extended", [*KEYS, "person_id", "link_main", "race_date", "year", "finish_s"])
    uni = uni[uni["link_main"].astype(bool) & uni["person_id"].notna()]
    uni = uni.merge(train[[*KEYS, *LABELS]], on=KEYS, how="left")
    feats = pd.concat([FT.build_cold_start(df), FT.history_features(df, uni)], axis=1)
    # `year` is kept for the edition folds only; it is not a model feature (D28)
    return pd.concat([df[[*KEYS, "year", *LABELS]], feats], axis=1)


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    reg = FT.registry()
    rows = [dict(feature=f, block=reg[f].block, available_at_km=reg[f].available_at_km,
                 cold_start=reg[f].cold_start, missing_share=float(df[f].isna().mean()))
            for f in FT.history_names()]
    return pd.DataFrame(rows).round(4)


def permuted_smoke(df: pd.DataFrame, seed: int = 0, n_splits: int = 5) -> pd.DataFrame:
    """F13: GroupKFold-by-edition PR-AUC on a permuted label, per label and pipeline."""
    rng = np.random.default_rng(seed)
    specs = [("logistic", "cold_start", FT.cold_start_names(), smoke_logistic),
             ("logistic", "history", FT.history_names(), smoke_logistic),
             ("lightgbm_200", "cold_start", FT.cold_start_names(),
              lambda c: smoke_lgbm(c, n_estimators=200))]
    folds = list(group_kfold(df, n_splits))
    ed = edition_id(df).to_numpy()
    assert all(not set(ed[a]) & set(ed[b]) for a, b in folds)
    rows = []
    for lab in LABELS:
        y = rng.permutation(df[lab].astype(int).to_numpy())
        for model, fset, cols, make in specs:
            x = as_input(df, cols)
            p = np.zeros(len(df))
            t0 = time.perf_counter()
            for tr, va in folds:
                m = make(cols).fit(x.iloc[tr], y[tr])
                p[va] = m.predict_proba(x.iloc[va])[:, 1]
            pr, prev = pr_auc(y, p), float(y.mean())
            rows.append(dict(label=lab, model=model, features=fset, n_features=len(cols), folds=n_splits,
                             rows=len(df), prevalence=prev, pr_auc_permuted=pr, gap=pr - prev,
                             passes=permuted_label_ok(pr, prev), seconds=time.perf_counter() - t0))
    return pd.DataFrame(rows).round(4)


def compute_time(df: pd.DataFrame) -> pd.DataFrame:
    """F14: fit time on the full training set (true label, fit only, nothing scored)."""
    rows = []
    cols = FT.cold_start_names()
    x = as_input(df, cols)
    for lab in LABELS:
        y = df[lab].astype(int).to_numpy()
        for name, make in [("lightgbm_500_trees_63_leaves", lambda: smoke_lgbm(cols)),
                           ("logistic", lambda: smoke_logistic(cols))]:
            t0 = time.perf_counter()
            make().fit(x, y)
            rows.append(dict(label=lab, model=name, rows=len(df), n_features=len(cols),
                             fit_seconds=round(time.perf_counter() - t0, 1)))
    out = pd.DataFrame(rows)
    out["cpu_count"] = os.cpu_count()
    out["platform"] = platform.platform(terse=True)
    return out


def main() -> int:
    out = project_path("outputs", "tables")
    t0 = time.perf_counter()
    df = training_frame()
    print(f"training frame: {len(df):,} rows, built in {time.perf_counter() - t0:.0f} s")
    for name, t in [("f11_feature_coverage_train", coverage(df)),
                    ("f13_permuted_label_smoke_train", permuted_smoke(df)),
                    ("f14_compute_train", compute_time(df))]:
        t.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}:\n{t.to_string(index=False)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
