"""Model pipelines (protocol §9.1).

Feasibility stage: only the smoke-test pipelines used by F13 / F14 exist here. Every pipeline is a
single scikit-learn object, so imputation, scaling and encoding are fitted inside each training fold
(§7.2), and every input goes through the leakage harness (`wall.features.check_columns`).
The full model ladder (B0-B2, M1 with splines and interactions, M2, M3) is built after the
analysis-plan freeze.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from wall.features import check_columns, registry


def split_kinds(cols: list[str]) -> tuple[list[str], list[str]]:
    reg = registry()
    return [c for c in cols if reg[c].kind == "num"], [c for c in cols if reg[c].kind == "cat"]


def preprocessor(cols: list[str], scale: bool = True) -> ColumnTransformer:
    check_columns(cols)
    num, cat = split_kinds(cols)
    num_steps = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10))]), cat),
    ])


def smoke_logistic(cols: list[str]) -> Pipeline:
    """Plain logistic regression (no splines): pipeline smoke test only, not M1."""
    return Pipeline([("prep", preprocessor(cols)), ("clf", LogisticRegression(max_iter=500))])


def smoke_lgbm(cols: list[str], **params) -> Pipeline:
    """LightGBM in the same pipeline: smoke test and compute check (F14) only, not tuned M2."""
    from lightgbm import LGBMClassifier
    p = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, n_jobs=-1, verbose=-1, random_state=0)
    p.update(params)
    return Pipeline([("prep", preprocessor(cols, scale=False)), ("clf", LGBMClassifier(**p))])


def as_input(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Model input matrix; the harness runs again on the actual columns passed."""
    check_columns(list(cols))
    x = df[cols].copy()
    for c in split_kinds(cols)[1]:
        x[c] = x[c].astype("object").where(x[c].notna(), None)
    return x
