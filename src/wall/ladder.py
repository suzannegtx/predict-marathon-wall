"""Model ladder of analysis plan v1 §5: M1 / M1-H pipelines and LightGBM helpers (M2, M2-H, M3).

Every model input passes the leakage harness (`wall.features.check_columns`). Preprocessing of M1
(spline knots, scaling, imputation, encoding) lives inside one scikit-learn pipeline, so it is fitted
inside each training fold (protocol §7.2). LightGBM handles missing values natively; categoricals are
passed as integer codes whose category lists are fixed on training rows (wall.matrices).
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from wall import features as FT
from wall.splines import NaturalSpline

M1_SPLINE = ["pace_0_5", "pace_5_10", "pace_10_15", "pace_15_20", "drift_15_20_vs_5_10", "cv_pace_0_20",
             "t20_s", "t20_pct_rank_edition_sex", "goal_gap_min", "temp_c"]
M1_LINEAR = ["edition_median_drift"]          # one value per edition: a spline could learn editions
M1_CAT = ["sex", "age_band_common", "race"]
HIST_SPLINE = ["hist_best_finish_s", "hist_prev_finish_s", "hist_over_ambition", "hist_years_since_last"]
HIST_COUNT = ["hist_n_earlier"]                # linear, capped at the training 99th percentile (D30f)
HIST_NUM = HIST_COUNT + HIST_SPLINE
HIST_CAT = ["hist_prev_wall_smyth30", "hist_prev_wall_v2"]


def _interactions(x: pd.DataFrame) -> np.ndarray:
    """A-priori interactions (plan v1 §5): drift x temperature, sex (F) x t20."""
    female = (x["sex"].astype(str) == "F").to_numpy(dtype="float64")
    return np.column_stack([x["drift_15_20_vs_5_10"].to_numpy("float64") * x["temp_c"].to_numpy("float64"),
                            female * x["t20_s"].to_numpy("float64")])


def _interactions_sel(x: pd.DataFrame, drift_temp: bool = True, female_t20: bool = True) -> np.ndarray:
    """Interactions of `_interactions` restricted to those whose variables are present (robustness, D35)."""
    cols = []
    if drift_temp:
        cols.append(x["drift_15_20_vs_5_10"].to_numpy("float64") * x["temp_c"].to_numpy("float64"))
    if female_t20:
        cols.append((x["sex"].astype(str) == "F").to_numpy(dtype="float64") * x["t20_s"].to_numpy("float64"))
    return np.column_stack(cols)


class QuantileCap(BaseEstimator, TransformerMixin):
    """Caps each column at its `q` quantile, learnt on the training rows of the fold (D30f)."""

    def __init__(self, q: float = 0.99):
        self.q = q

    def fit(self, X, y=None):
        self.cap_ = np.nanquantile(np.asarray(X, dtype="float64"), self.q, axis=0)
        return self

    def transform(self, X):
        return np.minimum(np.asarray(X, dtype="float64"), self.cap_)


NO_AGE_RACE = ("age_band_common", "race")    # external validation models (D20c)


def _m1_parts(drop: tuple[str, ...], extra: tuple[str, ...]) -> tuple[list[str], list[str]]:
    """Spline and linear columns of M1 after removing `drop` and appending `extra` splines (D35)."""
    spline = [c for c in M1_SPLINE if c not in drop] + [c for c in extra if c not in M1_SPLINE]
    linear = [c for c in M1_LINEAR if c not in drop]
    return spline, linear


def m1_columns(history: bool = False, no_age_race: bool = False, drop: tuple[str, ...] = (),
               extra: tuple[str, ...] = ()) -> list[str]:
    drop = tuple(drop) + (NO_AGE_RACE if no_age_race else ())
    cat = [c for c in M1_CAT if c not in drop]
    spline, linear = _m1_parts(drop, tuple(extra))
    cols = spline + linear + cat + ((HIST_NUM + HIST_CAT) if history else [])
    FT.check_columns(cols)
    return cols


def m1_pipeline(C: float, history: bool = False, no_age_race: bool = False, df: int = 4,
                max_iter: int = 1000, seed: int = 20261129, drop: tuple[str, ...] = (),
                extra: tuple[str, ...] = ()) -> Pipeline:
    """M1 (cold start) or M1-H (with history): L2 logistic regression on natural splines (4 df) of the
    continuous features, linear edition median drift, one-hot categoricals and two interactions.
    History (M1-H, D30f): natural splines (same df) on the continuous history features after median
    imputation, with missing indicators for columns that have missing values in the training fold;
    number of earlier marathons linear, capped at the fold's 99th percentile; previous walls one-hot
    with an explicit 'missing' level."""
    cols = m1_columns(history, no_age_race, drop, extra)
    cat = [c for c in M1_CAT if c in cols]
    spline, linear = _m1_parts(tuple(drop), tuple(extra))
    drift_temp, female_t20 = "temp_c" not in drop, "sex" not in drop
    if drift_temp and female_t20:                       # main models: unchanged pipeline
        inter = (FunctionTransformer(_interactions), ["drift_15_20_vs_5_10", "temp_c", "sex", "t20_s"])
    else:                                               # robustness (D35): an interaction goes with its variable
        inter = (FunctionTransformer(_interactions_sel, kw_args=dict(drift_temp=drift_temp, female_t20=female_t20)),
                 [c for c in ["drift_15_20_vs_5_10", "temp_c", "sex", "t20_s"]
                  if c in ["drift_15_20_vs_5_10", "t20_s"] or c not in drop])
    blocks = [("spline", Pipeline([("ns", NaturalSpline(df)), ("scale", StandardScaler())]), spline)]
    if linear:
        blocks.append(("linear", StandardScaler(), linear))
    blocks += [
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), cat),
        ("inter", Pipeline([("prod", inter[0]), ("scale", StandardScaler())]), inter[1]),
    ]
    if history:
        blocks += [
            ("hist_spline", Pipeline([("impute", SimpleImputer(strategy="median")), ("ns", NaturalSpline(df)),
                                      ("scale", StandardScaler())]), HIST_SPLINE),
            ("hist_missing", MissingIndicator(features="missing-only", error_on_new=False), HIST_SPLINE),
            ("hist_count", Pipeline([("impute", SimpleImputer(strategy="median")), ("cap", QuantileCap(0.99)),
                                     ("scale", StandardScaler())]), HIST_COUNT),
            ("hist_cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                                   ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
             HIST_CAT),
        ]
    return Pipeline([("prep", ColumnTransformer(blocks)),
                     ("clf", LogisticRegression(C=C, max_iter=max_iter, random_state=seed))])


def m1_input(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Input of M1: categoricals as plain strings (object), missing as None."""
    FT.check_columns(cols)
    x = frame[cols].copy()
    for c in cols:
        if FT.registry()[c].kind == "cat":
            x[c] = x[c].astype(object).where(x[c].notna(), None)
    return x


# ---------------------------------------------------------------- LightGBM


def lgb_columns(history: bool = False, no_age_race: bool = False, drop: tuple[str, ...] = (),
                extra: tuple[str, ...] = ()) -> list[str]:
    cols = FT.history_names() if history else FT.cold_start_names()
    drop = tuple(drop) + (NO_AGE_RACE if no_age_race else ())
    cols = [c for c in cols if c not in drop] + [c for c in extra if c not in cols]
    FT.check_columns(cols)
    return cols


def lgb_matrix(frame: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, list[int]]:
    """float32 matrix; categoricals as integer codes (missing -> NaN). Returns (X, categorical indices)."""
    FT.check_columns(cols)
    reg = FT.registry()
    X = np.empty((len(frame), len(cols)), dtype="float32")
    cat_idx = []
    for j, c in enumerate(cols):
        s = frame[c]
        if reg[c].kind == "cat":
            if not isinstance(s.dtype, pd.CategoricalDtype):
                raise TypeError(f"{c}: expected a categorical with training categories (wall.matrices)")
            codes = s.cat.codes.to_numpy().astype("float32")
            codes[codes < 0] = np.nan
            X[:, j] = codes
            cat_idx.append(j)
        else:
            X[:, j] = s.to_numpy(dtype="float32", na_value=np.nan)
    return X, cat_idx


def random_configs(space: dict[str, list], n: int, seed: int) -> list[dict]:
    """Random search (plan v1 §5): n distinct configurations drawn from the grid, fixed seed."""
    keys = sorted(space)
    grid = [dict(zip(keys, v)) for v in itertools.product(*(space[k] for k in keys))]
    idx = np.random.default_rng(seed).choice(len(grid), size=n, replace=False)
    return [grid[i] for i in idx]


def lgb_params(run_cfg: dict, config: dict, objective: str = "binary", **extra) -> dict:
    g = run_cfg["lightgbm"]
    p = dict(objective=objective, learning_rate=g["learning_rate"], num_threads=run_cfg["compute"]["num_threads"],
             seed=run_cfg["seed"], deterministic=g["deterministic"], force_col_wise=g["force_col_wise"],
             verbosity=-1, num_leaves=config["num_leaves"], min_child_samples=config["min_child_samples"],
             feature_fraction=config["feature_fraction"], lambda_l2=config["lambda_l2"])
    if objective == "binary":
        p["metric"] = "binary_logloss"
    p.update(extra)
    return p


def lgb_dataset_params(run_cfg: dict) -> dict:
    d = run_cfg["lightgbm"]["dataset"]
    return dict(max_bin=d["max_bin"], feature_pre_filter=d["feature_pre_filter"], verbosity=-1,
                seed=run_cfg["seed"], num_threads=run_cfg["compute"]["num_threads"])
