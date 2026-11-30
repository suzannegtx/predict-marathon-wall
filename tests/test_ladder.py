"""Natural splines, M1 pipeline, LightGBM helpers and the leakage harness on model inputs."""
import numpy as np
import pandas as pd
import pytest

from wall import features as FT
from wall import ladder as LD
from wall.splines import NaturalSpline, ns_basis


def test_natural_spline_is_linear_beyond_outer_knots():
    knots = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    x = np.linspace(5, 10, 6)
    b = ns_basis(x, knots)
    assert b.shape == (6, 4)
    assert np.allclose(np.diff(b, n=2, axis=0), 0, atol=1e-9)     # second differences vanish
    x_in = np.linspace(0.5, 3.5, 7)
    assert not np.allclose(np.diff(ns_basis(x_in, knots), n=2, axis=0), 0)


def test_spline_has_df_columns_per_feature():
    X = np.random.default_rng(0).normal(size=(500, 2))
    t = NaturalSpline(4).fit(X)
    assert t.transform(X).shape == (500, 8)
    assert len(t.get_feature_names_out(["a", "b"])) == 8


def frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    d = {c: rng.normal(300, 30, n).astype("float32") for c in LD.M1_SPLINE + LD.M1_LINEAR + LD.HIST_NUM}
    d["sex"] = pd.Categorical(rng.choice(["F", "M"], n), categories=["F", "M"])
    d["age_band_common"] = pd.Categorical(rng.choice(["18-34", "35-44"], n), categories=["18-34", "35-44"])
    d["race"] = pd.Categorical(rng.choice(["A", "B", "C"], n), categories=["A", "B", "C"])
    for c in LD.HIST_CAT:
        d[c] = pd.Categorical(rng.choice(["True", "False", None], n), categories=["False", "True"])
    d["hist_best_finish_s"][:50] = np.nan
    return pd.DataFrame(d), (rng.random(n) < 0.3).astype(int)


@pytest.mark.parametrize("history", [False, True])
def test_m1_pipeline_fits_and_predicts(history):
    f, y = frame()
    cols = LD.m1_columns(history)
    m = LD.m1_pipeline(1.0, history=history).fit(LD.m1_input(f, cols), y)
    p = m.predict_proba(LD.m1_input(f, cols))[:, 1]
    assert p.shape == (len(f),) and np.all((p > 0) & (p < 1))


def test_m1_without_age_and_race():
    cols = LD.m1_columns(no_age_race=True)
    assert "race" not in cols and "age_band_common" not in cols


def test_model_inputs_reject_a_leak():
    f, _ = frame()
    f["finish_s"] = 1.0
    with pytest.raises(FT.LeakageError):
        LD.m1_input(f, LD.m1_columns() + ["finish_s"])
    with pytest.raises(FT.LeakageError):
        LD.lgb_matrix(f, ["pace_0_5", "finish_s"])
    with pytest.raises(FT.LeakageError):
        LD.lgb_matrix(f.assign(year=2019), ["pace_0_5", "year"])     # D28: year is not a feature


def test_lgb_matrix_codes_categoricals():
    f, _ = frame()
    f.loc[:3, "race"] = None
    X, cat = LD.lgb_matrix(f, ["pace_0_5", "race"])
    assert X.dtype == np.float32 and cat == [1]
    assert np.isnan(X[:4, 1]).all() and set(np.unique(X[4:, 1])) <= {0.0, 1.0, 2.0}


def test_random_configs_fixed_and_distinct():
    space = {"num_leaves": [31, 63, 127], "min_child_samples": [100, 500, 2000],
             "feature_fraction": [0.7, 0.85, 1.0], "lambda_l2": [0, 1, 10]}
    a, b = LD.random_configs(space, 20, 20261129), LD.random_configs(space, 20, 20261129)
    assert a == b and len({tuple(sorted(c.items())) for c in a}) == 20
