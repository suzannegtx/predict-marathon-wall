"""Helpers of the single test evaluation (D32)."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from wall import evaluate as EV
from wall import ladder as LD
from wall import test_eval as TE


def data(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.3, n)
    p = np.round(np.clip(0.3 + 0.2 * (y - 0.3) + rng.normal(0, 0.15, n), 0, 1), 2)   # with ties
    ed = rng.integers(0, 12, n)
    return y, p, ed


def test_bootstrap_counts_deterministic_and_complete():
    a = TE.bootstrap_counts(25, 50, 20261129)
    b = TE.bootstrap_counts(25, 50, 20261129)
    assert np.array_equal(a, b) and a.shape == (50, 25) and (a.sum(axis=1) == 25).all()


def test_weighted_scores_equal_sklearn_on_replicated_rows():
    y, p, ed = data()
    counts = TE.bootstrap_counts(12, 1, 3)[0]
    w = counts[ed]
    pr, roc = TE.weighted_scores(y, p, w)
    rep = np.repeat(np.arange(len(y)), w)
    assert np.isclose(pr, average_precision_score(y[rep], p[rep]), atol=1e-12)
    assert np.isclose(roc, roc_auc_score(y[rep], p[rep]), atol=1e-12)
    pr1, _ = TE.weighted_scores(y, p, np.ones(len(y)))
    assert pr1 == EV.pr_auc(y, p)                       # same function as validation (D32 a-prime)


def test_weighted_capture():
    y = np.array([1, 1, 0, 1])
    p = np.array([0.9, 0.2, 0.8, 0.7])
    assert TE.weighted_capture(y, p, 0.5, np.ones(4)) == pytest.approx(2 / 3)
    assert TE.weighted_capture(y, p, 0.5, np.array([1, 2, 1, 0])) == pytest.approx(1 / 3)


def test_top_share_capture():
    y = np.array([1, 0, 1, 0, 1, 0, 0, 0, 0, 1])
    p = np.arange(10, 0, -1) / 10                        # strictly decreasing
    ts = TE.TopShare(y, p, np.zeros(10, int), share=0.2)
    assert ts.capture() == pytest.approx(1 / 4)          # top 2 runners hold 1 of 4 walls
    ts = TE.TopShare(y, np.r_[0.9, 0.9, 0.9, 0.9, np.zeros(6)], np.zeros(10, int), share=0.2)
    assert ts.capture() == pytest.approx(0.5 * 2 / 4)    # tie block of 4 (2 walls), half of it flagged
    ed = np.r_[np.zeros(5, int), np.ones(5, int)]
    ts = TE.TopShare(y, p, ed, share=0.2)
    rep = np.r_[np.arange(5), np.arange(5), np.arange(5, 10)]   # edition 0 drawn twice
    ref = TE.TopShare(y[rep], p[rep], np.zeros(15, int), share=0.2).capture()
    assert ts.capture(np.array([2, 1])) == pytest.approx(ref)


def test_p_value_ci_holm():
    assert TE.p_value([0.1, 0.2, -0.1, 0.0]) == 1.0
    assert TE.p_value([0.1, 0.2, 0.3, -0.1]) == 0.5
    assert TE.p_value(np.ones(100)) == 0.0
    lo, hi = TE.percentile_ci(np.arange(1001))
    assert np.isclose(lo, 25) and np.isclose(hi, 975)
    adj = TE.holm([0.01, 0.04, 0.03, 0.2])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.2])


def test_net_benefit():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.6, 0.4, 0.1])
    nb = TE.net_benefit(y, p, [0.5]).iloc[0]
    assert nb.net_benefit == pytest.approx(1 / 4 - 1 / 4) and nb.treat_all == pytest.approx(0.5 - 0.5)


def test_exceedance_matches_reference():
    rng = np.random.default_rng(1)
    q = np.round(rng.normal(0.1, 0.1, (500, 4)), 2)
    q[:5, 1] = q[:5, 0]                               # ties
    taus = (0.5, 0.75, 0.9, 0.95)
    for s in (-0.5, 0.0, 0.05, 0.1, 0.25, 1.0, float(q[0, 0])):
        assert np.allclose(TE.exceedance(q, taus, s), EV.exceedance_probability(q, taus, s))


def test_drift_band_table():
    d = np.r_[np.full(50, 0.99), np.full(5, 1.2)]
    y = np.r_[np.zeros(40), np.ones(10), np.ones(5)]
    t = TE.drift_band_table(d, y).set_index("drift_band")
    assert t.loc["0.98-1.00", "wall_rate"] == pytest.approx(0.2)
    assert np.isnan(t.loc[">= 1.10", "runners"])


def frame(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({c: rng.normal(5, 1, n) for c in LD.M1_SPLINE + LD.M1_LINEAR})
    f["drift_15_20_vs_5_10"] = rng.normal(1.02, 0.04, n)
    f["sex"] = rng.choice(["F", "M"], n)
    f["age_band_common"] = rng.choice(["<40", "40-49", "50+"], n)
    f["race"] = rng.choice(["A", "B", "C"], n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(3 * (f["drift_15_20_vs_5_10"] - 1.02) / 0.04 - 1)))).astype(int)
    return f, y


def test_m1_contributions_sum_to_logit_and_blocks():
    f, y = frame()
    cols = LD.m1_columns()
    pipe = LD.m1_pipeline(1.0).fit(LD.m1_input(f, cols), y)
    X = LD.m1_input(f, cols)
    c = TE.m1_contributions(pipe, X)
    lp = pipe.decision_function(X)
    assert np.allclose(c.sum(axis=1), lp - lp.mean())
    b = TE.block_importance(c)
    assert set(b.index) == set(TE.BLOCKS) and b.idxmax() == "pacing"


def test_m1_ame_signs():
    f, y = frame()
    cols = LD.m1_columns()
    pipe = LD.m1_pipeline(1.0).fit(LD.m1_input(f, cols), y)
    a = TE.m1_ame(pipe, f[cols], cols)
    drift = a[a.feature == "drift_15_20_vs_5_10"]["ame"].iloc[0]
    assert drift > 0.05
    assert {"sex", "age_band_common", "race"} <= set(a.feature)


def test_top_overlap():
    p = np.arange(100, dtype=float)
    assert TE.top_overlap(p, p) == 1.0
    assert TE.top_overlap(p, -p) == 0.0
    q = p.copy(); q[99], q[0] = q[0], q[99]          # one runner swapped out of the top 10
    assert TE.top_overlap(p, q) == pytest.approx(0.9)


def test_edition_rates_and_loo():
    t = pd.DataFrame(dict(race=list("AABBCCDD"), year=[1] * 8, temp_c=[5, 5, 10, 10, 15, 15, 20, 20],
                          w=[0, 0, 0, 1, 1, 0, 1, 1]))
    eds = TE.edition_rates(t, ["w"])
    assert list(eds.w) == [0, 0.5, 0.5, 1.0] and list(eds.runners) == [2, 2, 2, 2]
    loo = TE.rho_leave_one_out(eds, "w")
    assert len(loo) == 5 and loo.left_out.iloc[0] == "none" and loo.spearman_rho.iloc[0] > 0.9


def test_course_replication():
    tr = pd.DataFrame(dict(label=["a", "a", "a"], race=["B", "B", "N"], segment=["1", "2", "3"], ratio=[1.3, np.nan, 0.7]))
    te = pd.DataFrame(dict(label=["a", "a", "a"], race=["B", "B", "N"], segment=["1", "2", "3"], ratio=[1.4, np.nan, 1.1]))
    r = TE.course_replication(te, tr)
    assert list(r.replicated) == ["yes", "not applicable", "no"]
