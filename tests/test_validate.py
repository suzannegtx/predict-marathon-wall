"""Validation helpers: Platt scaling, top-10 % thresholds, aggregated curves, LORO dispersion."""
import numpy as np
import pandas as pd

from wall import evaluate as EV
from wall import validate as VA


def miscalibrated(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(-1, 1.2, n)
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))
    p_bad = 1 / (1 + np.exp(-(0.5 + 2.0 * z)))      # over-confident and shifted
    return y, p_bad, z


def test_platt_recovers_inverse_map():
    y, p, _ = miscalibrated()
    par = VA.platt_fit(y, p)
    # true map: z = (logit(p) - 0.5) / 2  ->  b = 0.5, a = -0.25
    assert abs(par["b"] - 0.5) < 0.05 and abs(par["a"] + 0.25) < 0.08
    c = EV.calibration(y, VA.platt_apply(p, **par))
    assert abs(c["calibration_slope"] - 1) < 1e-4 and abs(c["calibration_intercept"]) < 1e-4


def test_platt_is_monotone():
    p = np.linspace(0.01, 0.99, 50)
    q = VA.platt_apply(p, a=0.3, b=0.7)
    assert np.all(np.diff(q) > 0)


def test_platt_cross_edition_uses_other_editions():
    y, p, _ = miscalibrated(6000)
    ed = np.repeat(["a", "b", "c"], 2000)
    out = VA.platt_cross_edition(y, p, ed)
    m = ed == "a"
    par = VA.platt_fit(y[~m], p[~m])
    assert np.allclose(out[m], VA.platt_apply(p[m], **par))


def test_top_share_threshold_and_capture():
    p = np.arange(1000) / 1000
    y = (p >= 0.95).astype(int)
    thr = VA.top_share_threshold(p)
    c = VA.capture(y, p, thr)
    assert abs(c["flagged_share"] - 0.10) < 0.002
    assert c["walls_captured"] == 1.0 and abs(c["precision_flagged"] - 0.5) < 0.01


def test_calibration_bins_suppress_small():
    y, p, _ = miscalibrated(5000)
    t = VA.calibration_bins(y, p, n_bins=10)
    assert len(t) == 10 and t["n"].sum() == 5000
    t = VA.calibration_bins(y[:50], p[:50], n_bins=10)
    assert t["observed_rate"].isna().all()


def test_curve_points_ties_and_min_cell():
    p = np.r_[np.full(30, 0.9), np.linspace(0, 0.5, 970)]
    y = np.r_[np.ones(30), np.zeros(970)]
    c = VA.curve_points(y, p, n_points=50)
    assert (c["flagged"] >= VA.MIN_CELL).all()
    # the tie block of 30 runners is never split
    assert not ((c["flagged"] > 10) & (c["flagged"] < 30)).any()
    first = c.iloc[0]
    assert first["flagged"] == 30 and first["precision"] == 1.0 and first["recall"] == 1.0
    assert c["fpr"].is_monotonic_increasing and np.isclose(c["tpr"].iloc[-1], 1.0)


def test_log_oe_dispersion():
    loro = pd.DataFrame({"model": "M1", "label": "w", "held_out_race": list("abc"),
                         "observed_expected": [1.0, np.e, 1 / np.e], "calibration_acceptable": [True, False, False]})
    d = VA.log_oe_dispersion(loro).iloc[0]
    assert d["races"] == 3 and np.isclose(d["sd_log_oe"], 1.0) and d["acceptable_races"] == 1


def test_report_md_table():
    from wall.validation_report import md_table
    df = pd.DataFrame({"model": ["M1"], "n": [279117], "pr_auc": [0.55451], "slope": [np.nan], "alarm": [False]})
    s = md_table(df).splitlines()
    assert s[0] == "| model | n | pr_auc | slope | alarm |"
    assert s[2] == "| M1 | 279,117 | 0.555 | — | no |"
