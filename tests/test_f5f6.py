"""F5 mixture threshold, wall_v2 criterion decomposition and F6 helpers on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from wall import f5f6
from wall import labels as L
from wall.config import load_labels
from test_labels_all import ONE_GROUP, field

B = 300.0


def test_mixture_threshold_between_two_clear_modes():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(0.0, 0.05, 8000), rng.normal(0.3, 0.05, 2000)])
    fit = f5f6.fit_mixture(pd.Series(np.expm1(x)), load_labels())
    assert fit["flag"] == ""
    assert 0.1 < fit["m_star"] < 0.25
    assert fit["delta"] == pytest.approx(np.expm1(fit["m_star"]))
    assert fit["gamma"] == pytest.approx(0.5 * fit["delta"])
    assert fit["weight_high"] == pytest.approx(0.2, abs=0.02)
    pi = f5f6.soft_label(pd.Series(np.expm1([0.0, 0.3])), fit)
    assert pi.iloc[0] < 0.05 and pi.iloc[1] > 0.95


def test_wall_v2_steps_are_nested_and_step3_equals_wall_v2():
    runners = [[B] * 9, [B] * 4 + [315, 330, 345, 360, 375], [B] * 6 + [420, 420, 420],
               [B] * 6 + [420, 420, B]]
    df = pd.concat([field(r) for r in runners], ignore_index=True)
    df["year"] = np.repeat(range(len(runners)), 10)
    g, _ = L.peer_groups(df, ONE_GROUP)
    d = L.excess_slowdown(L.peer_relative(df, g, ONE_GROUP), ONE_GROUP)
    st = L.wall_v2_steps(d, 0.1, 0.1, ONE_GROUP)
    w = L.wall_v2(d, 0.1, 0.1, ONE_GROUP)["wall_v2"]
    assert (st["step3_abrupt"] == w).all()
    assert (st["step2_no_recovery"] <= st["step1_magnitude"]).all()
    assert (st["step3_abrupt"] <= st["step2_no_recovery"]).all()
    first = st.iloc[[0, 10, 20, 30]]
    assert first["step1_magnitude"].tolist() == [False, True, True, True]
    assert first["step2_no_recovery"].tolist() == [False, True, True, False]   # recovery at finish
    assert first["step3_abrupt"].tolist() == [False, False, True, False]       # fade has no jump


def test_repeatability_odds_ratio():
    # 12 persons x 2 consecutive editions; pairs (current, next):
    # (1,1) x3, (1,0) x2, (0,1) x2, (0,0) x5 -> OR = 3*5 / (2*2) = 3.75
    vals = [1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0]
    t = pd.DataFrame({"person_id": [p for p in "abcdefghijkl" for _ in range(2)],
                      "race_date": list(range(24)), "year": list(range(24)), "link_main": True})
    for lab in f5f6.F6_LABELS:
        t[lab] = pd.array(vals, dtype="boolean")
    r = f5f6.v4_repeatability(t).iloc[0]
    assert r["pairs"] == 12 and r["odds_ratio"] == pytest.approx(3.75)
    assert r["p_next_given_wall"] == pytest.approx(3 / 5)
