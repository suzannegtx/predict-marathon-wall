"""Vendored from Project 01, commit 48226a2, tests/test_kpis.py. Assertions unchanged;
imports and data paths adapted to Project 06 (marked P06 I/O)."""
import numpy as np
import pandas as pd
import pytest

from wall.p01 import kpis  # P06 I/O


def _runner(paces, sex="M", ok=True, ratio_ok=True, r20_ok=True):
    """Row from eight 5 km segment paces (s/km) + a final 2.195 km at the last pace."""
    t = np.cumsum([p * 5 for p in paces])
    fin = t[-1] + paces[-1] * 2.195
    half = t[3] + 1.0975 / 5 * (t[4] - t[3])
    return {**{f"split_{k}km_s": v for k, v in zip(kpis.SEG_KM, t)}, "finish_s": fin, "half_s": half,
            "sex": sex, "pace_ok_full": ok, "pace_ok_half": ratio_ok,
            "pace_ok_r20": r20_ok}


def test_suppress_small_and_finishers():
    df = pd.DataFrame([_runner([300] * 8, "M")] * 12 + [_runner([300] * 8, "F")] * 3 + [_runner([300] * 8, None)])
    f = kpis.finishers_by_sex(df, min_n=10)
    assert f["M"] == 12 and pd.isna(f["F"]) and pd.isna(f["other/unknown"]) and f["total"] == 16


def test_percentiles_within_sex():
    df = pd.DataFrame({"sex": ["M"] * 100 + ["F"] * 100,
                       "finish_s": list(range(10000, 10100)) + list(range(20000, 20100))})
    p = kpis.finish_percentiles(df, (10, 50))
    assert p.loc["M", "P10"] == pytest.approx(10009.9) and p.loc["F", "P50"] == pytest.approx(20049.5)


def test_pacing_ratio_even_and_positive():
    even = _runner([300] * 8)
    slow = _runner([300] * 4 + [360] * 4)
    r = kpis.pacing_ratio(pd.DataFrame([even, slow, {**even, "pace_ok_half": False}]))
    assert len(r) == 2
    assert r.iloc[0] == pytest.approx(1.0, abs=1e-9)
    assert r.iloc[1] > 1.1


def test_sustained_slowdown_rules():
    df = pd.DataFrame([
        _runner([300] * 8),                                  # even
        _runner([300] * 4 + [300, 380, 300, 300]),           # one 5 km segment at 1.27x -> yes
        _runner([300] * 4 + [300, 370, 300, 300]),           # 1.23x -> no
        _runner([200] + [300] * 3 + [300, 380, 300, 300]),   # fast first 5 km ignored in baseline
        _runner([300] * 4 + [300, 380, 300, 300], ok=False),  # not pacing-usable -> excluded
    ])
    s = kpis.sustained_slowdown(df, 1.25, 5)
    assert s.tolist() == [False, True, False, True]
    assert kpis.sustained_slowdown(df, 1.25, 10).tolist() == [False, False, False, False]


def test_pacing_cv_zero_for_even_pace():
    cv = kpis.pacing_cv(pd.DataFrame([_runner([300] * 8), _runner([280, 320] * 4)]))
    assert cv.iloc[0] == pytest.approx(0.0) and cv.iloc[1] == pytest.approx(20 / 300)


def test_bunching_detects_planted_excess_and_not_smooth():
    rng = np.random.default_rng(1)
    smooth = rng.normal(240, 40, 300000) * 60
    res0, _ = kpis.bunching(pd.Series(smooth), [180, 210, 240], n_boot=50)
    assert res0.relative_excess.abs().max() < 0.05
    # plant 5000 extra finishers in [3:58, 4:00)
    extra = rng.uniform(238, 240, 5000) * 60
    res1, hist = kpis.bunching(pd.Series(np.concatenate([smooth, extra])), [180, 210, 240], n_boot=50)
    r = res1.set_index("target_min")
    assert r.loc[240, "excess"] == pytest.approx(5000, rel=0.15)
    assert r.loc[240, "rel_ci_low"] > 0
    assert abs(r.loc[210, "relative_excess"]) < 0.05
    assert hist["excluded"].sum() == 3 * 4      # [T-2, T+2) for each of 3 targets


def test_r20_definition():
    even = _runner([300] * 8)
    slow = _runner([300] * 4 + [360] * 4)   # 20 km at 5:00/km, then 6:00/km to the finish
    r = kpis.r20(pd.DataFrame([even, slow, {**even, "pace_ok_r20": False}]))
    assert len(r) == 2
    assert r.iloc[0] == pytest.approx(1.0)
    assert r.iloc[1] == pytest.approx(1.2)
    # formula check on raw numbers
    one = pd.DataFrame([{"split_20km_s": 6000.0, "finish_s": 6000.0 + 22.195 * 330, "pace_ok_r20": True}])
    assert kpis.r20(one).iloc[0] == pytest.approx(330 / 300)
