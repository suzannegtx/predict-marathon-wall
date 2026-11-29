"""Smyth (2021) reference wall (protocol §4.2) on hand-built runners, and parity with Project 01."""
import numpy as np
import pandas as pd

from wall.labels import smyth_labels, smyth_wall
from wall.p01.kpis import sustained_slowdown
from test_segments import runner


def frame(*paces):
    df = pd.DataFrame([runner(p) for p in paces])
    df["pace_ok_full"] = True
    return df


B = 300  # base pace s/km


def test_even_pacer_no_wall():
    lab = smyth_labels(frame([B] * 9)).iloc[0]
    assert not lab["wall_smyth30"] and not lab["wall_smyth20"]


def test_collapse_after_30():
    lab = smyth_labels(frame([B] * 6 + [1.4 * B] * 3)).iloc[0]
    assert lab["wall_smyth30"] and lab["wall_smyth20"]


def test_slowdown_20_25_only_counts_for_smyth20():
    lab = smyth_labels(frame([B] * 4 + [1.3 * B] + [B] * 4)).iloc[0]
    assert lab["wall_smyth20"] and not lab["wall_smyth30"]


def test_finish_stub_alone_is_too_short():
    lab = smyth_labels(frame([B] * 8 + [2 * B])).iloc[0]
    assert not lab["wall_smyth30"] and not lab["wall_smyth20"]


def test_exact_threshold_qualifies():
    # 35-40 at exactly 1.25 x base (whole seconds: 375 s/km)
    assert smyth_wall(frame([B] * 7 + [375, B]), 30).iloc[0]
    assert not smyth_wall(frame([B] * 7 + [374.8, B]), 30).iloc[0]


def test_cumulated_not_contiguous_for_10km():
    # 30-35 and 40-F slow, 35-40 not: 7.195 km cumulated -> wall at 5 km, not at 10 km
    df = frame([B] * 6 + [1.3 * B, B, 1.3 * B])
    assert smyth_wall(df, 30, min_km=5).iloc[0]
    assert not smyth_wall(df, 30, min_km=10).iloc[0]
    df = frame([B] * 4 + [1.3 * B, B, 1.3 * B, B, B])
    assert smyth_wall(df, 20, min_km=10).iloc[0]        # 20-25 + 30-35, not contiguous


def test_not_pacing_usable_is_na():
    df = frame([B] * 6 + [1.4 * B] * 3)
    df["pace_ok_full"] = False
    assert smyth_wall(df, 30).isna().all()


def test_parity_with_project01_sustained_slowdown_random():
    rng = np.random.default_rng(0)
    n = 5000
    paces = np.round(B * (1 + rng.choice([0, 0.1, 0.24, 0.25, 0.26, 0.5], size=(n, 9))) * 5) / 5
    df = pd.DataFrame([runner(p) for p in paces])
    df["pace_ok_full"] = rng.random(n) > 0.1
    ours = smyth_wall(df, 20)
    p01 = sustained_slowdown(df, 1.25, 5)
    assert ours.isna().sum() == (~df["pace_ok_full"]).sum()
    assert (ours.loc[p01.index].astype(bool) == p01).all()
