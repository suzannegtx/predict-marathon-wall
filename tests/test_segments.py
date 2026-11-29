"""Segment paces, base pace and relative slowdown (protocol §4.1) on hand-built runners."""
import numpy as np
import pandas as pd
import pytest

from wall.segments import base_pace, relative_slowdown, segment_paces, segments

KM = [5, 10, 15, 20, 25, 30, 35, 40]


def runner(paces):
    """Row of cumulative split times from 9 segment paces (s/km): 8 x 5 km + 2.195 km."""
    lengths = [5] * 8 + [2.195]
    t = np.cumsum(np.array(paces, dtype=float) * lengths)
    return {**{f"split_{k}km_s": t[i] for i, k in enumerate(KM)}, "finish_s": t[-1]}


def test_segments_geometry():
    s = segments()
    assert s[0] == (0.0, 5.0) and s[-1] == (40.0, 42.195) and len(s) == 9


def test_even_pacer():
    df = pd.DataFrame([runner([300] * 9)])
    assert np.allclose(segment_paces(df).to_numpy(), 300)
    assert base_pace(df).iloc[0] == pytest.approx(300)
    assert np.allclose(relative_slowdown(df).to_numpy(), 0)


def test_base_pace_excludes_first_5km():
    df = pd.DataFrame([runner([400, 300, 300, 300, 300, 300, 300, 300, 300])])
    assert base_pace(df).iloc[0] == pytest.approx(300)
    s = relative_slowdown(df)
    assert s["s_0_5"].iloc[0] == pytest.approx(1 / 3)
    assert s["s_40_F"].iloc[0] == pytest.approx(0)
