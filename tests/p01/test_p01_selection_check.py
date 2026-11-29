"""Vendored from Project 01, commit 48226a2, tests/test_selection_check.py. Assertions unchanged;
imports and data paths adapted to Project 06 (marked P06 I/O)."""
import numpy as np
import pandas as pd
import pytest

from wall.p01 import selection_check as sc  # P06 I/O


def _edition(n=200, year=2019, shift_unusable=0.0):
    rng = np.random.default_rng(0)
    t = rng.normal(4 * 3600, 1800, n)
    usable = np.arange(n) % 4 != 0
    t = np.where(usable, t, t + shift_unusable)
    return pd.DataFrame({"race": "Berlin", "year": year, "finish_s": t,
                         "sex": np.where(np.arange(n) % 50 == 0, None, "M"),
                         "in_strict_sample": usable, "pace_ok_r20": usable, "pace_ok_full": usable,
                         "link_main": np.arange(n) % 2 == 0})


def test_selection_detects_shift_and_suppresses_small_groups():
    sel = sc.selection_table(_edition(shift_unusable=1200.0), min_n=10).set_index("comparison")
    assert sel.loc["r20_usable_vs_not", "median_gap_min"] < -15     # usable rows faster by ~20 min
    assert sel.loc["r20_usable_vs_not", "ks_stat"] > 0.3
    assert np.isnan(sel.loc["sex_missing_vs_present", "median_gap_min"])   # only 4 sex-missing rows


def test_compare_no_shift_small_gap():
    sel = sc.selection_table(_edition(n=4000), min_n=10).set_index("comparison")
    assert abs(sel.loc["full_usable_vs_not", "median_gap_min"]) < 3


def test_linkage_by_decile_within_edition():
    d = pd.concat([_edition(year=2019), _edition(year=2020)])
    lk = sc.linkage_by_decile(d)
    assert set(lk.decile) == set(range(1, 11))
    assert lk.groupby("year").size().tolist() == [10, 10]
    assert lk.share_link_main.mean() == pytest.approx(0.5, abs=0.05)
