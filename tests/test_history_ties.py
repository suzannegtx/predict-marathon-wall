"""Same-date ties in the history features (second review I-5): stable option and diagnostic helpers."""
import pandas as pd

from wall import features as FT
from wall import history_ties as HT


def universe(order):
    u = pd.DataFrame(dict(source_db="a", id=[1, 2, 3], person_id="p", race_date=["2015-04-01", "2016-04-10",
                                                                                 "2016-04-10"],
                          year=[2015, 2016, 2016], finish_s=[14000.0, 13000.0, 15000.0]))
    return u.iloc[order].reset_index(drop=True)


def rows():
    return pd.DataFrame(dict(person_id=["p"], link_main=[True], race_date=["2017-05-01"], year=[2017],
                             split_5km_s=[1500.0], split_20km_s=[6000.0]))


def test_stable_history_does_not_depend_on_row_order():
    a = FT.history_features(rows(), universe([0, 1, 2]), stable=True)
    b = FT.history_features(rows(), universe([2, 0, 1]), stable=True)
    pd.testing.assert_frame_equal(a, b)
    assert a["hist_n_earlier"].iloc[0] == 3 and a["hist_prev_finish_s"].iloc[0] == 15000.0   # last key on that date


def test_default_history_unchanged_without_ties():
    u = universe([0, 1, 2]).iloc[:2]
    pd.testing.assert_frame_equal(FT.history_features(rows(), u), FT.history_features(rows(), u, stable=True))


def test_differences_and_suppression():
    keys = dict(source_db="a", id=range(12))
    a = pd.DataFrame({**keys, "x": [1.0] * 12, "c": ["u"] * 12})
    b = a.copy()
    b.loc[:10, "x"] = 2.0            # 11 changed
    b.loc[0, "c"] = "v"              # 1 changed
    d = HT.differences(a, b, ["x", "c"]).set_index("feature")
    assert d.loc["x", "runners_changed"] == 11 and d.loc["any history feature", "runners_changed"] == 11
    s = HT.suppress(d.reset_index()).set_index("feature")
    assert s.loc["c", "suppressed"] and pd.isna(s.loc["c", "runners_changed"]) and s.loc["x", "runners_changed"] == 11
