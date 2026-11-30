"""F8 split counts, LORO viability and F9 strictly-earlier history counts on toy data."""
import pandas as pd

from wall import f8f10


def test_n_earlier_counts_strictly_earlier_editions_only():
    uni = pd.DataFrame({"person_id": ["a", "a", "a", "b"],
                        "race_date": ["2010-04-01", "2012-04-01", "2014-04-01", "2012-04-01"]})
    uni["year"] = pd.to_datetime(uni["race_date"]).dt.year
    rows = pd.DataFrame({"person_id": ["a", "a", "b", "c", "a"],
                         "race_date": ["2012-04-01", "2015-01-01", "2012-04-01", "2012-04-01", "2014-04-01"],
                         "link_main": [True, True, True, True, False]})
    rows["year"] = pd.to_datetime(rows["race_date"]).dt.year
    assert f8f10.n_earlier(rows, uni).tolist() == [1, 3, 0, 0, 0]   # same date not earlier; unlinked -> 0


def test_n_earlier_missing_dates_count_only_strictly_earlier_years():
    uni = pd.DataFrame({"person_id": ["a", "a", "a"], "race_date": ["2011-03-01", None, "2012-10-01"],
                        "year": [2011, 2012, 2012]})
    rows = pd.DataFrame({"person_id": ["a", "a"], "race_date": [None, "2013-04-01"], "year": [2012, 2013],
                         "link_main": True})
    # row 1 (2012, no date): only 2011 counts; row 2 (2013): all three
    assert f8f10.n_earlier(rows, uni).tolist() == [1, 3]


def toy():
    return pd.DataFrame({"race": ["A"] * 200 + ["B"] * 20, "year": [2010] * 100 + [2011] * 100 + [2023] * 20,
                         "period": ["train"] * 200 + ["test"] * 20, "source_db": "x", "id": range(220),
                         "sex": "F",
                         "wall_smyth30": [True] * 120 + [False] * 80 + [True] * 5 + [False] * 15,
                         "wall_v2": [True] * 30 + [False] * 170 + [False] * 20})


def test_split_counts_and_small_cells():
    t = f8f10.split_counts(toy()).set_index(["period", "race"])
    a = t.loc[("train", "A")]
    assert a.editions == 2 and a.runners == 200 and a.wall_smyth30_positives == 120 and a.wall_v2_prevalence == 0.15
    b = t.loc[("test", "B")]
    assert pd.isna(b.wall_smyth30_positives) and pd.isna(b.wall_smyth30_prevalence)
    assert b.wall_v2_positives == 0


def test_loro_viability_threshold():
    v = f8f10.loro_viability(toy(), 100).set_index("race")
    assert v.loc["A", "wall_smyth30_train_viable"] and not v.loc["A", "wall_v2_train_viable"]
    assert v.loc["B", "wall_smyth30_all_positives"] == 5
