"""Aggregated feasibility tables: periods, small-cell suppression, D13-safe outputs."""
import pandas as pd

from wall import feasibility as fz
from wall.data import load_rules

CFG = load_rules({"pace_notes": {"core_dir": "", "person_ids_dir": ""}})
SPLITS = {"temporal": {"train_max_year": 2019, "validation_years": [2021, 2022],
                       "test_years": [2023, 2024, 2025, 2026]}}


def test_period():
    y = pd.Series([2005, 2019, 2020, 2021, 2023, 2026])
    assert fz.period(y, SPLITS).tolist() == ["train", "train", "unassigned", "validation", "test", "test"]


def test_suppress_small_cells():
    df = pd.DataFrame({"n": [0, 3, 10, 50]})
    assert fz.suppress(df, ["n"])["n"].tolist()[0] == 0
    assert pd.isna(fz.suppress(df, ["n"])["n"].iloc[1])
    assert fz.suppress(df, ["n"])["n"].tolist()[2:] == [10, 50]


def test_sample_counts_has_no_year_column_and_counts_pacing_rows_of_passing_editions():
    kept = pd.DataFrame({"race": "A", "year": [2015] * 20 + [2016] * 20,
                         "pace_ok_full": [True] * 20 + [True] * 10 + [False] * 10})
    c = fz.sample_counts(kept, CFG, SPLITS)
    assert "year" not in c.columns
    r = c.iloc[0]
    assert (r.editions, r.rows, r.pacing_editions, r.pacing_rows) == (2, 40, 1, 20)
    f = fz.failing_editions(kept, CFG)
    assert f[["race", "year"]].values.tolist() == [["A", 2016]] and set(f.columns) == {"race", "year", "rule"}


def test_f12_pooled_counts_editions_and_flags():
    sel = pd.DataFrame({"comparison": ["a"] * 3 + ["b"] * 2,
                        "median_gap_min": [-6.0, 0.5, float("nan"), 1.0, 2.0],
                        "ks_stat": [0.3, 0.01, float("nan"), 0.02, 0.03]})
    out = fz.f12_pooled(sel).set_index("comparison")
    assert out.loc["a", "editions"] == 3 and out.loc["a", "editions_reported"] == 2
    assert out.loc["a", "editions_abs_gap_gt_5min"] == 1 and out.loc["b", "editions_abs_gap_gt_5min"] == 0
