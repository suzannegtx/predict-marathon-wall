"""Leakage harness (protocol §7, F11): feature registry, deliberate leak, post-20 km invariance,
strictly-earlier history (D26), feasibility split guard (D21)."""
import numpy as np
import pandas as pd
import pytest

from wall import features as FT
from wall.models import as_input, smoke_logistic
from wall.splits import SplitGuardError, assert_training_only, edition_id, group_kfold
from test_segments import runner


def test_every_registered_feature_is_known_by_20km():
    assert all(f.available_at_km <= 20 for f in FT.REGISTRY)
    FT.check_registry()


def test_registry_rejects_a_late_feature():
    late = FT.REGISTRY + (FT.Feature("pace_20_25", "pacing", 25, "num"),)
    with pytest.raises(FT.LeakageError):
        FT.check_registry(late)


def test_deliberate_leak_finish_time_is_caught():
    cols = FT.cold_start_names() + ["finish_s"]
    with pytest.raises(FT.LeakageError):
        FT.check_columns(cols)
    with pytest.raises(FT.LeakageError):
        smoke_logistic(cols)
    df = pd.DataFrame({c: [1.0] for c in cols})
    with pytest.raises(FT.LeakageError):
        as_input(df, cols)


def test_unregistered_column_is_rejected():
    with pytest.raises(FT.LeakageError):
        FT.check_columns(["pace_0_5", "mystery"])


def field(n=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = [runner([300 * f] * 4 + list(300 * f * rng.uniform(1.0, 1.6, 5))) for f in rng.uniform(0.8, 1.4, n)]
    df = pd.DataFrame(rows)
    df["race"], df["year"] = "A", 2015
    df["sex"] = np.where(np.arange(n) % 2, "M", "F")
    df["age_band_race"], df["age_band_common"], df["covid_era"], df["temp_c"] = "35-39", "35-39", False, 12.0
    return df


def test_cold_start_features_ignore_everything_after_20km():
    a = field()
    b = a.copy()
    for c in ["split_25km_s", "split_30km_s", "split_35km_s", "split_40km_s", "finish_s"]:
        b[c] = b[c] * 1.5 + 999
    fa, fb = FT.build_cold_start(a), FT.build_cold_start(b)
    pd.testing.assert_frame_equal(fa, fb)
    assert list(fa.columns) == FT.cold_start_names()


def test_cold_start_values():
    f = FT.build_cold_start(field()).iloc[0]
    assert f["drift_15_20_vs_5_10"] == pytest.approx(1.0)
    assert f["cv_pace_0_20"] == pytest.approx(0.0)
    assert 0 < f["t20_pct_rank_edition_sex"] <= 1


def test_history_uses_strictly_earlier_races_only():
    uni = pd.DataFrame({"person_id": ["a"] * 4, "year": [2010, 2012, 2014, 2016],
                        "race_date": ["2010-04-01", "2012-04-01", "2014-04-01", "2016-04-01"],
                        "finish_s": [14000.0, 13000.0, 15000.0, 12000.0],
                        "wall_smyth30": [False, True, False, True]})
    rows = pd.DataFrame({"person_id": ["a"], "year": [2014], "race_date": ["2014-04-01"], "link_main": [True],
                         "split_5km_s": [1500.0], "split_20km_s": [6000.0]})
    h = FT.history_features(rows, uni).iloc[0]
    # the 2014 race itself and the 2016 race are excluded
    assert h["hist_n_earlier"] == 2 and h["hist_best_finish_s"] == 13000 and h["hist_prev_finish_s"] == 13000
    assert h["hist_prev_wall_smyth30"] == "True"
    assert h["hist_years_since_last"] == pytest.approx(2.0, abs=0.01)
    assert h["hist_over_ambition"] == pytest.approx(300 / (13000 / 42.195))


def test_history_missing_date_counts_only_strictly_earlier_years():
    uni = pd.DataFrame({"person_id": ["a"] * 3, "year": [2013, 2014, 2014],
                        "race_date": ["2013-10-01", None, "2014-03-01"], "finish_s": [1.0, 2.0, 3.0]})
    rows = pd.DataFrame({"person_id": ["a", "a"], "year": [2014, 2014], "race_date": [None, "2014-11-01"],
                         "link_main": [True, True]})
    h = FT.history_features(rows, uni)
    assert h["hist_n_earlier"].tolist() == [1, 2]     # undated 2014 race never counts within 2014


def test_unlinked_rows_get_no_history():
    uni = pd.DataFrame({"person_id": ["a"], "year": [2010], "race_date": ["2010-04-01"], "finish_s": [1.0]})
    rows = pd.DataFrame({"person_id": ["a"], "year": [2014], "race_date": ["2014-04-01"], "link_main": [False]})
    h = FT.history_features(rows, uni).iloc[0]
    assert h["hist_n_earlier"] == 0 and pd.isna(h["hist_best_finish_s"])


def test_split_guard_and_group_kfold_by_edition():
    df = pd.DataFrame({"race": ["A", "A", "B", "B", "C", "C"] * 2, "year": [2015, 2016] * 6})
    assert_training_only(df)
    with pytest.raises(SplitGuardError):
        assert_training_only(pd.concat([df, pd.DataFrame({"race": ["A"], "year": [2021]})]))
    ed = edition_id(df).to_numpy()
    for tr, va in group_kfold(df, 3):
        assert not set(ed[tr]) & set(ed[va])


def test_d28_excluded_features_never_enter_a_model():
    banned = {"year", "covid_era", "age_band_race"}
    assert not banned & set(FT.cold_start_names()) and not banned & set(FT.history_names())
    for c in banned:
        assert not FT.registry()[c].model_feature           # kept in the registry, flagged
        with pytest.raises(FT.LeakageError):
            FT.check_columns(FT.cold_start_names() + [c])
        with pytest.raises(FT.LeakageError):
            smoke_logistic(FT.cold_start_names() + [c])
    assert not banned & set(FT.build_cold_start(field()).columns)


def test_goal_gap_minutes_nearest_target_clipped():
    # projected finish = t20 x 42.195 / 20
    def t20(finish_h):
        return pd.Series([finish_h * 3600 * 20 / 42.195])
    assert FT.goal_gap_min(t20(3.0)).iloc[0] == pytest.approx(0.0)
    assert FT.goal_gap_min(t20(3 + 10 / 60)).iloc[0] == pytest.approx(10.0)      # 3:10 -> +10 vs 3:00
    assert FT.goal_gap_min(t20(3 + 20 / 60)).iloc[0] == pytest.approx(-10.0)     # 3:20 -> -10 vs 3:30
    assert FT.goal_gap_min(t20(6.5)).iloc[0] == pytest.approx(15.0)              # 6:30: nearest 6:00, +30 -> clipped
    assert FT.goal_gap_min(t20(2.0)).iloc[0] == pytest.approx(-15.0)             # 2:00: nearest 2:30, -30 -> clipped
    assert FT.GOAL_TARGETS_S.max() == 6 * 3600 and FT.GOAL_TARGETS_S.min() == 2.5 * 3600
