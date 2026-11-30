"""F3 aggregated tables: prevalence with small-cell suppression, provisional-delta flag."""
import pandas as pd

from wall import f3
from wall.config import load_labels


def test_prevalence_suppresses_small_cells_and_flags_provisional_labels():
    df = pd.DataFrame({"race": ["A"] * 100 + ["B"] * 5,
                       **{c: pd.array([True] * 30 + [False] * 70 + [True] * 5, dtype="boolean")
                          for c in f3.BINARY}})
    p = f3.prevalence(df, ["race"]).set_index(["race", "label"])
    assert p.loc[("A", "wall_smyth30"), "prevalence"] == 0.3
    assert pd.isna(p.loc[("B", "wall_smyth30"), "prevalence"]) and pd.isna(p.loc[("B", "wall_smyth30"), "n"])
    assert p.loc[("A", "wall_v2"), "provisional_delta"] and not p.loc[("A", "wall_smyth30"), "provisional_delta"]


def test_provisional_delta_is_d17_fallback_until_frozen():
    c = load_labels()
    d, g, prov = f3.provisional_delta(c)
    if c["wall_v2"]["delta"] is None:
        assert prov and d == c["mixture"]["fallback_delta"] and g == c["wall_v2"]["gamma_factor"] * d


def test_returning_flag_needs_main_link_and_another_edition():
    uni = pd.DataFrame({"person_id": ["a", "a", "b", "c", "c"], "race": ["X", "Y", "X", "X", "X"],
                        "year": [2010, 2012, 2010, 2010, 2021], "link_main": [True, True, True, True, True]})
    rows = uni.iloc[[0, 2, 3]].assign(link_main=[True, True, False])
    assert f3.returning_flag(rows, uni).tolist() == [True, False, False]   # c: link not main
    rows2 = uni.iloc[[3]]
    assert f3.returning_flag(rows2, uni).tolist() == [True]
    assert f3.returning_flag(rows2, uni, max_year=2019).tolist() == [False]


def test_h0_equal_race_weight_averages_race_prevalences():
    t = pd.DataFrame({"race": ["A"] * 100 + ["B"] * 20, "sex": "F",
                      "wall_smyth20": pd.array([True] * 50 + [False] * 50 + [True] * 2 + [False] * 18,
                                               dtype="boolean")})
    eq = f3.h0_race_sex(t)["f3_h0_equal_race_weight_train"].iloc[0]
    assert eq["prevalence_equal_race_weight"] == 0.3 and round(eq["prevalence_pooled"], 4) == round(52 / 120, 4)
