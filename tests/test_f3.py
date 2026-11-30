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
