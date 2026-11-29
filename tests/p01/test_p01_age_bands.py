"""Vendored from Project 01, commit 48226a2, tests/test_age_bands.py. Assertions unchanged;
imports and data paths adapted to Project 06 (marked P06 I/O)."""
import numpy as np
import pandas as pd

from wall.config import project_path  # P06 I/O
from wall.data import load_rules  # P06 I/O


def load_config():  # P06 I/O: P01 rules with the paths of config/paths.yaml (dummy paths if absent)
    try:
        return load_rules()
    except FileNotFoundError:
        return load_rules({"pace_notes": {"core_dir": "", "person_ids_dir": ""}})
from wall.p01.age_bands import age_bands, build_grid, label_range

ACFG = load_config()["age"]


def _bands(rows):
    df = pd.DataFrame(rows, columns=["race", "age", "age_group"])
    return age_bands(df, ACFG)


def test_grids_are_contiguous():
    for name, spec in ACFG["grids"].items():
        g = build_grid(spec, ACFG["top_band_from"])
        for (_, _, hi), (_, lo, _) in zip(g, g[1:]):
            assert lo == hi + 1, name
        assert g[-1][0] == "70+"


def test_nl_open_class_and_classes():
    b = _bands([("Amsterdam", np.nan, "Msen"), ("Rotterdam", np.nan, "VSR"), ("Eindhoven", np.nan, "M40"),
                ("Amsterdam", np.nan, "M75"), ("Amsterdam", np.nan, "Xsen"), ("Rotterdam", np.nan, "Mwh")])
    assert b.age_band_race.tolist()[:4] == ["18-34", "18-34", "40-44", "70+"]
    assert b.age_band_common.tolist()[:4] == ["<40", "<40", "40-49", "60+"]
    assert b.age_band_race[4:].isna().all() and b.age_band_source[4:].tolist() == ["stray", "stray"]


def test_berlin_labels_juniors_numeric_and_bare_letters():
    b = _bands([("Berlin", np.nan, "H"), ("Berlin", np.nan, "MH"), ("Berlin", np.nan, "JU20"),
                ("Berlin", np.nan, "M30"), ("Berlin", np.nan, "45"), ("Berlin", 30.0, None),
                ("Berlin", np.nan, "M"), ("Berlin", np.nan, "W")])
    assert b.age_band_race.tolist()[:6] == ["20-29", "20-29", "<20", "30-34", "45-49", "30-34"]
    assert b.age_band_source[5] == "numeric"
    assert b.age_band_race[6:].isna().all()                 # bare M / W (Berlin 2010) left missing


def test_hamburg_birth_year_labels():
    labels = ["M/W 45 1966-1970", "M / W 30 1984-1988", "M/W 30: 1983-1987", "MH/WH 1984-1995",
              "MH / WH 1988-1999 (Hauptklasse)", "M/W 20 1986-1995", "M/W U20 1996-1997",
              "M/W U20: Jg. 2004 und 2005", "JA", "M/W 85 1934-1938"]
    b = _bands([("Hamburg", np.nan, l) for l in labels])
    assert b.age_band_race.tolist() == ["45-49", "30-34", "30-34", "20-29", "20-29", "20-29",
                                        "<20", "<20", "<20", "70+"]


def test_us_and_boston_labels():
    b = _bands([("Boston", np.nan, "Male 18-39"), ("Boston", np.nan, "Female 40-44"), ("Boston", np.nan, "80+"),
                ("Boston", np.nan, "Male 80+ Age Group"), ("Chicago", np.nan, "19 and under"),
                ("Chicago", np.nan, "30-34"), ("Chicago", np.nan, "M-15"), ("New York", 18.0, "20-24"),
                ("Marine Corps", 52.0, None), ("New York", np.nan, "25-29")])
    assert b.age_band_race.tolist()[:6] == ["18-39", "40-44", "70+", "70+", "<20", "30-34"]
    assert pd.isna(b.age_band_race[6])                    # Chicago M-15: ambiguous -> missing
    assert b.age_band_race.tolist()[7:] == ["<20", "50-54", "25-29"]
    assert b.age_band_common.tolist()[7:] == ["<40", "50-59", "<40"]


def test_label_range_unknown_returns_none():
    assert label_range("Amsterdam", "an-he", ACFG) is None
    assert label_range("Eindhoven", "XXX", ACFG) is None
    assert label_range("Berlin", None, ACFG) is None
