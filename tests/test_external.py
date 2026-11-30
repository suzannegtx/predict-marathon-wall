"""External validation selection (D20) and race mapping table."""
import pandas as pd

from wall import external as X
from wall.data import load_rules

CFG = load_rules({"pace_notes": {"core_dir": "", "person_ids_dir": ""}})
SPLITS = {"temporal": {"train_max_year": 2019, "validation_years": [2021, 2022],
                       "test_years": [2023, 2024, 2025, 2026]}}


def test_race_map_merges_known_duplicates_and_keeps_others():
    m = X.race_map()
    assert m["Austin"] == m["Austin, TX: Ascension Seton Austin Marathon, Half Marathon & 5K"] == "Austin Marathon"
    assert "Toronto, ON: Toronto Marathon" not in m          # distinct race, maps to itself
    assert "Toronto, ON: Robs Test Event" in X.excluded_keys()


def edition(race, year, n=20, usable=20, tclass="published", core=False):
    return pd.DataFrame({"race": race, "year": year, "in_core": core, "temp_c": 10.0,
                         "timing_verification_class": tclass,
                         "pace_ok_full": [True] * usable + [False] * (n - usable)})


def test_external_editions_rules():
    ext = pd.concat([edition("Madrid", 2024), edition("Madrid", 2019), edition("Warsaw", 2024, tclass="gun_suspected"),
                     edition("Oslo", 2025, usable=15), edition("Berlin", 2024, core=True),
                     edition("Toronto, ON: Robs Test Event", 2025)], ignore_index=True)
    e = X.external_editions(ext, CFG, SPLITS).set_index(["race", "year"])
    assert e.loc[("Madrid", 2024), "included"]
    assert e.loc[("Madrid", 2019), "reason"] == "not test period (2023-2026)"
    assert e.loc[("Warsaw", 2024), "reason"] == "timing basis not verified (D20b)"
    assert e.loc[("Oslo", 2025), "reason"].startswith("D16")
    assert e.loc[("Toronto, ON: Robs Test Event", 2025), "reason"] == "excluded key (race_map)"
    assert ("Berlin", 2024) not in e.index                    # core editions never external
