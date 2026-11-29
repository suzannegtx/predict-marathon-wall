"""Vendored from Project 01, commit 48226a2, tests/test_timing_verification.py. Assertions unchanged;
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
from wall.p01 import timing_verification as tv  # P06 I/O

CFG = load_config()
VCFG = CFG["timing"]["verification"]


def _edition(race, year, basis, n=1000, gun_delay_max_s=0.0, fade_s=0.0, seed=0):
    """Synthetic edition: pace 4:00-7:00/km from front to back. Under gun timing a start delay
    rising linearly to `gun_delay_max_s` is added to every split and the finish. `fade_s` makes
    the 5-10 km segment slower than the first 5 km at the back (pacing, not timing)."""
    rng = np.random.default_rng(seed)
    q = np.linspace(0, 1, n)
    pace = 240 + 180 * q + rng.normal(0, 2, n)        # s/km
    delay = gun_delay_max_s * q
    t5 = 5 * pace + delay
    t10 = t5 + 5 * pace + fade_s * q
    return pd.DataFrame({"race": race, "year": year, "timing_basis": basis,
                         "finish_s": 42.195 * pace + delay, "split_5km_s": t5, "split_10km_s": t10})


def test_delay_by_decile_chip_is_flat_gun_rises():
    df = pd.concat([_edition("A", 2019, "chip"), _edition("A", 2020, None, gun_delay_max_s=900)])
    dec = tv.delay_by_decile(df, VCFG).set_index(["year", "decile"])["median_delay_s"]
    assert abs(dec[(2019, 10)]) < 10 and abs(dec[(2019, 1)]) < 10
    assert dec[(2020, 10)] > 800 and dec[(2020, 1)] < 100


def test_delay_by_decile_ignores_invalid_rows():
    df = _edition("A", 2019, "chip", n=600)
    df.loc[:49, "split_5km_s"] = np.nan          # missing
    df.loc[50:99, "split_10km_s"] = 10.0         # t10 < t5
    dec = tv.delay_by_decile(df, VCFG)
    assert dec["n"].sum() == 500 and set(dec["decile"]) == set(range(1, 11))


def test_verify_timing_classes_d25():
    df = pd.concat([
        _edition("A", 2017, "chip", fade_s=-60, seed=1),        # calibration: bottom decile ~ -57
        _edition("A", 2018, "chip", fade_s=-120, seed=2),       # calibration: bottom decile ~ -114
        _edition("A", 2019, None, fade_s=-100, seed=3),         # imputed, inside -> chip_verified
        _edition("A", 2020, "mixed", gun_delay_max_s=600, seed=4),   # rising, 9 min -> gun_suspected
        _edition("A", 2021, None, fade_s=1200, seed=5),         # far outside, falling -> inconclusive
        _edition("A", 2022, "unknown", n=100, seed=6),          # too few rows -> inconclusive
        _edition("B", 2019, None, seed=7),                      # no calibration for race B
    ], ignore_index=True)
    ed, dec = tv.verify_timing(df, CFG)
    e = ed.set_index(["race", "year"])
    assert e.loc[("A", 2017), "timing_verification_class"] == "published"
    assert e.loc[("A", 2017), "timing_basis_verified"] == "chip"
    assert e.loc[("A", 2019), "cal_n_editions"] == 2
    assert e.loc[("A", 2019), "timing_verification_class"] == "chip_verified"
    assert e.loc[("A", 2020), "timing_verification_class"] == "gun_suspected"
    assert e.loc[("A", 2020), "timing_basis_verified"] == "gun"
    assert e.loc[("A", 2021), "timing_verification_class"] == "inconclusive"
    assert e.loc[("A", 2022), "timing_verification_class"] == "inconclusive"
    assert e.loc[("B", 2019), "timing_verification_class"] == "inconclusive"
    flags = e["timing_sensitivity_flag"]
    assert not flags[("A", 2017)] and not flags[("A", 2019)]
    assert flags[("A", 2020)] and flags[("A", 2021)] and flags[("B", 2019)]


def test_tolerance_band_edges():
    row = pd.Series(dict(n_valid=1000, bottom_decile_delay_s=-170.0, cal_lo_s=-110.0, cal_hi_s=-50.0,
                         delay_rank_corr=-1.0))
    assert tv.classify(row, VCFG) == "chip_verified"            # 60 s below the range
    row["bottom_decile_delay_s"] = -171.0
    assert tv.classify(row, VCFG) == "inconclusive"


def test_robustness_d16_thresholds_in_config_d28():
    assert CFG["robustness"]["d16_thresholds"] == [0.80, 0.90, 0.95]
    assert CFG["pacing"]["edition_min_usable_share"] in CFG["robustness"]["d16_thresholds"]
