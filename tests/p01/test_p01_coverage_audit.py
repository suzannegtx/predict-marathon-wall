"""Vendored from Project 01, commit 48226a2, tests/test_coverage_audit.py. Assertions unchanged;
imports and data paths adapted to Project 06 (marked P06 I/O)."""
import pandas as pd
import pytest

from wall.p01 import coverage_audit  # P06 I/O
from wall.p01._io import tiers_path  # P06 I/O
from wall.config import project_path  # P06 I/O
from wall.data import load_rules  # P06 I/O


def load_config():  # P06 I/O: P01 rules with the paths of config/paths.yaml (dummy paths if absent)
    try:
        return load_rules()
    except FileNotFoundError:
        return load_rules({"pace_notes": {"core_dir": "", "person_ids_dir": ""}})


def test_config_core_races_unique():
    cfg = load_config()
    keys = [r["city_key"] for r in cfg["sample"]["core_races"]]
    assert len(keys) == len(set(keys))


def test_inclusion_rule_on_synthetic_data(monkeypatch, tmp_path):
    cfg = load_config()
    rows = [
        # included: stamped, splits, full coverage
        dict(distance="marathon", source_db="full", city="Chicago", year=2010, n_records=1000,
             official_finishers=1000, verification_tier="stamped", split_tier="splits"),
        # excluded: coverage < 97%
        dict(distance="marathon", source_db="full", city="Chicago", year=2007, n_records=880,
             official_finishers=1000, verification_tier="partial", split_tier="splits"),
        # excluded: finish-time only
        dict(distance="marathon", source_db="full", city="Berlin", year=2005, n_records=1000,
             official_finishers=1000, verification_tier="stamped", split_tier="finish_time_only"),
        # excluded: half marathon must never leak in
        dict(distance="half", source_db="half", city="Berlin", year=2010, n_records=1000,
             official_finishers=1000, verification_tier="stamped", split_tier="splits"),
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "EDITION-TIERS.csv", index=False)
    monkeypatch.setattr(coverage_audit, "tiers_path", lambda cfg: tmp_path / "EDITION-TIERS.csv")  # P06 I/O

    ed = coverage_audit.edition_table(cfg).dropna(subset=["year"])
    got = {(r.race, int(r.year)): bool(r.included) for r in ed.itertuples()}
    assert got == {("Chicago", 2010): True, ("Chicago", 2007): False, ("Berlin", 2005): False}


@pytest.mark.needs_data
@pytest.mark.skipif(
    not tiers_path(load_config()).is_file(), reason="release not available"  # P06 I/O
)
def test_real_release_matches_expected_core_count():
    cfg = load_config()
    ed = coverage_audit.edition_table(cfg)
    assert int(ed.included.sum()) == cfg["sample"]["expected_core_editions"]
