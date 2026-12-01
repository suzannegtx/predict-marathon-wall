"""Loader (wall.data): extended race list, D16 edition rule, and F1 parity with Project 01."""
from pathlib import Path

import pandas as pd
import pytest

from wall import data
from wall.config import load_paths

DUMMY = {"pace_notes": {"core_dir": "", "person_ids_dir": ""}}


def test_extended_rules_lists_every_city_and_keeps_core_names(monkeypatch, tmp_path):
    pd.DataFrame([
        dict(distance="marathon", source_db="full", city="Washington"),
        dict(distance="marathon", source_db="full", city="Paris"),
        dict(distance="half", source_db="half", city="Lisbon"),       # half never leaks in
    ]).to_csv(tmp_path / "EDITION-TIERS.csv", index=False)
    monkeypatch.setattr(data, "tiers_path", lambda cfg: tmp_path / "EDITION-TIERS.csv")
    cfg = data.load_rules(DUMMY)
    ext = data.extended_rules(cfg)
    races = {r["city_key"]: r["race"] for r in ext["sample"]["core_races"]}
    assert races["Washington"] == "Marine Corps" and races["Paris"] == "Paris"
    assert "Lisbon" not in races and len(races) == 9 + 1
    only = data.extended_rules(cfg, exclude_core=True)["sample"]["core_races"]
    assert [r["city_key"] for r in only] == ["Paris"]
    assert len(cfg["sample"]["core_races"]) == 9                  # input not mutated


def test_d16_edition_rule_and_pacing_sample():
    cfg = data.load_rules(DUMMY)
    kept = pd.DataFrame({"race": ["A"] * 10 + ["B"] * 10, "year": 2015,
                         "pace_ok_full": [True] * 9 + [False] + [True] * 8 + [False] * 2})
    ed = data.edition_pacing(kept, cfg).set_index("race")
    assert ed.loc["A", "d16_pass"] and not ed.loc["B", "d16_pass"]    # 90 % passes, 80 % fails
    ps = data.pacing_sample(kept, cfg)
    assert len(ps) == 9 and set(ps["race"]) == {"A"}


# --------------------------------------------------------------------------- F1 parity (real data)
def _p01_base() -> Path | None:
    try:
        p = Path(load_paths()["project01"]["results_core"])
    except FileNotFoundError:
        return None
    return p if p.is_file() else None


needs_base = pytest.mark.skipif(not data.base_path("core").is_file() or _p01_base() is None,
                                reason="core base layer or Project 01 base layer not available")


@pytest.mark.needs_data
@needs_base
def test_f1_key_parity_with_project01():
    ours = data.load_base("core", ["source_db", "id"])
    p01 = pd.read_parquet(_p01_base(), columns=["source_db", "id"])
    assert len(ours) == 3_425_343 and not ours.duplicated().any()
    m = ours.merge(p01, on=["source_db", "id"], how="outer", indicator=True)
    assert (m["_merge"] == "both").all()


@pytest.mark.needs_data
@needs_base
def test_f1_edition_counts():
    cfg = data.load_rules()
    kept = data.load_base("core", ["race", "year", "pace_ok_full"])
    ed = data.edition_pacing(kept, cfg)
    assert len(ed) == 131
    assert int(ed["d16_pass"].sum()) == 118


@pytest.mark.needs_data
@needs_base
def test_f1_wall_smyth20_equals_project01_sustained_slowdown():
    from wall.labels import smyth_wall
    from wall.p01.kpis import sustained_slowdown
    cols = ["pace_ok_full", "finish_s"] + [f"split_{k}km_s" for k in [5, 10, 15, 20, 25, 30, 35, 40]]
    d = data.load_base("core", cols)
    ours = smyth_wall(d, 20)
    p01 = sustained_slowdown(d, 1.25, 5)
    assert len(p01) == int(d["pace_ok_full"].sum())
    assert (ours.loc[p01.index].astype(bool) == p01).all()
