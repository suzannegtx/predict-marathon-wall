"""Vendored from Project 01, commit 48226a2, tests/test_build_base.py. Assertions unchanged;
imports and data paths adapted to Project 06 (marked P06 I/O)."""
import numpy as np
import pandas as pd
import pytest

from wall.config import project_path  # P06 I/O
from wall.data import load_rules  # P06 I/O


def load_config():  # P06 I/O: P01 rules with the paths of config/paths.yaml (dummy paths if absent)
    try:
        return load_rules()
    except FileNotFoundError:
        return load_rules({"pace_notes": {"core_dir": "", "person_ids_dir": ""}})
from wall.p01 import build_base as bb  # P06 I/O

CFG = load_config()


def test_parse_hms_basic_and_invalid():
    s = pd.Series(["03:00:00", "00:59:59", "12:00:00", None, "abc", "01:60:00", "1:02:03.4"])
    out = bb.parse_hms(s)
    assert out.tolist()[:3] == [10800.0, 3599.0, 43200.0]
    assert np.isnan(out[3]) and np.isnan(out[4]) and np.isnan(out[5])
    assert out[6] == 3723.0


def test_parse_hms_placeholder_becomes_missing():
    out = bb.parse_hms(pd.Series(["00:00:00", "00:25:00"]), placeholder="00:00:00")
    assert np.isnan(out[0]) and out[1] == 1500.0
    # without placeholder handling, 00:00:00 is a genuine zero
    assert bb.parse_hms(pd.Series(["00:00:00"]))[0] == 0.0


def test_interpolate_half():
    h = bb.interpolate_half(pd.Series([6000.0]), pd.Series([7500.0]))
    assert h[0] == pytest.approx(6000 + 1.0975 / 5 * 1500)


def _raw_row(**kw):
    """One synthetic raw row with an even 5:00/km pace (finish 3:30:59)."""
    splits = {f"split_{k}km": f"{(k * 300) // 3600:02d}:{(k * 300) % 3600 // 60:02d}:00" for k in bb.SPLIT_KM}
    row = dict(source_db="full", id=1, race="Berlin", city_key="Berlin", country="DEU", field="international",
               analyse_separately=False, year=2019, sex="M", age=np.nan, age_group="M40", age_or_group="M40",
               **splits, split_21_1km=None, split_42_2km="03:30:59", finish_time="03:30:59",
               sex_from_category=None, pending_flag=None, platform_note=None, division_detail=None,
               person_id="p51_x", link_confidence="high", nationality="GER", age_key="ag:40-44",
               verification_tier="stamped", weaker_source=False, split_tier="splits", official_finishers=1.0,
               coverage=1.0, edition_flag=None, covid_era=False, timing_basis="chip", race_date="2019-09-29",
               start_local="09:15", temp_c=12.0, temp_c_win_mean=14.0, temp_c_win_max=16.0, dewpoint_c=8.0,
               humidity_pct=70.0, wind_mps=2.0, runner="SECRET NAME", bib="123", source_url="http://x",
               source_runner_id="r1")
    row.update({f: False for f in bb.QA_BOOL_FLAGS})
    row.update(kw)
    return row


def _frame(*rows):
    return pd.DataFrame([_raw_row(id=i, **r) for i, r in enumerate(rows)])


def test_clean_row_is_kept_and_pacing_ok_and_sensitive_cols_dropped():
    kept, dropped = bb.transform(_frame({}), CFG)
    assert len(kept) == 1 and len(dropped) == 0
    r = kept.iloc[0]
    assert r.finish_s == 3 * 3600 + 30 * 60 + 59
    assert bool(r.pace_ok_full)
    assert bool(r.link_main) and bool(r.link_robust)
    for c in bb.SENSITIVE_COLS + ["finish_time", "split_5km"]:
        assert c not in kept.columns


def test_drop_reasons_priority_and_audit():
    kept, dropped = bb.transform(_frame(
        {"pending_flag": "wheelchair_handcycle_published_category"},
        {"division_detail": "wheelchair_or_handcycle (age_group class code: MT53)"},
        {"no_finish_time": True, "finish_time": None},
        {"finish_time": "01:20:00"},                        # below 1:30 bound
        {"finish_time": "12:30:00"},                        # above 12:00 bound
        {"split_nonmonotonic": True},                       # kept, pacing invalid only
    ), CFG)
    got = dict(zip(dropped.id, dropped.drop_reason))
    assert got == {0: "pending:wheelchair_handcycle_published_category",
                   1: "division:wheelchair_handcycle",
                   2: "qa:no_finish_time",
                   3: "finish_out_of_bounds",
                   4: "finish_out_of_bounds"}
    assert kept.id.tolist() == [5]
    assert kept.full_fail_reason.tolist() == ["qa:split_nonmonotonic"]


def test_pacing_validity_reasons():
    kept, _ = bb.transform(_frame(
        {"split_25km": "00:00:00"},                                   # placeholder -> missing
        {"split_30km": "01:00:00"},                                   # earlier than 25 km
        {"platform_note": "DQ step1 2026-10-10: segment pace <2:40/km"},
        {"split_tier": "finish_time_only"},
        {"split_5km": "00:12:00"},                                    # 2:24/km first segment
    ), CFG)
    assert kept.full_fail_reason.tolist() == [
        "missing_split", "splits_not_increasing", "platform_dq_note", "edition_finish_time_only",
        "segment_pace_implausible"]
    assert kept.n_placeholder_splits.tolist()[0] == 1
    assert not kept.pace_ok_full.any()


def test_sex_from_category_and_age_rules():
    kept, _ = bb.transform(_frame(
        {"sex": None, "sex_from_category": "F"},
        {"age": 150.0, "age_implausible": True, "age_key": None},
        {"age": 35.0, "age_key": "yob:1984"},
        {"age_key": "yob:1979"},
        {"age_key": "ag:70+"},
    ), CFG)
    assert kept.sex.tolist()[0] == "F" and bool(kept.sex_from_category_used[0])
    assert np.isnan(kept.age[1]) and np.isnan(kept.age_lo[1])
    assert (kept.age_lo[2], kept.age_hi[2]) == (35.0, 35.0)
    assert (kept.age_lo[3], kept.age_hi[3]) == (39.0, 40.0)
    assert kept.age_lo[4] == 70.0 and np.isnan(kept.age_hi[4])


def test_link_confidence_flags():
    kept, _ = bb.transform(_frame(
        {"link_confidence": "high_elite"}, {"link_confidence": "medium"},
        {"link_confidence": "low"}, {"link_confidence": None, "person_id": None}), CFG)
    assert kept.link_main.tolist() == [True, False, False, False]
    assert kept.link_robust.tolist() == [True, True, False, False]


def test_join_keys_use_source_db_and_id(monkeypatch, tmp_path):
    """Extraction must join flags/links on (source_db, id) and never on id alone."""
    import duckdb
    core = tmp_path / "core"
    core.mkdir()
    base = _raw_row()
    rr = pd.DataFrame([
        {**{k: base[k] for k in ["source_db", "id", "year", "sex", "age", "age_group", "age_or_group",
                                 *bb.SPLIT_COLS, "split_21_1km", "split_42_2km", "finish_time",
                                 "runner", "bib", "source_url", "source_runner_id"]},
         "distance": "marathon", "city": "Berlin", "id": 7},
        {**{k: base[k] for k in ["source_db", "id", "year", "sex", "age", "age_group", "age_or_group",
                                 *bb.SPLIT_COLS, "split_21_1km", "split_42_2km", "finish_time",
                                 "runner", "bib", "source_url", "source_runner_id"]},
         "distance": "half", "source_db": "half", "city": "Berlin", "id": 7},
    ])
    rr.to_parquet(core / "race_records.parquet")
    qa = pd.DataFrame([{"distance": "half", "source_db": "half", "record_id": 7, "sex_from_category": None,
                        **{f: (f == "no_finish_time") for f in bb.QA_BOOL_FLAGS}}])
    qa.to_parquet(core / "qa_row_flags.parquet")
    pd.DataFrame({"distance": ["half"], "source_db": ["half"], "record_id": [7], "flag": ["x"]}) \
        .to_parquet(core / "pending_review_flags.parquet")
    pd.DataFrame({"distance": ["marathon"], "source_db": ["full"], "record_id": [7], "flag": ["note"],
                  "detail": ["DQ test"]}).to_parquet(core / "record_flags.parquet")
    pd.DataFrame({"distance": ["marathon"], "city": ["Berlin"], "year": [2019], "race_date": ["2019-09-29"],
                  "start_local": ["09:15"], "temp_c": [12.0], "temp_c_win_mean": [14.0], "temp_c_win_max": [15.0],
                  "dewpoint_c": [8.0], "humidity_pct": [70.0], "wind_mps": [2.0]}) \
        .to_parquet(core / "race_conditions.parquet")
    pd.DataFrame({"distance": ["marathon"], "source_db": ["full"], "city": ["Berlin"], "year": [2019],
                  "timing_basis": ["chip"]}).to_parquet(core / "edition_meta.parquet")
    pd.DataFrame({"distance": ["marathon", "half"], "source_db": ["full", "half"], "record_id": [7, 7],
                  "person_id": ["p_full", "p_half"], "confidence": ["high", "low"],
                  "nationality": ["GER", None], "age_key": ["ag:40-44", None]}) \
        .to_parquet(tmp_path / "person-ids-v5.1-race_results_linked.parquet")
    ed = pd.DataFrame([{k: base[k] for k in ["race", "city_key", "country", "field", "analyse_separately",
                                             "year", "verification_tier", "weaker_source", "split_tier",
                                             "official_finishers", "coverage", "edition_flag", "covid_era"]}])
    monkeypatch.setattr(bb, "core_dir", lambda cfg: core)
    monkeypatch.setattr(bb, "person_ids_dir", lambda cfg: tmp_path)  # P06 I/O
    monkeypatch.setattr(bb, "editions_frame", lambda cfg: ed)

    raw = bb.extract(CFG, duckdb.connect())
    assert len(raw) == 1                                  # half row with same id never leaks in
    r = raw.iloc[0]
    assert r.person_id == "p_full" and r.link_confidence == "high"
    assert pd.isna(r.no_finish_time)                      # half QA flag not attached
    assert pd.isna(r.pending_flag)
    assert r.platform_note == "DQ test" and r.temp_c == 12.0 and r.timing_basis == "chip"


def test_ratio_validity_tolerates_missing_non_required_split():
    kept, _ = bb.transform(_frame(
        {"split_10km": None},                         # missing 10 km: ratio ok, full profile not
        {"split_20km": None},                         # missing 20 km: neither
        {"split_10km": None, "split_15km": "00:40:00"},  # gap 5->15 km checked: 15 < 5 km? no, but 15 km in 40 min after 25 min at 5 km
    ), CFG)
    assert kept.full_fail_reason.tolist()[:2] == ["missing_split", "missing_split"]
    assert bool(kept.pace_ok_half[0]) and kept.half_fail_reason[1] == "missing_split"
    # 5 km at 25:00 then 15 km at 40:00 -> 10 km in 15 min = 1:30/km, implausible across the gap
    assert kept.half_fail_reason[2] == "segment_pace_implausible"


def test_world_record_check_is_sex_specific():
    kept, dropped = bb.transform(_frame(
        {"sex": "F", "finish_time": "02:05:00"},   # under women's WR 2:09:56 -> drop
        {"sex": "M", "finish_time": "02:05:00"},   # over men's WR 2:00:35 -> keep
        {"sex": "X", "finish_time": "01:59:00"},   # other sex: men's bound -> drop
        {"sex": "F", "finish_time": "02:15:00"},
    ), CFG)
    assert dict(zip(dropped.id, dropped.drop_reason)) == {
        0: "finish_faster_than_sex_world_record", 2: "finish_faster_than_sex_world_record"}
    assert sorted(kept.id) == [1, 3]


def test_analysis_samples_d10():
    kept, _ = bb.transform(_frame(
        {},                                              # clean -> all samples
        {"split_35km": None},                            # r20 + half ok, full/strict not
        {"split_after_finish": True},                    # QA split flag: r20 ok (flag may be another split)
        {"split_20km": "03:40:00"},                      # 20 km after the finish -> r20 fails
        {"age_implausible": True, "age": 150.0},         # any QA flag -> not strict, pacing ok
        {"platform_note": "note without DQ prefix"},     # not strict
        {"split_tier": "finish_time_only"},              # no pacing sample at all
    ), CFG)
    k = kept.set_index("id")
    assert k.in_finisher_sample.all()
    assert k.pace_ok_r20.tolist() == [True, True, True, False, True, True, False]
    assert k.pace_ok_half.tolist() == [True, True, False, False, True, True, False]
    assert k.pace_ok_full.tolist() == [True, False, False, False, True, True, False]
    assert k.in_strict_sample.tolist() == [True, False, False, False, False, False, False]
    assert k.strict_fail_reason[4] == "qa_flag" and k.strict_fail_reason[5] == "platform_note"


def test_timing_by_edition_d17_d21():
    ed = pd.DataFrame({
        "race": ["Chicago"] + ["Eindhoven"] * 5 + ["New York"],
        "year": [2005, 2021, 2022, 2023, 2024, 2025, 2006],
        "timing_basis": [None, "chip", "chip", "chip", None, None, "mixed"],
    })
    t = bb.timing_by_edition(ed, CFG).set_index(["race", "year"])
    assert t.loc[("Chicago", 2005), "timing_basis_harmonised"] == "chip"          # D17
    assert t.loc[("Eindhoven", 2024), "timing_basis_harmonised"] == "chip"        # D21: 2021-23 chip
    assert "2021, 2022, 2023" in t.loc[("Eindhoven", 2024), "timing_basis_note"]
    assert t.loc[("Eindhoven", 2025), "timing_basis_harmonised"] == "missing"     # no chaining
    assert t.loc[("New York", 2006), "timing_basis_harmonised"] == "mixed"
    assert "timing_sensitivity_flag" not in t     # D25: the flag comes from the split-based verification


def test_harmonise_timing_rows_follow_edition():
    kept, _ = bb.transform(_frame({"race": "Chicago", "timing_basis": None},
                                  {"race": "Chicago", "timing_basis": None}), CFG)
    assert kept.timing_basis_harmonised.tolist() == ["chip", "chip"]
    assert kept.timing_basis_note.notna().all()
    # D25: 2 rows and no published-chip Chicago edition -> inconclusive -> flagged
    assert kept.timing_verification_class.eq("inconclusive").all() and kept.timing_sensitivity_flag.all()


def test_platform_notes_attributed_per_metric_d20():
    kept, _ = bb.transform(_frame(
        {"platform_note": "DQ step1 2026-10-10: 00:00:00 placeholder split", "split_35km": "00:00:00"},
        {"platform_note": "DQ step1 2026-10-10: segment pace <2:40/km",
         "split_35km": "02:30:30"},                         # 30->35 km at 0:06/km: segment 30-35
        {"platform_note": "DQ step1 2026-10-10: segment pace <2:40/km"},   # nothing found -> unattributed
        {"platform_note": "DQ 2026-10-10 upsert collision (two different people): x"},  # other
        {"platform_note": "DQ step1 2026-10-10: finish >10:00"},
        {"platform_note": "DQ step1 2026-10-10: 00:00:00 placeholder split", "split_20km": "00:00:00"},
    ), CFG)
    k = kept.set_index("id")
    assert k.platform_note_splits[0] == "35" and bool(k.platform_note_attributed[0])
    assert bool(k.pace_ok_r20[0]) and bool(k.pace_ok_half[0]) and not bool(k.pace_ok_full[0])
    assert k.platform_note_splits[1] == "30;35" and bool(k.pace_ok_r20[1])
    assert not bool(k.platform_note_attributed[2]) and not k.pace_ok_r20[2]
    assert k.platform_note_kind[3] == "other" and not k.pace_ok_r20[3]
    assert k.platform_note_splits[4] == "F" and not k.pace_ok_r20[4]
    assert not bool(k.pace_ok_r20[5])                       # placeholder at 20 km concerns r20
    assert "platform_note" not in kept.columns              # raw text never kept


def test_sex_flag_by_edition_d23():
    rows = []
    for i in range(100):                                    # edition A: 5 % missing, much slower
        rows.append(dict(race="A", year=2024, sex=None if i < 5 else "M",
                         finish_s=20000.0 if i < 5 else 14000.0 + i))
    for i in range(1000):                                   # edition B: 1 % missing -> not flagged
        rows.append(dict(race="B", year=2024, sex=None if i < 10 else "F", finish_s=20000.0 if i < 10 else 14000.0))
    for i in range(100):                                    # edition C: 20 % missing, same times
        rows.append(dict(race="C", year=2024, sex=None if i < 20 else "M", finish_s=14000.0 + i % 7))
    f = bb.sex_flag_by_edition(pd.DataFrame(rows), CFG).set_index("race")
    assert not f.loc["B", "sex_specific_flag"] and not f.loc["C", "sex_specific_flag"]
    assert np.isnan(f.loc["A", "sex_missing_gap_min"])     # only 5 missing rows < small-cell minimum


def test_sex_flag_flags_large_slow_missing_group():
    rows = [dict(race="A", year=2024, sex=None if i < 30 else "M", finish_s=20000.0 if i < 30 else 14000.0)
            for i in range(1000)]
    f = bb.sex_flag_by_edition(pd.DataFrame(rows), CFG).iloc[0]
    assert f.sex_missing_share == 0.03 and f.sex_missing_gap_min == 100.0 and bool(f.sex_specific_flag)


@pytest.mark.needs_data
@pytest.mark.skipif(not (project_path("data", "base", "results_core.parquet")).exists(),
                    reason="base layer not built")
def test_strict_equals_full_in_this_release_d22():
    """D22: in release 20261113-1113 the strict sample equals pace_ok_full. A new release that
    breaks this must be noticed (strict would become a separate pacing robustness check)."""
    b = pd.read_parquet(project_path("data", "base", "results_core.parquet"),
                        columns=["in_strict_sample", "pace_ok_full"])
    assert (b["in_strict_sample"] == b["pace_ok_full"]).all()
