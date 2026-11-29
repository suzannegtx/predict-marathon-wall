# Vendored from Project 01 (The Performance Paradox), commit 48226a2, file src/transformation/build_base.py.
# Logic unchanged. Project 06 changes are I/O only and marked 'P06 I/O': imports, data paths,
# and removal of the command-line main() (orchestration lives in wall.data).
"""Build the base layer: one clean row per kept marathon result of the included core editions.

Outputs
  data/base/results_core.parquet           kept rows (no names, bibs, URLs, source runner ids)
  data/analytics/audit/drop_reasons.parquet one row per dropped row: keys, race, year, drop_reason

Steps
  1. DuckDB: core marathon rows joined with QA flags, pending-review flags, platform record
     notes (`record_flags`), person links, edition metadata and race-morning weather.
  2. pandas (pure functions, unit-tested): time parsing, drop reasons, pacing validity,
     interpolated half split, age bounds, link-confidence booleans.

Usage:
    python -m src.transformation.build_base
"""
from __future__ import annotations

import re

import duckdb
import numpy as np
import pandas as pd

from .coverage_audit import edition_table  # P06 I/O
from ._io import core_dir, person_ids_dir  # P06 I/O
from .age_bands import age_bands  # P06 I/O
from .timing_verification import verify_timing  # P06 I/O

SPLIT_KM = [5, 10, 15, 20, 25, 30, 35, 40]
SPLIT_COLS = [f"split_{k}km" for k in SPLIT_KM]
QA_BOOL_FLAGS = [
    "split_nonmonotonic", "split_after_finish", "finish_equals_earlier_split", "finish_ge_24h",
    "finish_zero", "finish_implausibly_fast", "finish_faster_than_world_record", "no_finish_time",
    "age_implausible", "finish_6h_to_24h",
]
# Columns never carried into the base layer (personal data / identifying)
SENSITIVE_COLS = ["runner", "bib", "source_url", "source_runner_id"]


# --------------------------------------------------------------------------- pure transforms
_HMS = re.compile(r"^\s*(\d{1,3}):(\d{2}):(\d{2})(?:\.\d+)?\s*$")


def parse_hms(s: pd.Series, placeholder: str | None = None) -> pd.Series:
    """'HH:MM:SS' strings -> float seconds. Null, malformed or `placeholder` -> NaN."""
    s = s.astype("string")
    if placeholder is not None:
        s = s.mask(s == placeholder)
    parts = s.str.extract(_HMS)
    h, m, sec = (pd.to_numeric(parts[i], errors="coerce") for i in range(3))
    out = h * 3600 + m * 60 + sec
    bad = (m >= 60) | (sec >= 60)
    return out.mask(bad).astype("float64")


def interpolate_half(t20: pd.Series, t25: pd.Series, half_km: float = 21.0975) -> pd.Series:
    """Half-marathon passage time by linear interpolation between the 20 and 25 km splits."""
    return t20 + (half_km - 20.0) / 5.0 * (t25 - t20)


def assign_drop_reason(df: pd.DataFrame, cfg: dict) -> pd.Series:
    """First applicable drop reason per row (None = kept). Order = priority."""
    rf = cfg["row_filters"]
    reason = pd.Series(pd.NA, index=df.index, dtype="string")

    def set_if(mask: pd.Series, label: str) -> None:
        nonlocal reason
        reason = reason.mask(reason.isna() & mask.fillna(False).astype(bool), label)

    pend = df["pending_flag"].astype("string")
    for flag in rf["drop_pending_flags"]:
        set_if(pend == flag, f"pending:{flag}")
    div = df["division_detail"].astype("string").str.lower()
    pat = "|".join(re.escape(p) for p in rf["drop_division_detail_patterns"])
    set_if(div.str.contains(pat, regex=True), "division:wheelchair_handcycle")
    for flag in rf["drop_qa_flags"]:
        set_if(df[flag], f"qa:{flag}")
    lo, hi = rf["finish_time_bounds_sec"]
    fin = df["finish_s"]
    set_if(fin.isna(), "finish_missing_or_unparsable")
    set_if((fin < lo) | (fin > hi), "finish_out_of_bounds")
    # D12: world-record check by sex (platform flag uses the men's record for everyone)
    wr = rf["world_record_sec_by_sex"]
    bound = df["sex"].astype("string").map(wr).astype("float64").fillna(float(wr["M"]))
    set_if(fin < bound, "finish_faster_than_sex_world_record")
    return reason


def _segment_checks(df: pd.DataFrame, cfg: dict, checkpoints_km: list | None = None
                    ) -> tuple[pd.Series, pd.Series]:
    """Checks between consecutive PRESENT time points (0 km, available splits, finish).

    `checkpoints_km` restricts the splits used (None = all 8). Returns (not_increasing,
    pace_implausible) boolean Series. Missing splits are skipped, so a segment spans the
    gap (e.g. 15 -> 25 km when 20 km is absent)."""
    lo, hi = cfg["row_filters"]["pacing_segment_pace_bounds_sec_per_km"]
    kms = SPLIT_KM if checkpoints_km is None else checkpoints_km
    cols = [(k, f"split_{k}km_s") for k in kms] + [(cfg["analysis"]["marathon_km"], "finish_s")]
    last_t = np.zeros(len(df))
    last_km = np.zeros(len(df))
    not_inc = np.zeros(len(df), dtype=bool)
    bad_pace = np.zeros(len(df), dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        for km, c in cols:
            t = df[c].to_numpy(dtype="float64")
            ok = ~np.isnan(t)
            seg_t = t - last_t
            pace = seg_t / (km - last_km)
            not_inc |= ok & (seg_t <= 0)
            bad_pace |= ok & (seg_t > 0) & ((pace < lo) | (pace > hi))
            last_t = np.where(ok, t, last_t)
            last_km = np.where(ok, km, last_km)
    return pd.Series(not_inc, index=df.index), pd.Series(bad_pace, index=df.index)


def pacing_validity(df: pd.DataFrame, cfg: dict, required_km: list | None = None,
                    checkpoints_km: list | None = None, use_qa_flags: bool = True,
                    note_excludes: pd.Series | None = None) -> pd.Series:
    """Reason a row is NOT usable for a pacing metric (NA = usable). Expects *_s split columns.

    `required_km`    splits that must be present (default: the full 5 km profile).
    `checkpoints_km` splits used for ordering / segment-pace checks (default: all present).
    `use_qa_flags`   apply the platform split QA flags (they may concern any split).
    `note_excludes`  rows whose platform DQ note concerns this metric (D20); default: any DQ note."""
    rf, pc = cfg["row_filters"], cfg["pacing"]
    required_km = pc["required_splits_km"] if required_km is None else required_km
    req = [f"split_{k}km_s" for k in required_km]
    reason = pd.Series(pd.NA, index=df.index, dtype="string")

    def set_if(mask, label):
        nonlocal reason
        reason = reason.mask(reason.isna() & pd.Series(mask, index=df.index).fillna(False).astype(bool), label)

    set_if(df["split_tier"] != cfg["sample"]["require_split_tier"], "edition_finish_time_only")
    set_if(df[req].isna().any(axis=1) | df["finish_s"].isna(), "missing_split")
    if use_qa_flags:
        for flag in rf["drop_for_pacing_qa_flags"]:
            set_if(df[flag], f"qa:{flag}")
    not_inc, bad_pace = _segment_checks(df, cfg, checkpoints_km)
    set_if(not_inc, "splits_not_increasing")
    set_if(bad_pace, "segment_pace_implausible")
    if note_excludes is None:
        note_excludes = df["platform_note"].astype("string").str.startswith(rf["pacing_dq_note_prefix"])
    set_if(note_excludes, "platform_dq_note")
    return reason


def analysis_samples(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """D10 sample indicators and their first failure reason.

    pace_ok_r20   t20 and finish present; 0-20 km and 20 km-finish ordered and plausible;
                  no platform DQ note (split QA flags not used: they may concern other splits)
    pace_ok_half  t20, t25 and finish present; all present splits checked (half-split ratio)
    pace_ok_full  all 8 splits present and valid (pacing CV, sustained slowdown)
    in_strict_sample  pace_ok_full and no QA flag of any kind, no platform note, no placeholder split
    """
    pc = cfg["pacing"]
    out = pd.DataFrame(index=df.index)
    notes = df[["platform_note_dq", "platform_note_attributed", "platform_note_splits"]]
    uses = {"r20": pc["r20_required_splits_km"], "half": pc["half_required_splits_km"],
            "full": pc["required_splits_km"]}
    excl = {m: note_excludes_metric(notes, km) for m, km in uses.items()}
    out["r20_fail_reason"] = pacing_validity(df, cfg, pc["r20_required_splits_km"],
                                             checkpoints_km=pc["r20_required_splits_km"], use_qa_flags=False,
                                             note_excludes=excl["r20"])
    out["half_fail_reason"] = pacing_validity(df, cfg, pc["half_required_splits_km"], note_excludes=excl["half"])
    out["full_fail_reason"] = pacing_validity(df, cfg, pc["required_splits_km"], note_excludes=excl["full"])
    strict = out["full_fail_reason"].copy()
    any_qa = df[QA_BOOL_FLAGS].any(axis=1)
    strict = strict.mask(strict.isna() & any_qa, "qa_flag")
    strict = strict.mask(strict.isna() & df["platform_note_kind"].notna(), "platform_note")
    strict = strict.mask(strict.isna() & (df["n_placeholder_splits"] > 0), "placeholder_split")
    out["strict_fail_reason"] = strict
    for m in ["r20", "half", "full"]:
        out[f"pace_ok_{m}"] = out[f"{m}_fail_reason"].isna()
    out["in_strict_sample"] = out["strict_fail_reason"].isna()
    return out


def timing_by_edition(ed: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """D17 + D21 at edition level. `ed` has race, year, timing_basis (one row per edition).

    1. published basis kept;  2. D17 race-specific imputation (Chicago -> chip);
    3. D21: missing -> chip when the race's previous N included editions are chip
       (published or D17 values only, unless chain_imputations).
    The sensitivity flag is no longer set here: since D25 it comes from the split-based
    verification (src/transformation/timing_verification.py), applied in `transform`."""
    tc = cfg["timing"]
    rule = tc["previous_editions_rule"]
    ed = ed.sort_values(["race", "year"]).copy()
    raw = ed["timing_basis"].astype("string").str.strip().str.lower()
    harm = raw.copy()
    note = pd.Series(pd.NA, index=ed.index, dtype="string")
    for r in tc["impute_missing"]:
        m = raw.isna() & (ed["race"] == r["race"])
        harm = harm.mask(m, r["value"])
        note = note.mask(m, r["reason"])
    basis_for_rule = harm.copy()
    for race, g in ed.groupby("race", sort=False):
        idx = list(g.index)
        for pos, i in enumerate(idx):
            if pd.notna(harm[i]):
                continue
            prev = [basis_for_rule[j] for j in idx[max(0, pos - rule["n"]):pos]]
            if len(prev) == rule["n"] and all(not pd.isna(p) and p == rule["value"] for p in prev):
                yrs = ", ".join(str(int(ed.loc[j, "year"])) for j in idx[pos - rule["n"]:pos])
                harm[i] = rule["value"]
                note[i] = f"D21: timing_basis missing; previous {rule['n']} included editions ({yrs}) are chip"
                if rule["chain_imputations"]:
                    basis_for_rule[i] = rule["value"]
    harm = harm.fillna("missing")
    return pd.DataFrame({
        "race": ed["race"], "year": ed["year"],
        "timing_basis_harmonised": harm,
        "timing_basis_note": note,
    })


def harmonise_timing(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Row-level view of timing_by_edition (D17, D21)."""
    ed = df.groupby(["race", "year"], as_index=False)["timing_basis"].first()
    t = timing_by_edition(ed, cfg)
    out = df[["race", "year"]].merge(t, on=["race", "year"], how="left")
    out.index = df.index
    return out.drop(columns=["race", "year"])


# --------------------------------------------------------------------------- D20 platform notes
_NOTE_PREFIX = re.compile(r"^DQ (?:step1 )?\d{4}-\d{2}-\d{2}(?: \([^)]*\))?:\s*")
NOTE_KINDS = {  # part of a note -> kind
    "placeholder split": "placeholder_split",
    "segment pace <": "segment_pace_fast",
    "segment pace >": "segment_pace_slow",
    "finish >": "finish_slow",
    "finish <": "finish_fast",
}


def _note_parts(note: str) -> list[str]:
    parts = []
    for chunk in re.split(r"\s*\|\s*|;\s*", note):
        chunk = _NOTE_PREFIX.sub("", chunk.strip())
        if chunk:
            parts.append(chunk)
    return parts


def parse_platform_notes(df: pd.DataFrame, placeholder_km: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """D20: kind of each platform note and the splits it concerns ('F' = finish).

    placeholder split -> splits published as 00:00:00 in that row
    segment pace      -> both ends of every segment (between consecutive present splits) whose pace
                         is outside the plausible band; unattributed if none is found
    finish > / <      -> F
    anything else     -> unattributed (excludes the row from every pacing metric)
    The raw note text is not kept: it can contain source ids and URLs."""
    rf = cfg["row_filters"]
    lo, hi = rf["pacing_segment_pace_bounds_sec_per_km"]
    marathon_km = cfg["analysis"]["marathon_km"]
    note = df["platform_note"].astype("string")
    has = note.notna().to_numpy()
    n = len(df)
    kind = np.full(n, None, dtype=object)
    splits = np.full(n, None, dtype=object)
    attributed = np.zeros(n, dtype=bool)
    dq = note.str.startswith(rf["pacing_dq_note_prefix"]).fillna(False).to_numpy()
    pts = [(k, f"split_{k}km_s") for k in SPLIT_KM] + [(marathon_km, "finish_s")]
    for i in np.flatnonzero(has):
        parts = _note_parts(note.iat[i])
        kinds, conc, ok = [], set(), True
        for part in parts:
            k = next((v for key, v in NOTE_KINDS.items() if key in part), None)
            kinds.append(k or "other")
            if k == "placeholder_split":
                found = [km for km in SPLIT_KM if placeholder_km.iat[i, SPLIT_KM.index(km)]]
                conc.update(found)
                ok &= bool(found)
            elif k in ("segment_pace_fast", "segment_pace_slow"):
                found, last_t, last_km = set(), 0.0, 0.0
                for km, c in pts:
                    t = df[c].iat[i]
                    if np.isnan(t):
                        continue
                    pace = (t - last_t) / (km - last_km)
                    if (k == "segment_pace_fast" and pace < lo) or (k == "segment_pace_slow" and pace > hi):
                        found.update([last_km, km])
                    last_t, last_km = t, km
                found.discard(0.0)
                conc.update(found)
                ok &= bool(found)
            elif k in ("finish_slow", "finish_fast"):
                conc.add(marathon_km)
            else:
                ok = False
        kind[i] = ";".join(sorted(set(kinds)))
        splits[i] = ";".join("F" if km == marathon_km else str(int(km)) for km in sorted(conc))
        attributed[i] = ok
    return pd.DataFrame({
        "platform_note_kind": pd.array(kind, dtype="string"),
        "platform_note_dq": dq,
        "platform_note_splits": pd.array(splits, dtype="string"),
        "platform_note_attributed": attributed & has,
    }, index=df.index)


def note_excludes_metric(notes: pd.DataFrame, metric_km: list) -> pd.Series:
    """True where a DQ note concerns a split the metric uses (finish always used),
    or where the DQ note could not be attributed (D20)."""
    used = {str(k) for k in metric_km} | {"F"}
    conc = notes["platform_note_splits"].fillna("").str.split(";")
    hits = conc.map(lambda xs: bool(used & set(xs)))
    dq = notes["platform_note_dq"].astype(bool)
    return dq & (~notes["platform_note_attributed"].astype(bool) | hits)


def sex_flag_by_edition(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """D23: per edition, share of rows without published sex, median gap missing - present (min),
    and sex_specific_flag."""
    sc = cfg["sex_flag"]
    min_n = cfg["analysis"]["small_cell_min"]
    rows = []
    for (race, year), g in df.groupby(["race", "year"]):
        miss = g["sex"].isna()
        nm = int(miss.sum())
        gap = ((g.loc[miss, "finish_s"].median() - g.loc[~miss, "finish_s"].median()) / 60
               if nm >= min_n and (~miss).sum() >= min_n else np.nan)
        share = nm / len(g)
        rows.append(dict(race=race, year=year, sex_missing_n=nm, sex_missing_share=share,
                         sex_missing_gap_min=gap,
                         sex_specific_flag=bool(share >= sc["min_missing_share"]
                                                and gap > sc["min_median_gap_min"])))
    return pd.DataFrame(rows)


_AG_RANGE = re.compile(r"^ag:(\d+)-(\d+)$")
_AG_PLUS = re.compile(r"^ag:(\d+)\+$")
_YOB = re.compile(r"^yob:(\d{4})$")


def age_bounds(age: pd.Series, age_key: pd.Series, year: pd.Series) -> pd.DataFrame:
    """Lower/upper age bounds from numeric age, else from the harmonised person-link age_key."""
    key = age_key.astype("string")
    lo = pd.Series(np.nan, index=age.index)
    hi = pd.Series(np.nan, index=age.index)
    r = key.str.extract(_AG_RANGE).astype("float64")
    lo, hi = lo.fillna(r[0]), hi.fillna(r[1])
    p = key.str.extract(_AG_PLUS).astype("float64")[0]
    lo = lo.fillna(p)
    y = key.str.extract(_YOB).astype("float64")[0]
    a = year.astype("float64") - y
    lo, hi = lo.fillna(a - 1), hi.fillna(a)
    has_age = age.notna()
    lo = lo.mask(has_age, age)
    hi = hi.mask(has_age, age)
    return pd.DataFrame({"age_lo": lo, "age_hi": hi})


def transform(raw: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply all row-level rules. Returns (kept rows, dropped-row audit)."""
    rf = cfg["row_filters"]
    df = raw.drop(columns=[c for c in SENSITIVE_COLS if c in raw.columns]).copy()
    for c in ["sex_from_category", "pending_flag", "platform_note", "division_detail", "edition_flag"]:
        df[c] = df[c].astype("string")  # stable dtype even when a column is entirely null
    for f in QA_BOOL_FLAGS:
        df[f] = df[f].astype("boolean").fillna(False).astype(bool)
    df["finish_s"] = parse_hms(df["finish_time"])
    for c in SPLIT_COLS:
        df[f"{c}_s"] = parse_hms(df[c], placeholder=rf["placeholder_split"])
    placeholder_km = pd.DataFrame({c: (df[c] == rf["placeholder_split"]).fillna(False).astype(bool)
                                   for c in SPLIT_COLS}, index=df.index)
    df["n_placeholder_splits"] = placeholder_km.sum(axis=1).astype(int)
    df["half_s"] = interpolate_half(df["split_20km_s"], df["split_25km_s"], cfg["pacing"]["half_km"])

    # sex: published, else explicit published category (never from names)
    sfc = df["sex_from_category"].astype("string")
    df["sex_from_category_used"] = df["sex"].isna() & sfc.notna()
    df["sex"] = df["sex"].astype("string").fillna(sfc)
    # age: implausible ages set to missing, row kept
    df.loc[df[rf["age_implausible_flag"]], "age"] = np.nan
    df = pd.concat([df, age_bounds(df["age"], df["age_key"], df["year"])], axis=1)
    df = pd.concat([df, age_bands(df, cfg["age"])], axis=1)   # D19
    df = pd.concat([df, parse_platform_notes(df, placeholder_km, cfg)], axis=1)   # D20

    link = cfg["linkage"]
    df["link_main"] = df["link_confidence"].isin(link["main_confidence"])
    df["link_robust"] = df["link_confidence"].isin(link["robustness_confidence"])

    df["drop_reason"] = assign_drop_reason(df, cfg)
    df = pd.concat([df, analysis_samples(df, cfg)], axis=1)
    df = pd.concat([df, harmonise_timing(df, cfg)], axis=1)

    # raw note text can hold source ids / URLs -> never kept in the base layer
    df = df.drop(columns=["finish_time", "split_42_2km", "split_21_1km", "platform_note", *SPLIT_COLS],
                 errors="ignore")
    dropped = df.loc[df["drop_reason"].notna(),
                     ["source_db", "id", "race", "year", "drop_reason"]].reset_index(drop=True)
    kept = df.loc[df["drop_reason"].isna()].drop(columns="drop_reason").reset_index(drop=True)
    kept["in_finisher_sample"] = True   # D10: every row kept after row cleaning
    sexf = sex_flag_by_edition(kept, cfg)   # D23 (computed on kept rows)
    kept = kept.merge(sexf[["race", "year", "sex_specific_flag"]], on=["race", "year"], how="left")
    tv, _ = verify_timing(kept, cfg)         # D25 (computed on kept rows)
    kept = kept.merge(tv[["race", "year", "timing_verification_class", "timing_basis_verified",
                          "timing_sensitivity_flag"]], on=["race", "year"], how="left")
    return kept, dropped


# --------------------------------------------------------------------------- extraction
def editions_frame(cfg: dict) -> pd.DataFrame:
    ed = edition_table(cfg)
    ed = ed[ed["included"]].copy()
    ed["year"] = ed["year"].astype(int)
    flags = {(f["race"], f["year"]): f["reason"] for f in cfg["sample"].get("flagged_editions", [])}
    ed["edition_flag"] = [flags.get((r, y), pd.NA) for r, y in zip(ed["race"], ed["year"])]
    ed["covid_era"] = ed["year"].isin(cfg["sample"]["covid_era_years"])
    if "analyse_separately" not in ed:
        ed["analyse_separately"] = False
    ed["analyse_separately"] = ed["analyse_separately"].fillna(False).astype(bool)
    keep = ["race", "city_key", "country", "field", "analyse_separately", "year", "verification_tier",
            "weaker_source", "split_tier", "official_finishers", "coverage", "edition_flag", "covid_era"]
    return ed[keep]


def extract(cfg: dict, con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    con = con or duckdb.connect()
    C, R = core_dir(cfg).as_posix(), person_ids_dir(cfg).as_posix()  # P06 I/O
    con.register("core_ed", editions_frame(cfg))
    splits = ", ".join(f"rr.{c}" for c in SPLIT_COLS)
    qa = ", ".join(f"q.{f}" for f in QA_BOOL_FLAGS)
    sql = f"""
    WITH rr AS (
        SELECT r.* FROM read_parquet('{C}/race_records.parquet') r
        JOIN core_ed e ON r.city = e.city_key AND r.year = e.year
        WHERE r.distance = 'marathon' AND r.source_db = '{cfg["sample"]["source_db"]}'
    ),
    pend AS (
        SELECT source_db, record_id, string_agg(DISTINCT flag, ';') AS pending_flag
        FROM read_parquet('{C}/pending_review_flags.parquet') WHERE distance = 'marathon'
        GROUP BY 1, 2
    ),
    rf AS (
        SELECT f.source_db, f.record_id,
               max(f.detail) FILTER (WHERE f.flag = 'note') AS platform_note,
               max(f.detail) FILTER (WHERE f.flag = 'division' AND f.detail <> 'nan (nan)') AS division_detail
        FROM read_parquet('{C}/record_flags.parquet') f
        JOIN rr ON f.source_db = rr.source_db AND f.record_id = rr.id
        WHERE f.distance = 'marathon' AND f.flag IN ('note', 'division')
        GROUP BY 1, 2
    ),
    cond AS (
        SELECT city, year, race_date, start_local, temp_c, temp_c_win_mean, temp_c_win_max,
               dewpoint_c, humidity_pct, wind_mps
        FROM read_parquet('{C}/race_conditions.parquet') WHERE distance = 'marathon'
    ),
    meta AS (
        SELECT city, year, timing_basis
        FROM read_parquet('{C}/edition_meta.parquet') WHERE distance = 'marathon' AND source_db = 'full'
    )
    SELECT rr.source_db, rr.id, e.race, rr.city AS city_key, e.country, e.field, e.analyse_separately,
           rr.year, rr.sex, rr.age, rr.age_group, rr.age_or_group,
           {splits}, rr.split_21_1km, rr.split_42_2km, rr.finish_time,
           {qa}, q.sex_from_category,
           pend.pending_flag, rf.platform_note, rf.division_detail,
           p.person_id, p.confidence AS link_confidence, p.nationality, p.age_key,
           e.verification_tier, e.weaker_source, e.split_tier, e.official_finishers, e.coverage,
           e.edition_flag, e.covid_era, meta.timing_basis,
           cond.race_date, cond.start_local, cond.temp_c, cond.temp_c_win_mean, cond.temp_c_win_max,
           cond.dewpoint_c, cond.humidity_pct, cond.wind_mps
    FROM rr
    JOIN core_ed e ON rr.city = e.city_key AND rr.year = e.year
    LEFT JOIN read_parquet('{C}/qa_row_flags.parquet') q
           ON q.distance = 'marathon' AND q.source_db = rr.source_db AND q.record_id = rr.id
    LEFT JOIN pend ON pend.source_db = rr.source_db AND pend.record_id = rr.id
    LEFT JOIN rf ON rf.source_db = rr.source_db AND rf.record_id = rr.id
    LEFT JOIN read_parquet('{R}/person-ids-v5.1-race_results_linked.parquet') p
           ON p.distance = 'marathon' AND p.source_db = rr.source_db AND p.record_id = rr.id
    LEFT JOIN meta ON meta.city = rr.city AND meta.year = rr.year
    LEFT JOIN cond ON cond.city = rr.city AND cond.year = rr.year
    """
    return con.execute(sql).df()

# P06 I/O: main() removed (orchestration in wall.data).
