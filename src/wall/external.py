"""External validation sample (D20, analysis plan v1 §2) and counts at freeze (plan §9).

External editions = non-core editions of the extended sample, mapped to races (config/race_map.yaml),
of the test period (2023-2026), passing D16, with a verified timing basis (P01 D25 class `published` or
`chip_verified`; `inconclusive` and `gun_suspected` excluded, D20b). Madrid included (D20).

Counts only: for test and external editions, editions and runners; positives for training and validation
only (D27). F12 (P01 selection check, finish times only) runs on the external editions.

Outputs: outputs/tables/ext_race_map.csv, ext_editions.csv, f12_selection_external_pooled.csv,
plan_section9_counts.csv.

Usage:
    python -m wall.external
"""
from __future__ import annotations

import pandas as pd

from wall.config import CONFIG_DIR, _load, load_splits, project_path
from wall.data import EDITION, KEYS, edition_pacing, load_base, load_rules
from wall.feasibility import MIN_CELL, period

VERIFIED = {"published", "chip_verified"}
MAIN_SEX = {"M", "F"}


def race_map(path=CONFIG_DIR / "race_map.yaml") -> dict[str, str]:
    """Release key -> race identifier (keys not listed map to themselves)."""
    cfg = _load(path)
    m = {k: race for race, keys in cfg["same_race"].items() for k in keys}
    return m


def excluded_keys(path=CONFIG_DIR / "race_map.yaml") -> set[str]:
    return {e["key"] for e in _load(path)["excluded_keys"]}


def map_races(df: pd.DataFrame) -> pd.Series:
    m = race_map()
    return df["race"].map(lambda k: m.get(k, k)).rename("race_id")


def external_editions(ext: pd.DataFrame, cfg: dict, splits: dict | None = None) -> pd.DataFrame:
    """Every non-core edition with its inclusion status and reason."""
    n = ext[~ext["in_core"].astype(bool)]
    ed = edition_pacing(n, cfg)
    meta = n.groupby(EDITION).agg(timing_class=("timing_verification_class", "first"),
                                  temp_c=("temp_c", "first")).reset_index()
    ed = ed.merge(meta, on=EDITION)
    ed["race_id"] = map_races(ed)
    ed["period"] = period(ed["year"], splits)
    excl = excluded_keys()
    reason = pd.Series("", index=ed.index, dtype="string")
    reason = reason.mask(ed["race"].isin(excl), "excluded key (race_map)")
    reason = reason.mask((reason == "") & (ed["period"] != "test"), "not test period (2023-2026)")
    reason = reason.mask((reason == "") & ~ed["d16_pass"], "D16: < 90 % pace_ok_full")
    reason = reason.mask((reason == "") & ~ed["timing_class"].isin(VERIFIED), "timing basis not verified (D20b)")
    ed["included"] = reason == ""
    ed["reason"] = reason.mask(ed["included"], "included")
    dup = ed[ed["included"]].duplicated(["race_id", "year"], keep=False)
    if dup.any():
        raise ValueError("two included keys map to the same race and year")
    return ed.sort_values(["included", "race_id", "year"], ascending=[False, True, True]).reset_index(drop=True)


def f12_external(ext: pd.DataFrame, eds: pd.DataFrame) -> pd.DataFrame:
    from wall.feasibility import f12_pooled
    from wall.p01.selection_check import selection_table
    inc = eds.loc[eds["included"], EDITION]
    return f12_pooled(selection_table(ext.merge(inc, on=EDITION), MIN_CELL)).round(4)


def section9_counts(eds: pd.DataFrame, ext: pd.DataFrame, splits: dict | None = None) -> pd.DataFrame:
    """Plan §9: counts after D24 (sex M/F) and D29 (complete cold-start cases: age band present),
    main test without New York 2026. External: both variants of the age rule (models without age, D20c,
    vs complete cases on the age band)."""
    from wall.f8f10 import n_earlier
    from wall.samples import main_rows, without_missing_temperature
    lab = pd.read_parquet(project_path("data", "labels", "labels_core.parquet"),
                          columns=[*KEYS, *EDITION, "sex", "period", "wall_smyth30", "wall_v2"])
    lab = lab[lab["period"].isin(["train", "validation", "test"])]
    core = load_base("core", [*KEYS, "person_id", "link_main", "race_date", "age_band_common"])
    lab = lab.merge(core, on=KEYS, how="left", validate="one_to_one")
    lab = lab[main_rows(lab)]
    uni = load_base("extended", ["person_id", "link_main", "race_date", *EDITION])
    uni = uni[uni["link_main"].astype(bool) & uni["person_id"].notna()].drop_duplicates(["person_id", *EDITION])
    lab["has_history"] = n_earlier(lab, uni[["person_id", "race_date", "year"]]) >= 1

    def row(item, g, positives=True):
        r = dict(item=item, editions=g[EDITION].drop_duplicates().shape[0], runners=len(g))
        r["positives_wall_smyth30"] = int(g["wall_smyth30"].sum()) if positives else None
        r["positives_wall_v2"] = int(g["wall_v2"].sum()) if positives else None
        return r
    tr, va = lab[lab["period"] == "train"], lab[lab["period"] == "validation"]
    te = lab[(lab["period"] == "test") & without_missing_temperature(lab)]
    inc = eds.loc[eds["included"], EDITION]
    x = ext.merge(inc, on=EDITION)
    x = x[x["pace_ok_full"].astype(bool)]
    x_noage, x_age = x[main_rows(x, uses_age=False)], x[main_rows(x, uses_age=True)]
    rows = [row("Training (after D24, D29)", tr),
            row("Training runners with history (M1-H, M2-H)", tr[tr["has_history"]]),
            row("Validation (after D24, D29)", va),
            row("Main test (after D24, D29, without New York 2026)", te, positives=False),
            row("H2 test population (with history)", te[te["has_history"]], positives=False),
            dict(item="External validation, models without age (D20c): D24 only", editions=len(inc),
                 runners=len(x_noage), positives_wall_smyth30=None, positives_wall_v2=None),
            dict(item="External validation, complete cases on age band (C3 applied literally)",
                 editions=x_age[EDITION].drop_duplicates().shape[0], runners=len(x_age),
                 positives_wall_smyth30=None, positives_wall_v2=None)]
    return pd.DataFrame(rows)


def main() -> int:
    cfg = load_rules()
    ext = load_base("extended", [*KEYS, *EDITION, "in_core", "pace_ok_full", "timing_verification_class",
                                 "temp_c", "sex", "finish_s", "in_strict_sample", "pace_ok_r20", "link_main",
                                 "age_band_common"])
    eds = external_editions(ext, cfg)
    out = project_path("outputs", "tables")
    rm = race_map()
    pd.DataFrame([dict(key=k, race_id=v) for k, v in rm.items()]).to_csv(out / "ext_race_map.csv", index=False)
    eds.to_csv(out / "ext_editions.csv", index=False)
    f12 = f12_external(ext, eds)
    f12.to_csv(out / "f12_selection_external_pooled.csv", index=False)
    s9 = section9_counts(eds, ext)
    s9.to_csv(out / "plan_section9_counts.csv", index=False)
    inc = eds[eds["included"]]
    print(inc[["race_id", "year", "n_rows", "n_usable", "timing_class", "temp_c"]].to_string(index=False))
    print(eds["reason"].value_counts().to_string())
    print(f12.to_string(index=False))
    print(s9.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
