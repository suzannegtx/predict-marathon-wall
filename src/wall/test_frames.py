"""Test and external-validation frames (session 3), built only behind the test guard.

Both builders call `wall.guard.assert_test_access()` first: the tag `p06-models-frozen` must exist and
every model hash must match models/manifest.json.

- Core test frame (`frame_test`): the 26 test editions after D24 and D29, with the same features as the
  training frame (wall.matrices.build_frames). History (D26) uses the whole release, strictly earlier
  results only; walls of earlier editions come from every labelled period. Column `in_main_test` marks the
  main test set of plan v1 §2 (New York 2026 excluded: no start temperature).
- External frame (`frame_external`): the 18 external editions of plan v1 §9 (outputs/tables/
  ext_editions.csv, `included`). Labels are computed with the frozen config/labels.yaml on each edition's
  pacing sample, exactly as for the core editions (wall.f3.build); then D24 (no D29: the external models
  have no age feature, D20c); field-context features on these rows. `race_id` is the mapped race name.

Frames are row level and stay in data/cache/ (gitignored).
"""
from __future__ import annotations

import pandas as pd

from wall import features as FT
from wall import labels as L
from wall.config import load_labels, load_run, project_path
from wall.data import KEYS, load_base, load_rules, pacing_sample
from wall.external import map_races
from wall.f3 import BASE_COLS as F3_BASE_COLS
from wall.guard import assert_test_access
from wall.matrices import PRIMARY, SURFACE, build_frames, cache_path, delta_name, finalise, load_frame
from wall.samples import main_rows, without_missing_temperature

FEATURE_BASE = ["age_band_common", "temp_c", "person_id", "link_main", "race_date"]


def build_test_frame(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_run()
    assert_test_access()
    raw = build_frames(("test",), uses_age=True, include_test=True)["test"]
    train = load_frame("train", cfg=cfg)
    f = finalise({"test": raw}, cfg["compute"]["dtype"], train=train)["test"]
    f["in_main_test"] = without_missing_temperature(
        pd.DataFrame({"race": f["race"].astype(str), "year": f["year"]})).to_numpy()
    return f


def external_edition_list() -> pd.DataFrame:
    e = pd.read_csv(project_path("outputs", "tables", "ext_editions.csv"))
    return e[e["included"]][["race", "year", "race_id", "temp_c"]].reset_index(drop=True)


def build_external_frame(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_run()
    assert_test_access()
    labels = load_labels()
    eds = external_edition_list()
    base = load_base("extended", list(dict.fromkeys([*F3_BASE_COLS, *FEATURE_BASE])))
    base = base.merge(eds[["race", "year"]], on=["race", "year"], how="inner")
    ps = pacing_sample(base, load_rules()).reset_index(drop=True)
    lab, _ = L.all_labels(ps, labels)                       # frozen delta and gamma (D25)
    df = pd.concat([ps, lab[[*PRIMARY, "severity", *SURFACE]]], axis=1)
    df = df[main_rows(df, uses_age=False)].reset_index(drop=True)
    feats = FT.build_cold_start(df)
    out = pd.concat([df[[*KEYS, "year"]], df[[*PRIMARY, "severity"]].astype("float32"), feats], axis=1)
    out["race_id"] = map_races(df).to_numpy()
    train = load_frame("train", cfg=cfg)
    return finalise({"external": out}, cfg["compute"]["dtype"], train=train)["external"]


def build_and_cache(cfg: dict | None = None, rebuild: bool = False) -> dict[str, object]:
    cfg = cfg or load_run()
    paths = {p: cache_path(p, cfg) for p in ("test", "external")}
    if rebuild or not paths["test"].exists():
        build_test_frame(cfg).to_parquet(paths["test"], index=False)
    if rebuild or not paths["external"].exists():
        build_external_frame(cfg).to_parquet(paths["external"], index=False)
    return paths


def load_test_frame(name: str, columns: list[str] | None = None, cfg: dict | None = None) -> pd.DataFrame:
    """Cached test or external frame; the guard is checked on every load."""
    if name not in ("test", "external"):
        raise ValueError(name)
    assert_test_access()
    p = cache_path(name, cfg)
    if not p.exists():
        build_and_cache(cfg)
    return pd.read_parquet(p, columns=columns)


def counts() -> pd.DataFrame:
    """Counts only (plan v1 §9 check): editions and runners; no label statistic."""
    t = load_test_frame("test", ["race", "year", "has_history", "in_main_test"])
    m = t[t["in_main_test"]]
    x = load_test_frame("external", ["race_id", "year"])
    rows = [dict(item="Main test (after D24, D29, without New York 2026)",
                 editions=m.groupby(["race", "year"], observed=True).ngroups, runners=len(m)),
            dict(item="H2 test population (with history)",
                 editions=m[m.has_history].groupby(["race", "year"], observed=True).ngroups,
                 runners=int(m.has_history.sum())),
            dict(item="Core test, all editions (with New York 2026)",
                 editions=t.groupby(["race", "year"], observed=True).ngroups, runners=len(t)),
            dict(item="External validation (D24 applied)",
                 editions=x.groupby(["race_id", "year"]).ngroups, runners=len(x))]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys
    build_and_cache(rebuild="--rebuild" in sys.argv[1:])
    print(counts().to_string(index=False))
