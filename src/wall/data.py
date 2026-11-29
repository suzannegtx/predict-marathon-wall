"""Loading of the Pace Notes release with the Project 01 cleaning rules (vendored in wall.p01).

Samples (protocol §3.2)
  core       the 9 Project 01 core races, edition rule of Project 01 (131 editions)
  extended   every marathon split edition of the release passing the same edition rule
             (allowed verification tier, split tier = splits, coverage >= 97 % of official finishers)
Both go through the same row-level rules (vendored `transform`). The pacing sample of a set of
editions = rows with `pace_ok_full` in editions where >= 90 % of rows are `pace_ok_full` (P01 D16).

Outputs (gitignored, row level): data/base/results_core.parquet, data/base/results_extended.parquet,
data/audit/drop_reasons_{sample}.parquet.

Usage:
    python -m wall.data core|extended
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import duckdb
import pandas as pd

from wall.config import CONFIG_DIR, _load, load_paths, project_path
from wall.p01 import build_base as bb
from wall.p01.coverage_audit import edition_table
from wall.p01._io import tiers_path

KEYS = ["source_db", "id"]
EDITION = ["race", "year"]


def load_rules(paths: dict | None = None) -> dict:
    """Project 01 rules (config/p01_rules.yaml) with the data paths injected under `_paths`."""
    cfg = _load(CONFIG_DIR / "p01_rules.yaml")
    paths = paths if paths is not None else load_paths()
    cfg["_paths"] = {"core_dir": paths["pace_notes"]["core_dir"],
                     "person_ids_dir": paths["pace_notes"]["person_ids_dir"]}
    return cfg


def extended_rules(cfg: dict, exclude_core: bool = False) -> dict:
    """Rules whose race list is every marathon city of the release (source_db as in P01).

    Core cities keep their P01 race name and attributes; other cities use the city key as race name,
    with country / field unknown. All other rules are unchanged (race-specific rules such as the
    D19 age grids or the D17 Chicago imputation only apply to the races they name)."""
    s = cfg["sample"]
    tiers = pd.read_csv(tiers_path(cfg), low_memory=False, usecols=["distance", "source_db", "city"])
    cities = sorted(tiers.loc[(tiers.distance == s["distance"]) & (tiers.source_db == s["source_db"]),
                              "city"].dropna().unique())
    core = {r["city_key"]: r for r in s["core_races"]}
    races = [] if exclude_core else list(s["core_races"])
    races += [{"race": c, "city_key": c, "country": pd.NA, "field": "unknown"}
              for c in cities if c not in core]
    out = copy.deepcopy(cfg)
    out["sample"]["core_races"] = races
    out["sample"]["optional_races"] = []
    return out


def edition_status(cfg: dict) -> pd.DataFrame:
    """Edition table of the P01 rule for the races in `cfg` (one row per edition, `included` flag)."""
    return edition_table(cfg)


def build(cfg: dict, con: duckdb.DuckDBPyConnection | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract + vendored row-level transform. Returns (kept rows, dropped-row audit)."""
    con = con or duckdb.connect()
    raw = bb.extract(cfg, con)
    if raw.duplicated(KEYS).any():
        raise ValueError("duplicate (source_db, id) after joins")
    return bb.transform(raw, cfg)


def edition_pacing(kept: pd.DataFrame, cfg: dict, flag: str = "pace_ok_full") -> pd.DataFrame:
    """Per edition: rows, rows usable for `flag`, share, and the D16 pass (share >= threshold).

    Internal quantity: under D13 it is reported only pooled across editions (or as the names of
    editions failing the rule)."""
    thr = cfg["pacing"]["edition_min_usable_share"]
    g = kept.groupby(EDITION, as_index=False).agg(n_rows=(flag, "size"), n_usable=(flag, "sum"))
    g["usable_share"] = g["n_usable"] / g["n_rows"]
    g["d16_pass"] = g["usable_share"] >= thr
    return g


def pacing_sample(kept: pd.DataFrame, cfg: dict, flag: str = "pace_ok_full") -> pd.DataFrame:
    """Rows usable for `flag` in editions passing D16 (protocol §3.2 pacing sample)."""
    ed = edition_pacing(kept, cfg, flag)
    ok = ed.loc[ed["d16_pass"], EDITION]
    return kept[kept[flag]].merge(ok, on=EDITION, how="inner")


def base_path(sample: str) -> Path:
    return project_path("data", "base", f"results_{sample}.parquet")


def load_base(sample: str = "core", columns: list[str] | None = None) -> pd.DataFrame:
    p = base_path(sample)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python -m wall.data {sample}`")
    return pd.read_parquet(p, columns=columns)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    sample = argv[0] if argv else "core"
    cfg = load_rules()
    if sample == "core":
        kept, dropped = build(cfg)
    elif sample == "extended":
        # core and non-core races in two passes (memory); every rule works within a race
        parts = [build(cfg), build(extended_rules(cfg, exclude_core=True))]
        core_races = {r["race"] for r in cfg["sample"]["core_races"]}
        kept = pd.concat([p[0] for p in parts], ignore_index=True)
        dropped = pd.concat([p[1] for p in parts], ignore_index=True)
        kept["in_core"] = kept["race"].isin(core_races)
    else:
        print("usage: python -m wall.data core|extended", file=sys.stderr)
        return 2
    base, audit = project_path("data", "base"), project_path("data", "audit")
    base.mkdir(parents=True, exist_ok=True)
    audit.mkdir(parents=True, exist_ok=True)
    kept.to_parquet(base_path(sample), index=False)
    dropped.to_parquet(audit / f"drop_reasons_{sample}.parquet", index=False)
    print(f"{sample}: kept {len(kept):,} rows, dropped {len(dropped):,}, "
          f"editions {kept.groupby(EDITION).ngroups}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
