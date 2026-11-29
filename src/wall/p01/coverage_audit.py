# Vendored from Project 01 (The Performance Paradox), commit 48226a2, file src/audit/coverage_audit.py.
# Logic unchanged. Project 06 changes are I/O only and marked 'P06 I/O': imports, data paths,
# and removal of the command-line main() (orchestration lives in wall.data).
"""Edition-level coverage audit (protocol §3.2).

Applies the edition inclusion rule from config to EDITION-TIERS.csv and writes:
  data/analytics/audit/editions_core.csv      one row per core-race edition, with `included`
  data/analytics/audit/coverage_summary.csv   one row per race

Usage:
    python -m src.audit.coverage_audit [--optional]   # --optional adds Spain
"""
from __future__ import annotations

import pandas as pd

from ._io import tiers_path  # P06 I/O


def edition_table(cfg: dict, include_optional: bool = False) -> pd.DataFrame:
    s = cfg["sample"]
    tiers = pd.read_csv(tiers_path(cfg), low_memory=False)  # P06 I/O
    m = tiers[(tiers.distance == s["distance"]) & (tiers.source_db == s["source_db"])].copy()

    races = list(s["core_races"]) + (list(s["optional_races"]) if include_optional else [])
    meta = pd.DataFrame(races)
    ed = meta.merge(m, left_on="city_key", right_on="city", how="inner", validate="one_to_many")

    ed["coverage"] = ed.n_records / ed.official_finishers
    ed["included"] = (
        ed.verification_tier.isin(s["allowed_tiers"])
        & (ed.split_tier == s["require_split_tier"])
        & (ed.coverage >= s["min_coverage_vs_official"])
    )
    reasons = []
    for _, r in ed.iterrows():
        if r.included:
            reasons.append("")
        elif r.verification_tier not in s["allowed_tiers"]:
            reasons.append(f"tier={r.verification_tier}")
        elif r.split_tier != s["require_split_tier"]:
            reasons.append(f"split_tier={r.split_tier}")
        else:
            reasons.append(f"coverage={r.coverage:.3f}")
    ed["exclusion_reason"] = reasons
    flags = {(f["race"], f["year"]): f["reason"] for f in s.get("flagged_editions", [])}
    ed["flag"] = [flags.get((r, int(y)), "") for r, y in zip(ed.race, ed.year)]
    return ed.sort_values(["country", "race", "year"]).reset_index(drop=True)


def summarise(ed: pd.DataFrame) -> pd.DataFrame:
    inc = ed[ed.included]
    out = inc.groupby(["country", "race"], sort=False).agg(
        editions=("year", "size"),
        first_year=("year", "min"),
        last_year=("year", "max"),
        pre_2017=("year", lambda y: int((y < 2017).sum())),
        rows=("n_records", "sum"),
        years=("year", lambda y: ",".join(str(int(v)) for v in sorted(y))),
    )
    return out.reset_index()

# P06 I/O: main() removed (orchestration in wall.data).
