"""F2 — non-finishers: rows of included editions with a valid 20 km split and no valid finish.

Candidates are rows dropped by the Project 01 row rules for a non-finish reason:
  qa:no_finish_time, finish_missing_or_unparsable, qa:finish_zero        no finish published
  pending:sportstats_nonfinish_status                                    published DNF / DQ status
  qa:finish_equals_earlier_split                                          DNF recorded as a finish
Other drop reasons (finish out of bounds, faster than the world record, wheelchair...) are not
non-finishers. A 20 km split is valid if parsed, not the 00:00:00 placeholder, and every present
split up to 20 km is strictly increasing. The last valid split gives the stop location.

Only counts are produced. D13 exception (a): counts per edition are allowed; no pacing metric of
non-finishers by edition or year. Row-level intermediate data stay in memory.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from wall.p01.build_base import SPLIT_COLS, SPLIT_KM, parse_hms

NONFINISH_REASONS = {
    "qa:no_finish_time": "no_finish",
    "finish_missing_or_unparsable": "no_finish",
    "qa:finish_zero": "no_finish",
    "pending:sportstats_nonfinish_status": "published_dnf_dq",
    "qa:finish_equals_earlier_split": "finish_equals_split",
}


def fetch_dropped_splits(dropped: pd.DataFrame, core_dir: str,
                         con: duckdb.DuckDBPyConnection | None = None) -> pd.DataFrame:
    """Split strings of the dropped rows, joined on (source_db, id) from race_records."""
    con = con or duckdb.connect()
    con.register("dr", dropped[["source_db", "id", "race", "year", "drop_reason"]])
    cols = ", ".join(f"r.{c}" for c in SPLIT_COLS)
    return con.execute(f"""
        SELECT dr.source_db, dr.id, dr.race, dr.year, dr.drop_reason, {cols}
        FROM dr JOIN read_parquet('{core_dir}/race_records.parquet') r
          ON r.distance = 'marathon' AND r.source_db = dr.source_db AND r.id = dr.id
    """).df()


def classify(df: pd.DataFrame, placeholder: str = "00:00:00") -> pd.DataFrame:
    """Add nonfinish_kind, valid_t20 and last_split_km to dropped rows with split strings."""
    out = df[["race", "year", "drop_reason"]].copy()
    out["nonfinish_kind"] = df["drop_reason"].map(NONFINISH_REASONS).astype("string")
    t = np.column_stack([parse_hms(df[c], placeholder).to_numpy() for c in SPLIT_COLS])
    upto20 = t[:, : SPLIT_KM.index(20) + 1]
    ordered = np.ones(len(df), dtype=bool)
    last = np.zeros(len(df))
    for j in range(upto20.shape[1]):
        x = upto20[:, j]
        ok = ~np.isnan(x)
        ordered &= ~(ok & (x <= last))
        last = np.where(ok, x, last)
    out["valid_t20"] = ~np.isnan(upto20[:, -1]) & ordered
    km = np.array(SPLIT_KM, dtype=float)
    present = ~np.isnan(t)
    out["last_split_km"] = np.where(present.any(axis=1), km[np.where(present, np.arange(len(km)), -1).max(axis=1)], 0.0)
    return out


def nonfinisher_rows(classified: pd.DataFrame) -> pd.DataFrame:
    """Rows with a non-finish reason and a valid 20 km split."""
    return classified[classified["nonfinish_kind"].notna() & classified["valid_t20"]]


def counts_by_edition(nf: pd.DataFrame, editions: pd.DataFrame) -> pd.DataFrame:
    """Non-finisher counts per edition and kind (D13 exception a), every included edition listed."""
    c = nf.groupby(["race", "year", "nonfinish_kind"]).size().unstack(fill_value=0)
    c["total"] = c.sum(axis=1)
    out = editions[["race", "year"]].drop_duplicates().merge(c.reset_index(), on=["race", "year"], how="left")
    num = [x for x in out.columns if x not in ("race", "year")]
    out[num] = out[num].fillna(0).astype(int)
    return out.sort_values(["race", "year"]).reset_index(drop=True)


def stop_location(nf: pd.DataFrame) -> pd.Series:
    """Pooled count of non-finishers by last valid split (km), all editions pooled."""
    return nf["last_split_km"].value_counts().sort_index().rename("n")
