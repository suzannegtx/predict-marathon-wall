"""Row rules of the main analysis samples (analysis plan v1 §2; D24, D29).

- D24: rows without published sex M/F (missing or X) are excluded in every period.
- D29 (C3): complete cases on the cold-start features: rows without `age_band_common` are excluded,
  for every model that uses the age band.
- Main test set: New York 2026 (no start temperature) is excluded for every model (plan §2).
"""
from __future__ import annotations

import pandas as pd

MAIN_SEX = ("M", "F")
NO_TEMPERATURE_EDITIONS = (("New York", 2026),)


def sex_rule(df: pd.DataFrame) -> pd.Series:
    """D24: published sex M or F."""
    return df["sex"].isin(MAIN_SEX).fillna(False).astype(bool)


def complete_cold_start(df: pd.DataFrame, uses_age: bool = True) -> pd.Series:
    """D29 (C3): complete cases on the cold-start inputs (age band when the model uses it)."""
    ok = pd.Series(True, index=df.index)
    if uses_age:
        ok &= df["age_band_common"].notna()
    return ok


def main_rows(df: pd.DataFrame, uses_age: bool = True) -> pd.Series:
    """Rows of the main sample: D24 and complete cold-start cases."""
    return sex_rule(df) & complete_cold_start(df, uses_age)


def without_missing_temperature(df: pd.DataFrame) -> pd.Series:
    """Main test set: editions without start temperature (New York 2026) removed."""
    bad = pd.Series(False, index=df.index)
    for race, year in NO_TEMPERATURE_EDITIONS:
        bad |= (df["race"] == race) & (df["year"] == year)
    return ~bad
