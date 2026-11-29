# Vendored from Project 01 (The Performance Paradox), commit 48226a2, file src/transformation/age_bands.py.
# Logic unchanged. Project 06 changes are I/O only and marked 'P06 I/O': imports, data paths,
# and removal of the command-line main() (orchestration lives in wall.data).
"""D19 age grids: map published age / age-group labels to `age_band_race` and `age_band_common`.

Each published value is first turned into an age range (lo, hi):
  numeric age                      -> (age, age)                (New York, Marine Corps, Berlin 2023+)
  NL  M35 / V40 ...                -> (35, 39) ...;  Msen/Vsen/MSR/VSR -> (18, 34)
  Berlin M30 / W35 / bare 30       -> (30, 34) ...;  H/MH/WH -> (20, 29);  juniors -> (0, 19)
  Hamburg 'M/W 45 1966-1970'       -> (45, 49);  'M/W 20 ...' and Hauptklasse -> (20, 29);  U20/JA -> (0, 19)
  Boston / Chicago / New York 'lo-hi', 'n+', '19 and under'
Then the range is assigned to the band of the race's grid that contains it entirely
(or left missing). Unrecognised labels stay missing and are counted as `stray`.
Grids are defined in config `age` (stable within a race over time).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

TOP = 120

_NL_CLASS = re.compile(r"^[MV](\d{2})$")
_DE_CLASS = re.compile(r"^[MW]?(\d{2})$")
_HH_CLASS = re.compile(r"^M\s*/\s*W\s+(\d{2})\b")
_RANGE = re.compile(r"(?:^|\s)(\d{1,2})-(\d{2})$")
_PLUS = re.compile(r"(?:^|\s)(\d{2})\+")


def build_grid(spec: dict, top_from: int) -> list[tuple[str, int, int]]:
    """Grid from config: fixed first bands, then 5-year bands up to `top_from`, then 'top_from+'."""
    bands = [tuple(b) for b in spec["fixed"]]
    for lo in range(spec["five_year_from"], top_from, 5):
        bands.append((f"{lo}-{lo + 4}", lo, lo + 4))
    bands.append((f"{top_from}+", top_from, TOP))
    return bands


def label_range(race: str, label: str | None, acfg: dict) -> tuple[float, float] | None:
    """Age range implied by one published age-group label, or None if not recognised."""
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return None
    s = str(label).strip()
    nl, de = acfg["nl_open"], acfg["de_open"]
    if race in acfg["nl_races"]:
        if s in nl["labels"]:
            return tuple(nl["range"])
        m = _NL_CLASS.match(s)
        return (int(m[1]), int(m[1]) + 4) if m else None
    if race == "Berlin":
        if s in de["labels"]:
            return tuple(de["range"])
        if s in acfg["de_junior"]["labels"]:
            return tuple(acfg["de_junior"]["range"])
        m = _DE_CLASS.match(s)
        return (int(m[1]), int(m[1]) + 4) if m else None
    if race == "Hamburg":
        if "Hauptklasse" in s or re.match(r"^MH\s*/\s*WH\b", s):
            return tuple(de["range"])
        if "U20" in s or s in acfg["de_junior"]["labels"]:
            return tuple(acfg["de_junior"]["range"])
        m = _HH_CLASS.match(s)
        if m:
            n = int(m[1])
            return tuple(de["range"]) if n == 20 else (n, n + 4)
        return None
    # US races
    if s.lower().startswith("19 and under"):
        return (0, 19)
    m = _RANGE.search(s)
    if m:
        return (int(m[1]), int(m[2]))
    m = _PLUS.search(s)
    if m:
        return (int(m[1]), TOP)
    return None


def assign(lo: np.ndarray, hi: np.ndarray, grid: list[tuple[str, int, int]]) -> np.ndarray:
    """Band label containing [lo, hi] entirely; None if none does or the range is missing."""
    out = np.full(len(lo), None, dtype=object)
    for label, blo, bhi in grid:
        m = (lo >= blo) & (hi <= bhi)
        out[m & (out == None)] = label  # noqa: E711
    return out


def age_bands(df: pd.DataFrame, acfg: dict) -> pd.DataFrame:
    """age_band_race, age_band_common and age_band_source ('numeric', 'label', 'stray', 'missing')."""
    lo = np.full(len(df), np.nan)
    hi = np.full(len(df), np.nan)
    source = np.full(len(df), "missing", dtype=object)
    age = df["age"].to_numpy(dtype="float64")
    has_age = ~np.isnan(age)
    lo[has_age], hi[has_age] = age[has_age], age[has_age]
    source[has_age] = "numeric"
    # labels: parse each distinct (race, label) once
    labels = df.loc[~has_age, ["race", "age_group"]].astype("string")
    cache = {}
    for (race, lab) in labels.drop_duplicates().itertuples(index=False):
        cache[(race, lab)] = label_range(race, None if pd.isna(lab) else lab, acfg)
    idx = np.flatnonzero(~has_age)
    for i, (race, lab) in zip(idx, labels.itertuples(index=False)):
        r = cache[(race, lab)]
        if r is not None:
            lo[i], hi[i] = r
            source[i] = "label"
        elif not pd.isna(lab):
            source[i] = "stray"
    top = acfg["top_band_from"]
    race_band = np.full(len(df), None, dtype=object)
    races = df["race"].to_numpy()
    for race, gname in acfg["race_grid"].items():
        m = races == race
        if m.any():
            race_band[m] = assign(lo[m], hi[m], build_grid(acfg["grids"][gname], top))
    common = assign(lo, hi, [tuple(b) for b in acfg["common"]])
    return pd.DataFrame({
        "age_band_race": pd.array(race_band, dtype="string"),
        "age_band_common": pd.array(common, dtype="string"),
        "age_band_source": pd.array(source, dtype="string"),
    }, index=df.index)
