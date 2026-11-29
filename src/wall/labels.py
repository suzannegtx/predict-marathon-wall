"""Wall definitions of protocol §4.

Implemented so far (feasibility step 1, F1 parity): the Smyth (2021) reference definition (§4.2).
Severity, threshold surface, wall_v2 and the other variants follow in step 3.

Labels are computed on full-profile pacing-usable rows (`pace_ok_full`); other rows get NA.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from wall.config import load_labels
from wall.segments import relative_slowdown, segments

# Splits are whole seconds, so s = 0.25 exactly happens; it qualifies (s >= threshold).
# The tolerance absorbs floating-point error in p / b - 1 only.
TIE_EPS = 1e-9


def smyth_wall(df: pd.DataFrame, first_segment_km: float, threshold: float | None = None,
               min_km: float | None = None, labels: dict | None = None) -> pd.Series:
    """Smyth (2021): cumulated length of segments starting at >= `first_segment_km` with
    s_{i,k} >= threshold is >= min_km. Returns a nullable boolean Series (NA if not pace_ok_full)."""
    labels = labels or load_labels()
    sm, geo = labels["smyth"], labels["geometry"]
    if sm["accumulation"] != "cumulated":
        raise NotImplementedError(f"accumulation={sm['accumulation']!r}")
    threshold = sm["slowdown_threshold"] if threshold is None else threshold
    min_km = sm["min_sustained_km"] if min_km is None else min_km
    segs = [(s, e) for s, e in segments(geo) if s >= first_segment_km]
    s = relative_slowdown(df, geo)
    cols = [c for c, (a, _) in zip(s.columns, segments(geo)) if a >= first_segment_km]
    lengths = np.array([e - a for a, e in segs])
    qualifies = s[cols].to_numpy() >= threshold - TIE_EPS
    km = (qualifies * lengths).sum(axis=1)
    out = pd.Series(km >= min_km - TIE_EPS, index=df.index).astype("boolean")
    if "pace_ok_full" in df:
        out = out.mask(~df["pace_ok_full"].astype(bool))
    return out


def smyth_labels(df: pd.DataFrame, labels: dict | None = None) -> pd.DataFrame:
    """Every Smyth label named in config `smyth.labels` (wall_smyth30, wall_smyth20)."""
    labels = labels or load_labels()
    return pd.DataFrame({name: smyth_wall(df, spec["first_segment_km"], labels=labels)
                         for name, spec in labels["smyth"]["labels"].items()}, index=df.index)
