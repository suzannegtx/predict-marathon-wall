"""Segment paces, base pace and relative slowdown (protocol §4.1).

Field-normalised paces (§4.5 step 1) are added in feasibility step 3.

Expects base-layer columns `split_{k}km_s` (k = 5 ... 40) and `finish_s`, in seconds.
Segment k runs from k km to the next split: 5 km long, 2.195 km for 40 km -> finish.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from wall.config import load_labels

# available_at_km of each quantity = end of the last segment it uses (leakage registry, step 6)


def geometry(labels: dict | None = None) -> dict:
    return (labels or load_labels())["geometry"]


def segments(geo: dict | None = None) -> list[tuple[float, float]]:
    """(start_km, end_km) of every segment: (0, 5), (5, 10), ..., (35, 40), (40, 42.195)."""
    geo = geo or geometry()
    pts = [0.0, *[float(k) for k in geo["split_km"]], float(geo["finish_km"])]
    return list(zip(pts[:-1], pts[1:]))


def seg_name(start: float, end: float) -> str:
    end_s = "F" if end % 5 else str(int(end))
    return f"{int(start)}_{end_s}"


def segment_paces(df: pd.DataFrame, geo: dict | None = None) -> pd.DataFrame:
    """Pace (s/km) of every segment, columns `pace_{start}_{end}` ('F' = finish)."""
    geo = geo or geometry()
    cols = [f"split_{k}km_s" for k in geo["split_km"]] + ["finish_s"]
    t = np.column_stack([np.zeros(len(df)), df[cols].to_numpy(dtype="float64")])
    segs = segments(geo)
    lengths = np.array([e - s for s, e in segs])
    pace = np.diff(t, axis=1) / lengths
    return pd.DataFrame(pace, index=df.index, columns=[f"pace_{seg_name(s, e)}" for s, e in segs])


def base_pace(df: pd.DataFrame, geo: dict | None = None) -> pd.Series:
    """b_i = (t_20 - t_5) / 15: mean pace over 5-20 km (first 5 km excluded, start congestion)."""
    geo = geo or geometry()
    a, b = geo["base_pace_km"]
    return ((df[f"split_{b}km_s"] - df[f"split_{a}km_s"]) / (b - a)).rename("base_pace")


def relative_slowdown(df: pd.DataFrame, geo: dict | None = None) -> pd.DataFrame:
    """s_{i,k} = p_{i,k} / b_i - 1 for every segment, columns `s_{start}_{end}`."""
    geo = geo or geometry()
    p = segment_paces(df, geo)
    s = p.div(base_pace(df, geo), axis=0) - 1.0
    s.columns = [c.replace("pace_", "s_", 1) for c in p.columns]
    return s
