"""Wall definitions of protocol §4.

- Smyth (2021) reference definition (§4.2): wall_smyth30 (primary), wall_smyth20 (H0, P01 parity).
- Continuous severity S (§4.3) and the threshold surface (§4.4).
- Field-normalised wall (§4.5): D18 peer groups, r, excess slowdown D, late excess M, wall_v2 with
  onset, pacing typology.
- Variants (§4.6): wall_rel, wall_felt30.

Labels are computed on full-profile pacing-usable rows (`pace_ok_full`); other rows get NA.
Peer-relative quantities expect the pacing sample (pace_ok_full rows of D16 editions) with columns
race, year, split_*km_s, finish_s; editions without a valid D18 peer grouping get NA.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from wall.config import load_labels
from wall.segments import base_pace, relative_slowdown, seg_name, segment_paces, segments

# Splits are whole seconds, so s = 0.25 exactly happens; it qualifies (s >= threshold).
# The tolerance absorbs floating-point error in p / b - 1 only.
TIE_EPS = 1e-9
EDITION = ["race", "year"]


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


def _col(prefix: str, start_km: float, geo: dict) -> str:
    """Column name of the segment starting at `start_km` (e.g. _col('D', 30, geo) = 'D_30_35')."""
    for s, e in segments(geo):
        if s == start_km:
            return f"{prefix}_{seg_name(s, e)}"
    raise KeyError(start_km)


def smyth_onset(df: pd.DataFrame, first_segment_km: float, labels: dict | None = None) -> pd.Series:
    """Start km of the first segment (>= first_segment_km) with s >= threshold; NaN if none."""
    labels = labels or load_labels()
    geo, thr = labels["geometry"], labels["smyth"]["slowdown_threshold"]
    s = relative_slowdown(df, geo)
    starts = [a for a, _ in segments(geo)]
    cols = [c for c, a in zip(s.columns, starts) if a >= first_segment_km]
    km = np.array([a for a in starts if a >= first_segment_km])
    q = s[cols].to_numpy() >= thr - TIE_EPS
    out = np.where(q.any(axis=1), km[q.argmax(axis=1)], np.nan)
    return pd.Series(out, index=df.index, name=f"onset_smyth{int(first_segment_km)}")


def severity(df: pd.DataFrame, labels: dict | None = None) -> pd.Series:
    """S_i = pace from 30 km to finish / b_i - 1 (§4.3)."""
    labels = labels or load_labels()
    geo, k = labels["geometry"], labels["severity"]["from_km"]
    pace = (df["finish_s"] - df[f"split_{k}km_s"]) / (geo["finish_km"] - k)
    return (pace / base_pace(df, geo) - 1.0).rename("severity")


def threshold_surface(df: pd.DataFrame, labels: dict | None = None) -> pd.DataFrame:
    """Smyth rule after 30 km on the grid slowdown x sustained km (§4.4); columns `surf_s{pct}_l{km}`."""
    labels = labels or load_labels()
    ts = labels["threshold_surface"]
    first = labels["smyth"]["labels"]["wall_smyth30"]["first_segment_km"]
    return pd.DataFrame({f"surf_s{round(s * 100):02d}_l{int(l)}": smyth_wall(df, first, s, l, labels)
                         for s in ts["slowdown"] for l in ts["sustained_km"]}, index=df.index)


def peer_groups(df: pd.DataFrame, labels: dict | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """D18 peer groups: per edition, the largest q in quantile_options such that every t20 quantile
    group has >= min_runners_per_group rows. Groups are cut on t20 ranks (tied t20 share a rank).

    Returns (group per row, NA if the edition has no valid q; edition table race, year, n, q, min_group)."""
    labels = labels or load_labels()
    pc = labels["peers"]
    t20 = df[f"split_{int(str(pc['reference'])[1:])}km_s"]
    group = np.full(len(df), -1, dtype="int64")
    pos = pd.RangeIndex(len(df))
    rows = []
    for key, ix in df.groupby(EDITION, sort=True).indices.items():
        r = t20.iloc[ix].rank(method="average")
        chosen, gmin = pd.NA, pd.NA
        for q in sorted(pc["quantile_options"], reverse=True):
            g = pd.qcut(r, q, labels=False, duplicates="drop")
            sizes = g.value_counts()
            if len(sizes) == q and sizes.min() >= pc["min_runners_per_group"]:
                group[pos[ix]] = g.to_numpy(dtype="int64")
                chosen, gmin = q, int(sizes.min())
                break
        rows.append(dict(race=key[0], year=key[1], n=len(ix), q=chosen, min_group=gmin))
    out = pd.Series(group, index=df.index, dtype="Int64").mask(group < 0).rename("peer_group")
    return out, pd.DataFrame(rows)


def peer_relative(df: pd.DataFrame, group: pd.Series, labels: dict | None = None) -> pd.DataFrame:
    """Field-normalised paces r_{i,k} = p_{i,k} / median of peers (same edition, same t20 group)
    (§4.5 step 1); columns `r_{a}_{b}`. Rows without a peer group get NaN."""
    labels = labels or load_labels()
    p = segment_paces(df, labels["geometry"])
    med = p.groupby([df["race"], df["year"], group], dropna=False).transform("median")
    r = p / med
    r[group.isna().to_numpy()] = np.nan
    r.columns = [c.replace("pace_", "r_", 1) for c in p.columns]
    return r


def excess_slowdown(r: pd.DataFrame, labels: dict | None = None) -> pd.DataFrame:
    """D_{i,k} = r_{i,k} / beta_i - 1, beta_i = mean r over the baseline segments (§4.5 step 2)."""
    labels = labels or load_labels()
    geo = labels["geometry"]
    base = [_col("r", k, geo) for k in labels["wall_v2"]["baseline_segments_km"]]
    d = r.div(r[base].mean(axis=1), axis=0) - 1.0
    d.columns = [c.replace("r_", "D_", 1) for c in r.columns]
    return d


def late_excess(d: pd.DataFrame, labels: dict | None = None) -> pd.Series:
    """M_i = distance-weighted mean of D over the late segments (30-35, 35-40) (§4.5 step 4)."""
    labels = labels or load_labels()
    geo = labels["geometry"]
    ks = labels["mixture"]["late_segments_km"]
    lens = {s: e - s for s, e in segments(geo)}
    w = np.array([lens[k] for k in ks])
    return pd.Series(d[[_col("D", k, geo) for k in ks]].to_numpy() @ w / w.sum(),
                     index=d.index, name="late_excess")


def wall_v2(d: pd.DataFrame, delta: float, gamma: float | None = None,
            labels: dict | None = None) -> pd.DataFrame:
    """§4.5 step 3. wall_v2 = 1 if some onset k* satisfies (1) D >= delta on every segment from k*
    to the last sustained segment (35-40), (2) D on 40-finish >= recovery_factor * delta, (3)
    D_{k*} - D_{k*-1} >= gamma. onset_v2 = earliest such k* (NaN if none). NA rows stay NA."""
    labels = labels or load_labels()
    geo, w = labels["geometry"], labels["wall_v2"]
    gamma = w["gamma_factor"] * delta if gamma is None else gamma
    starts = [a for a, _ in segments(geo)]
    last = w["sustained_until_segment_km"]
    recovery_ok = d[_col("D", starts[-1], geo)].to_numpy() >= w["recovery_factor"] * delta - TIE_EPS
    onset = np.full(len(d), np.nan)
    for k in sorted(w["onset_segments_km"], reverse=True):   # earliest k* written last, so it wins
        span = [_col("D", a, geo) for a in starts if k <= a <= last]
        prev = _col("D", starts[starts.index(k) - 1], geo)
        sustained = (d[span].to_numpy() >= delta - TIE_EPS).all(axis=1)
        abrupt = (d[_col("D", k, geo)] - d[prev]).to_numpy() >= gamma - TIE_EPS
        onset[sustained & recovery_ok & abrupt] = k
    na = d.isna().any(axis=1).to_numpy()
    wall = pd.Series(~np.isnan(onset), index=d.index).astype("boolean").mask(na)
    return pd.DataFrame({"wall_v2": wall, "onset_v2": onset}, index=d.index)


def wall_v2_steps(d: pd.DataFrame, delta: float, gamma: float | None = None,
                  labels: dict | None = None) -> pd.DataFrame:
    """wall_v2 criteria added one at a time (F5 decomposition):
    step1_magnitude   some k* with D >= delta on every segment from k* to 35-40
    step2_no_recovery step1 and D on 40-finish >= recovery_factor * delta
    step3_abrupt      step2 and the jump at that same k* >= gamma (= wall_v2)."""
    labels = labels or load_labels()
    geo, w = labels["geometry"], labels["wall_v2"]
    gamma = w["gamma_factor"] * delta if gamma is None else gamma
    starts = [a for a, _ in segments(geo)]
    last = w["sustained_until_segment_km"]
    rec = d[_col("D", starts[-1], geo)].to_numpy() >= w["recovery_factor"] * delta - TIE_EPS
    s1 = np.zeros(len(d), dtype=bool)
    s3 = np.zeros(len(d), dtype=bool)
    for k in w["onset_segments_km"]:
        span = [_col("D", a, geo) for a in starts if k <= a <= last]
        prev = _col("D", starts[starts.index(k) - 1], geo)
        sus = (d[span].to_numpy() >= delta - TIE_EPS).all(axis=1)
        abr = (d[_col("D", k, geo)] - d[prev]).to_numpy() >= gamma - TIE_EPS
        s1 |= sus
        s3 |= sus & rec & abr
    na = d.isna().any(axis=1).to_numpy()
    out = pd.DataFrame({"step1_magnitude": s1, "step2_no_recovery": s1 & rec, "step3_abrupt": s3},
                       index=d.index).astype("boolean")
    out[na] = pd.NA
    return out


def typology(d: pd.DataFrame, wall: pd.Series, delta: float, labels: dict | None = None) -> pd.Series:
    """Pacing typology (§4.5): collapse (= wall_v2), progressive_fade (D >= delta on 35-40 without
    wall_v2), steady (max D after 25 km < steady_max_factor * delta), intermediate (other)."""
    labels = labels or load_labels()
    geo = labels["geometry"]
    after25 = [c for c, (a, _) in zip(d.columns, segments(geo)) if a >= 25]
    steady = d[after25].max(axis=1) < labels["typology"]["steady_max_factor"] * delta
    fade = d[_col("D", 35, geo)] >= delta - TIE_EPS
    out = pd.Series("intermediate", index=d.index, dtype="string")
    out = out.mask(steady, "steady").mask(fade, "progressive_fade")
    out = out.mask(wall.fillna(False).astype(bool), "collapse")
    return out.mask(wall.isna()).rename("typology")


def wall_rel(df: pd.DataFrame, group: pd.Series, labels: dict | None = None) -> pd.Series:
    """(1 + S_i) / (1 + median S of peers) - 1 >= threshold (§4.6). NA without a peer group."""
    labels = labels or load_labels()
    s = severity(df, labels)
    med = s.groupby([df["race"], df["year"], group], dropna=False).transform("median")
    rel = (1 + s) / (1 + med) - 1
    out = pd.Series(rel.to_numpy() >= labels["wall_rel"]["threshold"] - TIE_EPS, index=df.index)
    return out.astype("boolean").mask(group.isna()).rename("wall_rel")


def wall_felt30(df: pd.DataFrame, labels: dict | None = None) -> pd.Series:
    """D19: segment 30-35 or 35-40 >= threshold slower than the mean of the other full 5 km segments
    (0-5 included; 40-finish excluded on both sides)."""
    labels = labels or load_labels()
    geo, f = labels["geometry"], labels["wall_felt30"]
    p = segment_paces(df, geo)
    full = [c for c, (a, e) in zip(p.columns, segments(geo)) if e - a == 5]
    hit = np.zeros(len(df), dtype=bool)
    for k in f["candidate_segments_km"]:
        c = _col("pace", k, geo)
        ref = p[[x for x in full if x != c]].mean(axis=1)
        hit |= (p[c] / ref - 1).to_numpy() >= f["threshold"] - TIE_EPS
    out = pd.Series(hit, index=df.index).astype("boolean")
    if "pace_ok_full" in df:
        out = out.mask(~df["pace_ok_full"].astype(bool))
    return out.rename("wall_felt30")


def all_labels(df: pd.DataFrame, labels: dict | None = None, delta: float | None = None,
               gamma: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every §4 label on the pacing sample. `delta` defaults to config wall_v2.delta; while that is
    null (before checkpoint 4) a value must be passed and wall_v2 / typology are provisional.
    Returns (row-level labels, edition peer-group table)."""
    labels = labels or load_labels()
    delta = labels["wall_v2"]["delta"] if delta is None else delta
    if delta is None:
        raise ValueError("wall_v2.delta is not set: pass a provisional delta")
    sm = labels["smyth"]["labels"]
    group, eds = peer_groups(df, labels)
    d = excess_slowdown(peer_relative(df, group, labels), labels)
    v2 = wall_v2(d, delta, gamma, labels)
    out = pd.concat([
        smyth_labels(df, labels),
        smyth_onset(df, sm["wall_smyth20"]["first_segment_km"], labels),
        smyth_onset(df, sm["wall_smyth30"]["first_segment_km"], labels),
        severity(df, labels), threshold_surface(df, labels),
        group, late_excess(d, labels), v2, typology(d, v2["wall_v2"], delta, labels),
        wall_rel(df, group, labels), wall_felt30(df, labels), d,
    ], axis=1)
    return out, eds
