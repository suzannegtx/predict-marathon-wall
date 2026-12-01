"""Model frames for the modelling phase, built once and cached on disk (row level, gitignored).

One parquet file per period (`data/cache/frame_<period>.parquet`), training and validation only; test
and external frames are built in the test session, through the guard (wall.guard). Each frame holds:
- keys and edition (feature `race` and `year`; `year` is used for the folds only, never as a feature, D28);
- targets: wall_smyth30, wall_v2, severity S (M3), the threshold surface and the wall_v2 delta grid
  (H5), as float32 (NA kept as NaN);
- the 14 cold-start features and the 7 history features (plan v1 §4), numeric in float32,
  categorical as pandas categories with the category list fixed on training rows;
- `has_history`: >= 1 strictly earlier main-linked marathon (D26), the M1-H / M2-H population.

Rows: pacing sample, D24 (sex M/F) and D29 (age band present). Field-context features (percentile
rank of t20, edition median drift) are computed on these rows (plan v1 §4, A5).

Usage:
    python -m wall.matrices            # builds missing frames
    python -m wall.matrices --rebuild
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from wall import features as FT
from wall import labels as L
from wall.config import load_labels, load_run, project_path
from wall.data import KEYS
from wall.guard import load_base_rows, load_labelled_rows
from wall.samples import complete_cold_start, main_rows

PRIMARY = ["wall_smyth30", "wall_v2"]
SURFACE = [f"surf_s{int(round(s * 100)):02d}_l{l}" for s in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40) for l in (5, 10)]
D_COLS = ["D_0_5", "D_5_10", "D_10_15", "D_15_20", "D_20_25", "D_25_30", "D_30_35", "D_35_40", "D_40_F"]
BASE_COLS = [*KEYS, "split_5km_s", "split_10km_s", "split_15km_s", "split_20km_s", "age_band_common",
             "temp_c", "person_id", "link_main", "race_date"]
CATEGORICAL = ["sex", "age_band_common", "race", "hist_prev_wall_smyth30", "hist_prev_wall_v2"]
OPEN = ("train", "validation")
NOAGE = "train_noage"           # training rows after D24 without the complete-case rule (D30i)


def delta_name(delta: float) -> str:
    return f"wall_v2_d{delta:.4f}".rstrip("0").replace(".", "")


def cache_path(period: str, cfg: dict | None = None) -> Path:
    cfg = cfg or load_run()
    return project_path(cfg["paths"]["cache_dir"], f"frame_{period}.parquet")


def _labels(periods) -> pd.DataFrame:
    cols = [*KEYS, "race", "year", "sex", *PRIMARY, "severity", *SURFACE, *D_COLS]
    return load_labelled_rows(periods, cols)


def build_frames(periods=OPEN, uses_age: bool = True, include_test: bool = False,
                 apply_sex_rule: bool = True) -> dict[str, pd.DataFrame]:
    """Model frames of `periods`. With `include_test` (session 3, behind the guard: tag and manifest),
    `periods` may be ("test",): the history universe then covers the whole release (D26, strictly
    earlier results only) and the walls of earlier editions come from every labelled period.
    `apply_sex_rule=False` keeps rows without published sex M/F (robustness R1, D35 b-prime)."""
    lab_cfg = load_labels()
    label_periods = list(dict.fromkeys([*periods, *(("train", "validation") if include_test else ())]))
    lab_all = _labels(label_periods)
    lab = lab_all[lab_all["period"].isin(periods)].reset_index(drop=True)
    base = load_base_rows("core", BASE_COLS, include_test=include_test)
    df = lab.merge(base.drop(columns="year"), on=KEYS, how="left", validate="one_to_one")
    keep = main_rows(df, uses_age=uses_age) if apply_sex_rule else complete_cold_start(df, uses_age=uses_age)
    df = df[keep].reset_index(drop=True)
    # delta grid of wall_v2 (H5, D25), gamma = gamma_factor * delta
    d = df[D_COLS]
    w = lab_cfg["wall_v2"]
    grid = {delta_name(dl): L.wall_v2(d, dl, w["gamma_factor"] * dl, lab_cfg)["wall_v2"]
            for dl in w["delta_grid"]}
    # history universe (D26): release marathons (up to the end of validation, or the whole release with
    # include_test); walls of labelled editions
    uni = load_base_rows("extended", [*KEYS, "person_id", "link_main", "race_date", "finish_s"],
                         include_test=include_test)
    uni = uni[uni["link_main"].astype(bool) & uni["person_id"].notna()]
    uni = uni.merge(lab_all[[*KEYS, *PRIMARY]], on=KEYS, how="left")
    feats = []
    for _, g in df.groupby("period", sort=False):      # field context per edition; editions sit in one period
        feats.append(pd.concat([FT.build_cold_start(g), FT.history_features(g, uni)], axis=1))
    feats = pd.concat(feats).loc[df.index]
    out = pd.concat([df[[*KEYS, "year", "period"]],
                     df[[*PRIMARY, "severity", *SURFACE]].astype("float32"),
                     pd.DataFrame(grid).astype("float32")], axis=1)
    out = pd.concat([out, feats], axis=1)
    out["has_history"] = out["hist_n_earlier"] >= 1
    return {p: out[out["period"] == p].drop(columns="period").reset_index(drop=True) for p in periods}


def finalise(frames: dict[str, pd.DataFrame], dtype: str = "float32",
             train: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Numeric features to float32; categoricals with categories fixed on training rows (`train`, or
    frames["train"] when the training frame is built in the same call)."""
    tr = frames["train"] if train is None else train
    cats = {c: sorted(tr[c].dropna().astype(str).unique()) for c in CATEGORICAL}
    reg = FT.registry()
    out = {}
    for p, f in frames.items():
        f = f.copy()
        for c in FT.history_names():
            if c not in f:                      # e.g. external frame: no history features
                continue
            if reg[c].kind == "num":
                f[c] = f[c].astype(dtype)
            else:
                v = f[c].astype("string").astype(object)
                v = v.where(f[c].notna() & v.isin(cats[c]), None)   # unseen level -> missing
                f[c] = pd.Categorical(v, categories=cats[c])
        out[p] = f
    return out


def build_and_cache(rebuild: bool = False, cfg: dict | None = None) -> dict[str, Path]:
    cfg = cfg or load_run()
    paths = {p: cache_path(p, cfg) for p in (*OPEN, NOAGE)}
    if rebuild or not all(paths[p].exists() for p in OPEN):
        frames = finalise(build_frames(OPEN), cfg["compute"]["dtype"])
        for p, f in frames.items():
            paths[p].parent.mkdir(parents=True, exist_ok=True)
            f.to_parquet(paths[p], index=False)
    if rebuild or not paths[NOAGE].exists():
        # external-validation models (no age, no race): training rows after D24 only (D30i, N1)
        f = finalise(build_frames(("train",), uses_age=False), cfg["compute"]["dtype"])["train"]
        f.to_parquet(paths[NOAGE], index=False)
    return paths


def load_frame(period: str, columns: list[str] | None = None, cfg: dict | None = None) -> pd.DataFrame:
    if period not in (*OPEN, NOAGE):
        raise ValueError(f"cached frames exist for {OPEN} only; test frames go through the guard")
    p = cache_path(period, cfg)
    if not p.exists():
        build_and_cache(cfg=cfg)
    return pd.read_parquet(p, columns=columns)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    t0 = time.perf_counter()
    paths = build_and_cache(rebuild="--rebuild" in argv)
    for p, path in paths.items():
        f = pd.read_parquet(path, columns=["year", "has_history", *PRIMARY])
        print(f"{p}: {len(f):,} rows, {f.groupby(['year']).ngroups} years, history {int(f.has_history.sum()):,}, "
              f"positives smyth30 {int(f.wall_smyth30.sum()):,}, v2 {int(f.wall_v2.sum()):,}")
    print(f"built in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
