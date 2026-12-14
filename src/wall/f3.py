"""Feasibility step 3: F3 (labels), F4 (peer groups), F7 (onset and course), protocol §10.

Labels are computed for every edition of the core pacing sample (needed later), but every table
here describes TRAINING editions only (session plan step 3; D21: label validity checks and
label-parameter work use training editions). Peer-group counts (q per edition) are construction
QA and cover every period.

wall_v2 needs delta from the mixture (F5, checkpoint 4). Until labels.yaml is frozen, wall_v2 and
the typology use the PROVISIONAL delta = mixture.fallback_delta (D17 fallback, 0.25) and
gamma = gamma_factor * delta; every table that depends on them says so.

Small cells: positives or rows in (0, 10) are suppressed (D12).

Outputs: data/labels/labels_core.parquet (row level, gitignored); outputs/tables/f3_*.csv, f4_*.csv,
f7_*.csv (aggregates).

Usage:
    python -m wall.f3 [--tables-only | --h0]
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from wall import labels as L
from wall.config import load_labels, project_path
from wall.data import EDITION, KEYS, load_base, load_rules, pacing_sample
from wall.feasibility import MIN_CELL, period, suppress
from wall.segments import relative_slowdown, seg_name, segment_paces, segments

BINARY = ["wall_smyth30", "wall_smyth20", "wall_v2", "wall_rel", "wall_felt30"]
PROVISIONAL = ["wall_v2"]
BASE_COLS = [*KEYS, "race", "year", "sex", "pace_ok_full", "finish_s",
             *[f"split_{k}km_s" for k in (5, 10, 15, 20, 25, 30, 35, 40)]]


def provisional_delta(labels: dict) -> tuple[float, float, bool]:
    """(delta, gamma, provisional?) for wall_v2."""
    d = labels["wall_v2"]["delta"]
    if d is not None:
        g = labels["wall_v2"]["gamma"]
        return d, (g if g is not None else labels["wall_v2"]["gamma_factor"] * d), False
    d = labels["mixture"]["fallback_delta"]
    return d, labels["wall_v2"]["gamma_factor"] * d, True


def build(labels: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Core pacing sample with every label, and the edition peer-group table."""
    labels = labels or load_labels()
    ps = pacing_sample(load_base("core", BASE_COLS), load_rules())
    delta, gamma, _ = provisional_delta(labels)
    lab, eds = L.all_labels(ps, labels, delta=delta, gamma=gamma)
    out = pd.concat([ps[[*KEYS, *EDITION, "sex", "split_20km_s", "finish_s"]], lab,
                     relative_slowdown(ps, labels["geometry"]), segment_paces(ps, labels["geometry"])], axis=1)
    out["period"] = period(out["year"])
    # t20 decile within edition (V6 / F3 breakdown); 0 = fastest
    out["t20_decile"] = (out.groupby(EDITION)["split_20km_s"]
                         .transform(lambda s: pd.qcut(s.rank(method="average"), 10, labels=False)))
    eds["period"] = period(eds["year"])
    return out, eds


def prevalence(df: pd.DataFrame, by: list[str], cols: list[str] = BINARY) -> pd.DataFrame:
    """Rows, positives and prevalence of each binary label by `by`; small cells suppressed."""
    rows = []
    for key, g in df.groupby(by, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        for c in cols:
            v = g[c].dropna()
            n, k = len(v), int(v.sum())
            rows.append({**dict(zip(by, key)), "label": c, "n": n, "positives": k,
                         "prevalence": k / n if n else np.nan})
    out = pd.DataFrame(rows)
    small = ((out["positives"] > 0) & (out["positives"] < MIN_CELL)) | ((out["n"] > 0) & (out["n"] < MIN_CELL))
    out["prevalence"] = out["prevalence"].mask(small).round(4)
    out = suppress(out, ["positives", "n"])
    out["provisional_delta"] = out["label"].isin(PROVISIONAL)
    return out


def wide(prev: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    w = prev.pivot(index=by, columns="label", values="prevalence")
    n = prev[prev["label"] == "wall_smyth30"].set_index(by)["n"].rename("n")
    return w[[c for c in BINARY if c in w.columns]].join(n).reset_index()


def h0(train: pd.DataFrame) -> pd.DataFrame:
    """H0 consistency check: wall_smyth20 by sex vs Smyth (2021): 28 % men, 17 % women."""
    p = prevalence(train[train["sex"].isin(["M", "F"])], ["sex"], ["wall_smyth20", "wall_smyth30"])
    p["published_smyth2021"] = p.apply(
        lambda r: {"M": 0.28, "F": 0.17}[r["sex"]] if r["label"] == "wall_smyth20" else np.nan, axis=1)
    return p


def returning_flag(rows: pd.DataFrame, universe: pd.DataFrame, max_year: int | None = None) -> pd.Series:
    """True if the row has a main link (high / high_elite) and the same person has a main-linked row
    in at least one OTHER edition of `universe` (optionally editions <= max_year only)."""
    u = universe[universe["link_main"].astype(bool) & universe["person_id"].notna()]
    if max_year is not None:
        u = u[u["year"] <= max_year]
    n_ed = u.drop_duplicates(["person_id", *EDITION]).groupby("person_id").size()
    linked = rows["link_main"].astype(bool) & rows["person_id"].notna()
    n = rows["person_id"].map(n_ed).fillna(0)
    return (linked & (n >= 2)).rename("returning")


def h0_returning(train: pd.DataFrame) -> pd.DataFrame:
    """H0 (a): wall_smyth20 by sex for returning runners vs the others (Smyth 2021 used returners).
    Expects columns sex, wall_smyth20 and one boolean column per returning definition."""
    defs = [c for c in train.columns if c.startswith("returning")]
    t = train[train["sex"].isin(["M", "F"])]
    out = [prevalence(t.assign(group=np.where(t[d], "returning", "other"), definition=d),
                      ["definition", "group", "sex"], ["wall_smyth20"]) for d in defs]
    return pd.concat(out, ignore_index=True).drop(columns="provisional_delta")


def h0_race_sex(train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """H0 (b): wall_smyth20 by race x sex, and by sex with equal weight per race."""
    t = train[train["sex"].isin(["M", "F"])]
    rs = prevalence(t, ["race", "sex"], ["wall_smyth20"]).drop(columns="provisional_delta")
    raw = t.groupby(["sex", "race"])["wall_smyth20"].mean()          # unsuppressed, for the mean only
    eq = raw.groupby("sex").agg(races="size", prevalence_equal_race_weight="mean")
    pooled = t.groupby("sex")["wall_smyth20"].mean().rename("prevalence_pooled")
    eq = eq.join(pooled).reset_index()
    eq["published_smyth2021"] = eq["sex"].map({"M": 0.28, "F": 0.17})
    return {"f3_h0_race_sex_train": rs, "f3_h0_equal_race_weight_train": eq.round(4)}


def missing_sex_by_edition(kept: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rows without published sex per edition (finisher rows and pacing-sample rows), all periods.
    Data-quality count (D21); cells < 10 suppressed."""
    ps = pacing_sample(kept, cfg)
    a = kept.groupby(EDITION).agg(rows=("sex", "size"), rows_sex_missing=("sex", lambda s: int(s.isna().sum())))
    b = ps.groupby(EDITION).agg(pacing_rows=("sex", "size"),
                                pacing_sex_missing=("sex", lambda s: int(s.isna().sum())))
    out = a.join(b).reset_index()
    out["period"] = period(out["year"])
    out = out[out[["rows_sex_missing", "pacing_sex_missing"]].fillna(0).sum(axis=1) > 0]
    from wall.privacy import protect_missing_sex          # D38: secondary suppression
    return protect_missing_sex(suppress(out, ["rows_sex_missing", "pacing_sex_missing"]))


def peer_tables(eds: pd.DataFrame, lab: pd.DataFrame, seed: int = 0) -> dict[str, pd.DataFrame]:
    """F4: q per edition (all periods, counts), group sizes and split-half stability of peer medians
    (training editions)."""
    qd = (eds.assign(q=eds["q"].astype("string").fillna("none"))
          .groupby(["period", "q"], as_index=False).size().rename(columns={"size": "editions"}))
    excluded = eds.loc[eds["q"].isna(), [*EDITION, "period"]].assign(rule="D18: no q in {10, 5, 4} with >= 200 per group")
    tr = eds[eds["period"] == "train"]
    sizes = tr["min_group"].astype("float").describe(percentiles=[0.1, 0.5, 0.9])
    sizes = sizes[["count", "min", "10%", "50%", "90%", "max"]].rename("smallest_group_per_edition").to_frame().T
    # split-half stability: per edition x group x segment, |median(half A) - median(half B)| / median(all)
    t = lab[(lab["period"] == "train") & lab["peer_group"].notna()]
    rng = np.random.default_rng(seed)
    half = rng.integers(0, 2, len(t))
    p_cols = [c for c in t.columns if c.startswith("pace_")]
    keys = [t["race"], t["year"], t["peer_group"]]
    m_all = t[p_cols].groupby(keys).median()
    m_a = t[p_cols][half == 0].groupby([k[half == 0] for k in keys]).median()
    m_b = t[p_cols][half == 1].groupby([k[half == 1] for k in keys]).median()
    rel = ((m_a - m_b).abs() / m_all).stack()
    stab = rel.describe(percentiles=[0.5, 0.9, 0.99])[["count", "50%", "90%", "99%", "max"]]
    stab = stab.rename("split_half_rel_diff_peer_median_pace").to_frame().T
    return {"f4_peer_q_by_period": qd, "f4_peer_excluded_editions": excluded,
            "f4_peer_group_sizes_train": sizes.round(1), "f4_peer_median_stability_train": stab.round(5)}


def onset_tables(train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """F7: onset distribution by race among walls (wall_smyth20 onset, wall_v2 onset)."""
    out = []
    for lab_col, onset_col in [("wall_smyth20", "onset_smyth20"), ("wall_smyth30", "onset_smyth30"),
                               ("wall_v2", "onset_v2")]:
        w = train[train[lab_col].fillna(False).astype(bool)]
        c = w.groupby(["race", onset_col]).size().rename("n").reset_index()
        c["share"] = c["n"] / c.groupby("race")["n"].transform("sum")
        c = c.rename(columns={onset_col: "onset_km"}).assign(label=lab_col)
        out.append(c)
    t = pd.concat(out, ignore_index=True)
    t["share"] = t["share"].mask(t["n"] < MIN_CELL).round(4)
    t = suppress(t, ["n"])
    t["provisional_delta"] = t["label"].isin(PROVISIONAL)
    return {"f7_onset_by_race_train": t[["label", "race", "onset_km", "n", "share", "provisional_delta"]]}


def course_tables(train: pd.DataFrame, delta: float) -> dict[str, pd.DataFrame]:
    """F7 hilly-segment artefacts: per race x segment after 20 km, before (s, absolute) and after
    (D, field-normalised) normalisation: median and share of segments above 0.25 / delta."""
    rows = []
    for (a, e) in segments():
        if a < 20:
            continue
        n = seg_name(a, e)
        g = train.groupby("race").agg(median_s=(f"s_{n}", "median"), median_D=(f"D_{n}", "median"),
                                      share_s_ge_025=(f"s_{n}", lambda x: (x >= 0.25).mean()),
                                      share_D_ge_delta=(f"D_{n}", lambda x: (x.dropna() >= delta).mean()))
        rows.append(g.reset_index().assign(segment=n))
    t = pd.concat(rows, ignore_index=True)
    return {"f7_segment_slowdown_by_race_train": t[["race", "segment", "median_s", "median_D",
                                                    "share_s_ge_025", "share_D_ge_delta"]].round(4)}


def tables(lab: pd.DataFrame, eds: pd.DataFrame, labels: dict | None = None) -> dict[str, pd.DataFrame]:
    labels = labels or load_labels()
    delta, gamma, prov = provisional_delta(labels)
    train = lab[lab["period"] == "train"]
    out = {
        "f3_prevalence_by_race_train": wide(prevalence(train, ["race"]), ["race"]),
        "f3_prevalence_by_edition_train": wide(prevalence(train, EDITION), EDITION),
        "f3_prevalence_by_sex_train": wide(prevalence(train[train["sex"].isin(["M", "F"])], ["sex"]), ["sex"]),
        "f3_prevalence_by_t20_decile_train": wide(prevalence(train, ["t20_decile"]), ["t20_decile"]),
        "f3_prevalence_pooled_train": prevalence(train.assign(all="train"), ["all"]).drop(columns="all"),
        "f3_h0_train": h0(train),
    }
    surf = [c for c in lab.columns if c.startswith("surf_")]
    out["f3_threshold_surface_train"] = prevalence(train.assign(all="train"), ["all"], surf).drop(
        columns=["all", "provisional_delta"])
    ty = train["typology"].value_counts(dropna=False).rename_axis("typology").rename("n").reset_index()
    ty["share"] = (ty["n"] / ty["n"].sum()).round(4)
    out["f3_typology_train"] = ty.assign(provisional_delta=prov)
    sev = train[["severity", "late_excess"]].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.99]).T
    out["f3_severity_train"] = sev.drop(columns=["mean", "std"]).round(4).reset_index(names="quantity")
    out.update(peer_tables(eds, lab))
    out.update(onset_tables(train))
    out.update(course_tables(train, delta))
    out["f3_parameters_used"] = pd.DataFrame([dict(delta=delta, gamma=gamma, provisional=prov,
                                                   source="mixture.fallback_delta (D17)" if prov else "labels.yaml")])
    return out


def followup_tables() -> dict[str, pd.DataFrame]:
    """Checkpoint-3 follow-up: H0 (a) returning runners, H0 (b) race x sex and equal race weight
    (training editions), and missing published sex per edition (all periods, data-quality count)."""
    lab = pd.read_parquet(project_path("data", "labels", "labels_core.parquet"),
                          columns=[*KEYS, *EDITION, "sex", "period", "wall_smyth20"])
    train = lab[lab["period"] == "train"]
    core = load_base("core", [*KEYS, *EDITION, "person_id", "link_main"])
    ext = load_base("extended", [*EDITION, "person_id", "link_main"])
    train = train.merge(core[[*KEYS, "person_id", "link_main"]], on=KEYS, how="left", validate="one_to_one")
    train["returning_release"] = returning_flag(train, ext)
    train["returning_release_le2019"] = returning_flag(train, ext, 2019)
    train["returning_core"] = returning_flag(train, core)
    out = {"f3_h0_returning_train": h0_returning(train), **h0_race_sex(train)}
    out["f3_h0_returning_share_train"] = (train[[c for c in train.columns if c.startswith("returning")]]
                                          .mean().rename_axis("definition").rename("share").reset_index().round(4))
    out["f12_missing_sex_by_edition"] = missing_sex_by_edition(
        load_base("core", [*EDITION, "sex", "pace_ok_full"]), load_rules())
    return out


def main(argv: list[str] | None = None) -> int:
    import sys
    argv = sys.argv[1:] if argv is None else argv
    labels = load_labels()
    d = project_path("data", "labels")
    if "--h0" in argv:
        for name, t in followup_tables().items():
            t.to_csv(project_path("outputs", "tables", f"{name}.csv"), index=False)
            print(f"{name}: {len(t)} rows")
        return 0
    if "--tables-only" in argv:
        lab = pd.read_parquet(d / "labels_core.parquet")
        eds = pd.read_parquet(d / "peer_groups_core.parquet")
    else:
        lab, eds = build(labels)
        d.mkdir(parents=True, exist_ok=True)
        lab.to_parquet(d / "labels_core.parquet", index=False)
        eds.to_parquet(d / "peer_groups_core.parquet", index=False)
    out = project_path("outputs", "tables")
    for name, t in tables(lab, eds, labels).items():
        t.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(t)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
