"""Feasibility step 5: F8 (splits), F9 (history coverage), F10 (weather), protocol §10.

Counts only (data-quality checks, allowed on every period by D21). No model and no performance.
Labels come from data/labels/labels_core.parquet built with the frozen labels.yaml (D25: delta 0.25).

F8  editions, runners, positives and prevalence per period x race for wall_smyth30 and wall_v2;
    leave-one-race-out viability (>= min_positives_per_held_out_race positives in each held-out race).
F9  share of runners with >= 1 strictly earlier marathon in the release under a main link
    (high / high_elite), by period and race; universe = extended base (every marathon edition of the
    release passing the P01 rules), "earlier" = earlier race date.
F10 start-hour temperature (temp_c) available per pacing edition.

Outputs: outputs/tables/f8_*.csv, f9_*.csv, f10_*.csv.

Usage:
    python -m wall.f8f10
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from wall.config import load_splits, project_path
from wall.data import EDITION, KEYS, load_base
from wall.feasibility import MIN_CELL, suppress

F8_LABELS = ["wall_smyth30", "wall_v2"]
PERIODS = ["train", "validation", "test"]


def load_labelled() -> pd.DataFrame:
    lab = pd.read_parquet(project_path("data", "labels", "labels_core.parquet"),
                          columns=[*KEYS, *EDITION, "sex", "period", *F8_LABELS])
    return lab[lab["period"].isin(PERIODS)]


def split_counts(lab: pd.DataFrame) -> pd.DataFrame:
    """Per period x race (and period totals): editions, runners, positives and prevalence per label."""
    def agg(g: pd.DataFrame) -> dict:
        out = dict(editions=g[EDITION].drop_duplicates().shape[0], runners=len(g))
        for c in F8_LABELS:
            k = int(g[c].sum())
            out[f"{c}_positives"], out[f"{c}_prevalence"] = k, k / len(g)
        return out
    rows = [dict(period=p, race=r, **agg(g)) for (p, r), g in lab.groupby(["period", "race"])]
    rows += [dict(period=p, race="ALL", **agg(g)) for p, g in lab.groupby("period")]
    t = pd.DataFrame(rows)
    t["period"] = pd.Categorical(t["period"], PERIODS, ordered=True)
    t = t.sort_values(["period", "race"]).reset_index(drop=True)
    pos = [f"{c}_positives" for c in F8_LABELS]
    for c in F8_LABELS:
        small = (t[f"{c}_positives"] > 0) & (t[f"{c}_positives"] < MIN_CELL)
        t[f"{c}_prevalence"] = t[f"{c}_prevalence"].mask(small).round(4)
    return suppress(t, ["runners", *pos])


def loro_viability(lab: pd.DataFrame, min_pos: int) -> pd.DataFrame:
    """Positives per held-out race: training editions only and all periods pooled; viable = >= min_pos."""
    rows = []
    for race, g in lab.groupby("race"):
        r = dict(race=race)
        for scope, s in [("train", g[g["period"] == "train"]), ("all", g)]:
            for c in F8_LABELS:
                k = int(s[c].sum())
                r[f"{c}_{scope}_positives"], r[f"{c}_{scope}_viable"] = k, k >= min_pos
        rows.append(r)
    return pd.DataFrame(rows)


def n_earlier(rows: pd.DataFrame, universe: pd.DataFrame) -> pd.Series:
    """Per row: number of the person's editions in `universe` (one row per person x edition, columns
    person_id, race_date, year) with a STRICTLY earlier race date. Rows without a main link get 0.

    Missing race dates (race_conditions absent, e.g. New York 2026) are handled conservatively, so a
    possibly later race is never counted: a universe edition without date is dated 31 December of
    its year, a query row without date 1 January of its year (only strictly earlier years count)."""
    def dated(df: pd.DataFrame, fill: str) -> pd.Series:
        d = pd.to_datetime(df["race_date"])
        return d.fillna(pd.to_datetime(df["year"].astype(str) + fill))
    u = universe.assign(race_date=dated(universe, "-12-31")).sort_values(["race_date"])
    u["k"] = u.sort_values(["person_id", "race_date"]).groupby("person_id").cumcount() + 1
    linked = rows["link_main"].astype(bool) & rows["person_id"].notna()
    q = rows.loc[linked, ["person_id", "race_date", "year"]]
    q = q.assign(race_date=dated(q, "-01-01"))[["person_id", "race_date"]]
    q = q.reset_index().sort_values("race_date")
    m = pd.merge_asof(q, u[["person_id", "race_date", "k"]], on="race_date", by="person_id",
                      allow_exact_matches=False, direction="backward")
    out = pd.Series(0, index=rows.index, dtype="int64", name="n_earlier")
    out.loc[m["index"].to_numpy()] = m["k"].fillna(0).astype("int64").to_numpy()
    return out


def history_coverage(lab: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """F9: runners with >= 1 strictly earlier main-linked marathon in the release."""
    core = load_base("core", [*KEYS, "person_id", "link_main", "race_date"])
    ext = load_base("extended", ["person_id", "link_main", "race_date", *EDITION])
    t = lab[[*KEYS, *EDITION, "period"]].merge(core, on=KEYS, how="left", validate="one_to_one")
    u = ext[ext["link_main"].astype(bool) & ext["person_id"].notna()].drop_duplicates(["person_id", *EDITION])
    u = u[["person_id", "race_date", "year"]]
    t["n_earlier"] = n_earlier(t, u)
    linked = t["link_main"].astype(bool) & t["person_id"].notna()
    t["has_history"] = t["n_earlier"] >= 1
    t["linked"] = linked

    def agg(g: pd.DataFrame) -> dict:
        h = g[g["has_history"]]
        return dict(runners=len(g), main_linked_share=g["linked"].mean(), with_history=int(g["has_history"].sum()),
                    with_history_share=g["has_history"].mean(),
                    earlier_median_if_any=h["n_earlier"].median() if len(h) else np.nan)
    rows = [dict(period=p, race=r, **agg(g)) for (p, r), g in t.groupby(["period", "race"])]
    rows += [dict(period=p, race="ALL", **agg(g)) for p, g in t.groupby("period")]
    out = pd.DataFrame(rows)
    out["period"] = pd.Categorical(out["period"], PERIODS, ordered=True)
    out = suppress(out.sort_values(["period", "race"]).reset_index(drop=True), ["with_history"]).round(4)
    dist = (t[t["has_history"]].groupby("period")["n_earlier"]
            .describe(percentiles=[0.5, 0.9, 0.99])[["count", "50%", "90%", "99%", "max"]].reset_index())
    return {"f9_history_coverage": out, "f9_earlier_marathons_distribution": dist}


def weather_coverage(lab: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """F10: temp_c per pacing edition (all periods)."""
    b = load_base("core", [*EDITION, "temp_c"]).drop_duplicates(EDITION)
    eds = lab[[*EDITION, "period"]].drop_duplicates().merge(b, on=EDITION, how="left")
    s = eds.groupby("period").agg(editions=("year", "size"), with_temp=("temp_c", lambda x: int(x.notna().sum())),
                                  temp_min=("temp_c", "min"), temp_median=("temp_c", "median"),
                                  temp_max=("temp_c", "max")).reset_index()
    missing = eds.loc[eds["temp_c"].isna(), [*EDITION, "period"]]
    return {"f10_temperature_coverage": s.round(1), "f10_editions_without_temperature": missing}


def run() -> dict[str, pd.DataFrame]:
    lab = load_labelled()
    min_pos = load_splits()["loro"]["min_positives_per_held_out_race"]
    out = {"f8_split_counts": split_counts(lab), "f8_loro_viability": loro_viability(lab, min_pos)}
    out.update(history_coverage(lab))
    out.update(weather_coverage(lab))
    return out


def main() -> int:
    out = project_path("outputs", "tables")
    for name, t in run().items():
        t.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(t)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
