"""Aggregated feasibility tables (protocol §10). Outputs respect the small-cell rule (D12).

The F1, F2 and F12 tables were produced under D13 (lifted by D21 on 2026-11-29). They contain only
counts of editions and rows, by race (years pooled) and by split period,
plus pooled distributions of edition-level QA quantities and the names of editions failing a
quality rule (rule only, no value).
"""
from __future__ import annotations

import pandas as pd

from wall.config import load_splits
from wall.data import EDITION, edition_pacing

MIN_CELL = 10


def period(year: pd.Series, splits: dict | None = None) -> pd.Series:
    """Split period of an edition year (protocol §8): train / validation / test / unassigned."""
    t = (splits or load_splits())["temporal"]
    out = pd.Series("unassigned", index=year.index, dtype="string")
    out = out.mask(year <= t["train_max_year"], "train")
    out = out.mask(year.isin(t["validation_years"]), "validation")
    out = out.mask(year.isin(t["test_years"]), "test")
    return out


def suppress(df: pd.DataFrame, cols: list[str], min_n: int = MIN_CELL) -> pd.DataFrame:
    """Counts in (0, min_n) replaced by NA (CLAUDE.md small-cell rule)."""
    out = df.copy()
    for c in cols:
        out[c] = out[c].astype("Int64").mask((out[c] > 0) & (out[c] < min_n))
    return out


def sample_counts(kept: pd.DataFrame, cfg: dict, splits: dict | None = None) -> pd.DataFrame:
    """Per race and split period: editions, kept rows, D16-passing editions and pacing-sample rows."""
    ed = edition_pacing(kept, cfg)
    ed["period"] = period(ed["year"], splits)
    ed["pacing_rows"] = ed["n_usable"].where(ed["d16_pass"], 0)
    g = ed.groupby(["race", "period"], as_index=False).agg(
        editions=("year", "size"), rows=("n_rows", "sum"),
        pacing_editions=("d16_pass", "sum"), pacing_rows=("pacing_rows", "sum"))
    return suppress(g, ["rows", "pacing_rows"])


def by_race(counts: pd.DataFrame) -> pd.DataFrame:
    """Race totals over all periods (years pooled), from `sample_counts`."""
    return counts.groupby("race", as_index=False)[["editions", "rows", "pacing_editions", "pacing_rows"]].sum()


def by_period(counts: pd.DataFrame) -> pd.DataFrame:
    return counts.groupby("period", as_index=False)[["editions", "rows", "pacing_editions", "pacing_rows"]].sum()


def usable_share_distribution(kept: pd.DataFrame, cfg: dict) -> pd.Series:
    """Pooled distribution across editions of the share of pace_ok_full rows (QA quantity)."""
    s = edition_pacing(kept, cfg)["usable_share"]
    return s.describe(percentiles=[0.1, 0.5, 0.9])[["count", "min", "10%", "50%", "90%", "max"]]


def failing_editions(kept: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Editions failing the D16 rule: edition and rule only (D13 exception b), no value."""
    ed = edition_pacing(kept, cfg)
    thr = cfg["pacing"]["edition_min_usable_share"]
    f = ed.loc[~ed["d16_pass"], EDITION].sort_values(EDITION).reset_index(drop=True)
    f["rule"] = f"D16: < {thr:.0%} of rows pace_ok_full"
    return f


def f1_tables(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    """F1 aggregated tables from the built base layers (core and extended)."""
    from wall.data import load_base, load_rules
    cfg = cfg or load_rules()
    core = load_base("core", ["race", "year", "pace_ok_full"])
    ext = load_base("extended", ["race", "year", "pace_ok_full", "in_core"])
    c_core = sample_counts(core, cfg)
    c_non = sample_counts(ext[~ext["in_core"]], cfg)
    return {
        "f1_core_by_race": by_race(c_core),
        "f1_core_by_period": by_period(c_core),
        "f1_noncore_by_race": by_race(c_non).sort_values("pacing_rows", ascending=False),
        "f1_noncore_by_period": by_period(c_non),
        "f1_d16_failing_core": failing_editions(core, cfg),
    }


def f2_tables(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    """F2 non-finisher counts (D13 exception a: counts per edition allowed; small cells suppressed)."""
    from wall import nonfinishers as nf
    from wall.config import project_path
    from wall.data import load_base, load_rules
    cfg = cfg or load_rules()
    out = {}
    summary = []
    for sample in ["core", "extended"]:
        dropped = pd.read_parquet(project_path("data", "audit", f"drop_reasons_{sample}.parquet"))
        rows = nf.nonfinisher_rows(nf.classify(nf.fetch_dropped_splits(dropped, cfg["_paths"]["core_dir"])))
        kept = load_base(sample, ["race", "year"])
        counts = nf.counts_by_edition(rows, kept)
        kinds = rows["nonfinish_kind"].value_counts().to_dict()
        summary.append(dict(sample=sample, editions=len(counts), kept_rows=len(kept), nonfinishers=len(rows),
                            editions_with_nonfinishers=int((counts["total"] > 0).sum()), **kinds))
        if sample == "core":
            num = [c for c in counts.columns if c not in EDITION]
            from wall.privacy import protect_nonfinishers   # D38: secondary suppression against the total
            out["f2_nonfinishers_core_by_edition"] = protect_nonfinishers(suppress(counts, num), len(rows))
    out["f2_nonfinishers_summary"] = pd.DataFrame(summary).fillna(0)
    return out


def f12_pooled(sel: pd.DataFrame) -> pd.DataFrame:
    """Pooled distribution across editions of the P01 selection comparisons."""
    rows = []
    for comp, g in sel.groupby("comparison"):
        q = g["median_gap_min"].quantile([0.1, 0.5, 0.9])
        rows.append(dict(comparison=comp, editions=len(g), editions_reported=int(g["median_gap_min"].notna().sum()),
                         gap_min=g["median_gap_min"].min(), gap_p10=q[0.1], gap_median=q[0.5], gap_p90=q[0.9],
                         gap_max=g["median_gap_min"].max(), ks_median=g["ks_stat"].median(), ks_max=g["ks_stat"].max(),
                         editions_abs_gap_gt_5min=int((g["median_gap_min"].abs() > 5).sum())))
    return pd.DataFrame(rows)


def f12_tables(cfg: dict | None = None, splits: dict | None = None) -> dict[str, pd.DataFrame]:
    """F12 selection check (P01, vendored) on core D16 editions of every period.

    A data-quality check, allowed on every period (D21 as clarified at checkpoint 2). Reported as
    pooled distributions across editions, by period (2020 editions are unassigned and skipped)."""
    from wall.data import load_base, load_rules
    from wall.p01.selection_check import selection_table
    cfg = cfg or load_rules()
    b = load_base("core", ["race", "year", "sex", "finish_s", "in_strict_sample", "pace_ok_r20",
                           "pace_ok_full", "link_main"])
    ed = edition_pacing(b, cfg)
    ed["period"] = period(ed["year"], splits)
    out = {}
    parts = []
    for per in ["train", "validation", "test"]:
        eds = ed[ed["d16_pass"] & (ed["period"] == per)][EDITION]
        pooled = f12_pooled(selection_table(b.merge(eds, on=EDITION), MIN_CELL)).round(4)
        if per == "train":
            out["f12_selection_train_pooled"] = pooled
        parts.append(pooled.assign(period=per))
    allp = pd.concat(parts, ignore_index=True)
    out["f12_selection_by_period_pooled"] = allp[["period", *[c for c in allp.columns if c != "period"]]]
    return out


def main() -> int:
    from wall.config import project_path
    out = project_path("outputs", "tables")
    out.mkdir(parents=True, exist_ok=True)
    for name, t in {**f1_tables(), **f2_tables(), **f12_tables()}.items():
        t.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(t)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
