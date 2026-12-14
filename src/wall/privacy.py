"""Secondary suppression of published counts (D38).

D12 suppresses every cell describing 1 to 9 runners. D38 adds that no such count may be *derivable* from the
published cells either:

- **nested gap**: two published counts where one group contains the other (all rows / pacing rows, a population
  and its subset), whose difference is 1 to 9;
- **total minus cells**: a published total minus the published cells of a table that sums to it;
- **margins**: a table of editions whose sums by race and by period are published elsewhere; a single masked cell
  in a race or a period is recovered from the margin, so at least two are masked (complementary suppression).

The functions are pure (a DataFrame in, a DataFrame out) and are called by the writers of the tables
(`wall.f3`, `wall.feasibility`, `wall.external`, `wall.evaluate_posthoc`). `python -m wall.privacy` applies them
to the published tables in place, without recomputing anything: only the masked cells change.
"""
from __future__ import annotations

import pandas as pd

from wall.config import project_path

MIN_CELL = 10


def is_small(x: pd.Series) -> pd.Series:
    """1 to MIN_CELL - 1 (zero is not a small cell: an empty group describes no runner)."""
    return x.notna() & (x >= 1) & (x < MIN_CELL)


def nested_gaps(df: pd.DataFrame, outer: str, inner: str) -> pd.Series:
    """Rows where outer - inner (both published) is 1 to 9."""
    return is_small((df[outer] - df[inner]).where(df[outer].notna() & df[inner].notna()))


def mask_nested(df: pd.DataFrame, outer: str, inner: str, cols: list[str]) -> pd.DataFrame:
    """Mask `cols` on the rows where outer - inner is 1 to 9."""
    out = df.copy()
    out.loc[nested_gaps(df, outer, inner), cols] = pd.NA
    return out


def mask_to_total(df: pd.DataFrame, col: str, total: int, also: tuple[str, ...] = ()) -> pd.DataFrame:
    """Mask the smallest published non-zero cells of `col` (and the same rows of `also`) until the published
    total minus the published cells is 0 or at least MIN_CELL."""
    out = df.copy()
    while True:
        residual = total - out[col].fillna(0).sum()
        pub = out[col].notna() & (out[col] > 0)
        if residual == 0 or residual >= MIN_CELL or not pub.any():
            return out
        i = out.loc[pub, col].astype(float).idxmin()
        out.loc[i, [col, *also]] = pd.NA


def mask_margins(df: pd.DataFrame, col: str, cols: list[str], groups: list[str], eligible: pd.Series,
                 score: pd.Series) -> pd.DataFrame:
    """Complementary suppression: among `eligible` rows (those that enter the published margins of `col`), every
    group of each column of `groups` holds 0 or at least 2 masked cells. The partner is the unmasked eligible row
    of the group with the largest `score` (e.g. the non-usable rows, so that two masked cells never sum to a
    small gap); a row alone in one of its other groups is never a partner, since that group's margin would give
    it back at once. Raises if a group cannot be protected."""
    out = df.copy()
    size = {g: df[eligible].groupby(g)[g].transform("size") for g in groups}
    changed = True
    while changed:
        changed = False
        for g in groups:
            for key, idx in out[eligible].groupby(g).groups.items():
                masked = out.loc[idx, col].isna()
                if masked.sum() != 1:
                    continue
                ok = pd.Series(True, index=idx)
                for h in groups:
                    if h != g:
                        ok &= size[h].loc[idx] >= 2
                cand = score.loc[idx][~masked & ok]
                if cand.empty:
                    raise ValueError(f"{g}={key}: a single masked cell and no partner to mask")
                out.loc[cand.idxmax(), cols] = pd.NA
                changed = True
    return out


def determined_cells(df: pd.DataFrame, col: str, groups: list[str], eligible: pd.Series) -> list:
    """Masked cells of `col` that the published margins (sums of `col` over the eligible rows of each group)
    determine exactly: cell i is determined when the unit vector e_i lies in the row space of the margin
    equations restricted to the masked cells (linear algebra, exact for any combination of margins)."""
    import numpy as np
    m = df[eligible & df[col].isna()]
    if m.empty:
        return []
    rows = [(m[g] == v).to_numpy(float) for g in groups for v in m[g].unique()]
    A = np.array(rows)
    r = np.linalg.matrix_rank(A)
    out = []
    for j, i in enumerate(m.index):
        e = np.zeros(len(m))
        e[j] = 1
        if np.linalg.matrix_rank(np.vstack([A, e])) == r:
            out.append(i)
    return out


# ------------------------------------------------------------------------------------------- table rules (D38)

def protect_missing_sex(t: pd.DataFrame) -> pd.DataFrame:
    """f12_missing_sex_by_edition: rows without sex (all finishers) minus pacing rows without sex must not be
    1 to 9: the all-finisher count is masked on those editions (the pacing count, used by the analyses, stays)."""
    return mask_nested(t, "rows_sex_missing", "pacing_sex_missing", ["rows_sex_missing"])


def protect_nonfinishers(t: pd.DataFrame, total: int) -> pd.DataFrame:
    """f2_nonfinishers_core_by_edition: the core total (f2_nonfinishers_summary) minus the published editions
    must not be 1 to 9."""
    num = [c for c in t.columns if c not in ("race", "year")]
    return mask_to_total(t, "total", total, also=tuple(c for c in num if c != "total"))


def protect_ext_editions(e: pd.DataFrame) -> pd.DataFrame:
    """ext_editions: rows not usable for pacing (n_rows - n_usable) must not be 1 to 9, directly or through the
    sums of n_usable by race and by period published in f1_noncore_by_race / f1_noncore_by_period (D16 editions
    only)."""
    cols, groups = ["n_usable", "usable_share"], ["race", "period"]
    elig = e["d16_pass"].astype(bool)
    gap = (e["n_rows"] - e["n_usable"]).astype(float)
    out = mask_margins(mask_nested(e, "n_rows", "n_usable", cols), "n_usable", cols, groups, elig, gap)
    size = {g: e[elig].groupby(g)[g].transform("size") for g in groups}
    for _ in range(len(e)):                      # until no masked cell is determined by the margins
        det = determined_cells(out, "n_usable", groups, elig)
        if not det:
            return out
        i = det[0]
        for g in groups:
            idx = out.index[elig & (out[g] == out.at[i, g]) & out["n_usable"].notna()]
            idx = [j for j in idx if all(size[h].at[j] >= 2 for h in groups)]
            if idx:
                out.loc[gap.loc[idx].idxmax(), cols] = pd.NA
                break
        else:
            raise ValueError(f"cannot protect the masked cell of row {i}")
        out = mask_margins(out, "n_usable", cols, groups, elig, gap)
    raise ValueError("secondary suppression did not converge")


def protect_posthoc(t: pd.DataFrame, subset: str = "P2a", whole: str = "P2b",
                    count_cols: tuple[str, ...] = ("runners", "positives")) -> pd.DataFrame:
    """posthoc_test_populations / posthoc_test_metrics: P2a (history without 2020) is a subset of P2b (all
    runners with history); per label, a gap of 1 to 9 in runners or positives masks the positives and the
    prevalence of P2a (the prevalence times the runners would give them back)."""
    out = t.copy()
    n = "runners" if "runners" in t.columns else "n"
    for label in t["label"].unique():
        a = out[(out["check"] == subset) & (out["label"] == label)]
        b = out[(out["check"] == whole) & (out["label"] == label)]
        if a.empty or b.empty:
            continue
        for c in [n, "positives"]:
            gap = b[c].iloc[0] - a[c].iloc[0]
            if pd.notna(gap) and 1 <= gap < MIN_CELL:
                out.loc[a.index, [x for x in ("positives", "prevalence") if x in out.columns]] = pd.NA
    return out


# ------------------------------------------------------------------------------------ checks (tests, D38)

# Column pairs (outer, inner) where the inner group is contained in the outer one, wherever both columns appear.
NESTED_COLUMNS = [("n", "positives"), ("runners", "positives"), ("runners", "walls"), ("n", "walls"),
                  ("n_rows", "positives"), ("rows", "pacing_rows"), ("n_rows", "n_usable"),
                  ("rows_sex_missing", "pacing_sex_missing"), ("rows", "rows_sex_missing"),
                  ("pacing_rows", "pacing_sex_missing"), ("runners", "with_history"),
                  ("nonfinishers", "finish_equals_split"), ("nonfinishers", "published_dnf_dq"),
                  ("kept_rows", "nonfinishers"), ("n", "walls_captured")]

# Populations of one table contained in another population of the same table (same label):
# file -> (id column, [(subset, whole)], count columns).
NESTED_ROWS = {
    "outputs/tables/posthoc_test_populations.csv": ("check", [("P2a", "P2b")], ["runners", "positives"]),
    "outputs/tables/rob_test_populations.csv": ("r", [("R4", "R3"), ("R9", "R3"), ("R3", "R1"), ("R3", "R2")],
                                                ["runners", "positives"]),
    "outputs/tables/posthoc_test_metrics.csv": ("check", [("P2a", "P2b")], ["n", "positives"]),
    "outputs/tables/rob_test_metrics.csv": ("r", [("R4", "R3"), ("R9", "R3"), ("R3", "R1"), ("R3", "R2")],
                                            ["n", "positives"]),
}

# Tables whose count column sums to a total published elsewhere: file -> (column, function returning the total).
TOTALS = {
    "outputs/tables/f2_nonfinishers_core_by_edition.csv": (
        "total", lambda: int(read("f2_nonfinishers_summary").set_index("sample").loc["core", "nonfinishers"])),
}

# Tables of editions whose sums by group are published elsewhere (f1_noncore_by_race / by_period).
MARGINS = {"outputs/tables/ext_editions.csv": ("n_usable", ["race", "period"], "d16_pass")}


def table_leaks(df: pd.DataFrame, rel: str) -> list[str]:
    """Counts of 1 to 9 runners that `df` (published as `rel`) lets a reader derive: nested columns, nested
    populations, total minus published cells, and masked cells determined by published margins."""
    out = []
    for a, b in NESTED_COLUMNS:
        if a in df.columns and b in df.columns:
            g = nested_gaps(df, a, b)
            out += [f"{rel}: row {i + 2}: {a} - {b} = {int(df.at[i, a] - df.at[i, b])}" for i in df.index[g]]
    if rel in NESTED_ROWS:
        key, pairs, cols = NESTED_ROWS[rel]
        for sub, whole in pairs:
            for label in df["label"].unique():
                a = df[(df[key] == sub) & (df["label"] == label)]
                b = df[(df[key] == whole) & (df["label"] == label)]
                for c in cols:
                    if a.empty or b.empty or c not in df.columns:
                        continue
                    for x in a[c]:
                        for y in b[c]:
                            if pd.notna(x) and pd.notna(y) and 1 <= y - x < MIN_CELL:
                                out.append(f"{rel}: {label}: {c} of {whole} - {sub} = {int(y - x)}")
    if rel in TOTALS:
        col, total = TOTALS[rel]
        r = total() - df[col].fillna(0).sum()
        if 1 <= r < MIN_CELL:
            out.append(f"{rel}: published total - published cells of {col} = {int(r)}")
    if rel in MARGINS:
        col, groups, elig = MARGINS[rel]
        for i in determined_cells(df, col, groups, df[elig].astype(bool)):
            out.append(f"{rel}: row {i + 2}: masked {col} determined by the margins")
    return out


# ------------------------------------------------------------------------------- apply to the published tables

INT_COLS = {"f12_missing_sex_by_edition": ["rows", "rows_sex_missing", "pacing_rows", "pacing_sex_missing"],
            "f2_nonfinishers_core_by_edition": ["finish_equals_split", "total"],
            "ext_editions": ["n_rows", "n_usable"],
            "posthoc_test_populations": ["editions", "runners", "positives"],
            "posthoc_test_metrics": ["n", "positives", "n_editions"]}


def read(name: str) -> pd.DataFrame:
    p = project_path("outputs", "tables", f"{name}.csv")
    return pd.read_csv(p, dtype={c: "Int64" for c in INT_COLS.get(name, [])})


def apply_all() -> dict[str, int]:
    """Apply the D38 rules to the published tables in place; returns the number of cells newly masked."""
    total = int(read("f2_nonfinishers_summary").set_index("sample").loc["core", "nonfinishers"])
    rules = {"f12_missing_sex_by_edition": protect_missing_sex,
             "f2_nonfinishers_core_by_edition": lambda t: protect_nonfinishers(t, total),
             "ext_editions": protect_ext_editions,
             "posthoc_test_populations": protect_posthoc,
             "posthoc_test_metrics": protect_posthoc}
    changed = {}
    for name, rule in rules.items():
        before = read(name)
        after = rule(before)
        changed[name] = int((after.isna() & before.notna()).sum().sum())
        if changed[name]:
            after.to_csv(project_path("outputs", "tables", f"{name}.csv"), index=False)
    return changed


def main() -> int:
    for name, n in apply_all().items():
        print(f"{name}: {n} cells newly masked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
