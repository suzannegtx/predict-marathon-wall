"""Public outputs schema (review M4): every published table is in research/public_outputs_schema.md, with no
undeclared column, and no published count describes 1 to 9 runners."""
import re

import pandas as pd
import pytest

from wall import schema_doc as SD
from wall.config import project_path

SCHEMA = SD.parse(project_path(*SD.SCHEMA_PATH).read_text(encoding="utf-8"))
FILES = SD.published_files()


def test_schema_lists_exactly_the_published_tables():
    assert FILES, "no published table found (git ls-files)"
    assert sorted(SCHEMA) == sorted(FILES), (
        f"not in the schema: {sorted(set(FILES) - set(SCHEMA))}; "
        f"in the schema but not published: {sorted(set(SCHEMA) - set(FILES))}")


@pytest.mark.parametrize("rel", FILES)
def test_no_undeclared_column(rel):
    declared = SCHEMA.get(rel, [])
    patterns = [re.compile(c[3:]) for c in declared if c.startswith("re:")]
    for c in SD.columns_of(rel):
        assert c in declared or any(p.match(c) for p in patterns), f"{rel}: column {c!r} not declared in the schema"


def test_every_declared_column_has_a_meaning():
    text = project_path(*SD.SCHEMA_PATH).read_text(encoding="utf-8")
    dictionary = set(re.findall(r"^\| `([^`]+)` \|", text, flags=re.M))
    missing = sorted({c for cols in SCHEMA.values() for c in cols} - dictionary)
    assert not missing, f"declared columns without a meaning: {missing}"


@pytest.mark.parametrize("rel", [f for f in FILES if f.endswith(".csv")])
def test_no_small_runner_cell(rel):
    d = pd.read_csv(project_path(*rel.split("/")))
    for c in d.columns:
        if c in SD.COUNT_COLUMNS and pd.api.types.is_numeric_dtype(d[c]):
            assert not d[c].between(1, 9).any(), f"{rel}: {c} has a cell of 1 to 9"


def test_undeclared_column_is_caught(monkeypatch):
    """The check fails when a published table gains a column the schema does not declare."""
    rel = "outputs/tables/test_metrics.csv"
    monkeypatch.setattr(SD, "columns_of", lambda r: [*SCHEMA[rel], "runner_name"])
    with pytest.raises(AssertionError, match="runner_name"):
        test_no_undeclared_column(rel)


def test_parse_reads_tables_and_columns():
    text = "### `outputs/tables/x.csv`\n\n- **Content:** c.\n- **Columns:** `a`, `b`, `re:^z$`\n"
    assert SD.parse(text) == {"outputs/tables/x.csv": ["a", "b", "re:^z$"]}


# ---------------------------------------------------------------- D38: counts derivable by difference

TRACKED_TABLES = SD.tracked_tables()


def test_tracked_tables_include_the_archive():
    assert any(f.startswith("research/feasibility/archive/") for f in TRACKED_TABLES)


@pytest.mark.parametrize("rel", TRACKED_TABLES)
def test_no_small_cell_in_any_tracked_table(rel):
    d = pd.read_csv(project_path(*rel.split("/")))
    for c in d.columns:
        if c in SD.COUNT_COLUMNS and pd.api.types.is_numeric_dtype(d[c]):
            assert not d[c].between(1, 9).any(), f"{rel}: {c} has a cell of 1 to 9"


@pytest.mark.parametrize("rel", TRACKED_TABLES)
def test_no_small_count_derivable_by_difference(rel):
    from wall import privacy as P
    assert P.table_leaks(pd.read_csv(project_path(*rel.split("/"))), rel) == []


def test_fabricated_f12_with_a_nested_gap_is_caught():
    """A fabricated F12 table in the pre-D38 form (both nested counts published, gap of 1 to 9) fails the check;
    the D38 rule then masks the outer count. Numbers are made up."""
    from wall import privacy as P
    rel = "outputs/tables/f12_missing_sex_by_edition.csv"
    fab = pd.DataFrame({"race": ["A", "B"], "year": [2024, 2024], "rows": [50000, 40000],
                        "rows_sex_missing": [1003, 500], "pacing_rows": [49800, 39900],
                        "pacing_sex_missing": [1000, 480], "period": ["test", "test"]})
    leaks = P.table_leaks(fab, rel)
    assert len(leaks) == 1 and "rows_sex_missing - pacing_sex_missing = 3" in leaks[0]
    fixed = P.protect_missing_sex(fab)
    assert pd.isna(fixed.at[0, "rows_sex_missing"]) and fixed.at[1, "rows_sex_missing"] == 500
    assert P.table_leaks(fixed, rel) == []


def test_total_minus_cells_and_margins_are_caught():
    from wall import privacy as P
    t = pd.DataFrame({"race": ["A", "B", "C"], "year": [1, 1, 1], "finish_equals_split": [16, None, None],
                      "total": [16, None, None]})
    assert P.mask_to_total(t, "total", 22, also=("finish_equals_split",))["total"].isna().all()
    e = pd.DataFrame({"race": ["A", "A", "B", "B"], "period": ["p", "q", "p", "q"], "n_usable": [None, 50, 60, 70],
                      "d16_pass": [True] * 4})
    assert P.determined_cells(e, "n_usable", ["race", "period"], e["d16_pass"]) == [0]
    e.loc[[1, 2, 3], "n_usable"] = None
    assert P.determined_cells(e, "n_usable", ["race", "period"], e["d16_pass"]) == []   # 2 x 2, rank 3


def test_nested_populations_are_caught():
    from wall import privacy as P
    rel = "outputs/tables/posthoc_test_populations.csv"
    t = pd.DataFrame({"check": ["P2a", "P2b"], "label": ["x", "x"], "editions": [25, 25],
                      "runners": [1000, 1082], "positives": [98, 100], "prevalence": [0.098, 0.0924]})
    assert P.table_leaks(t, rel) == [f"{rel}: x: positives of P2b - P2a = 2"]
    fixed = P.protect_posthoc(t)
    assert fixed[["positives", "prevalence"]].iloc[0].isna().all() and P.table_leaks(fixed, rel) == []


def test_data_quality_counts_are_exempt_by_a_closed_list():
    """D38 scope: data-quality control counts (rows, usable rows) are outside D12; attribute and outcome counts
    are not. The list is closed: changing it means changing this test and D38."""
    from wall import privacy as P
    assert P.QA_COLUMNS == {"rows", "n_rows", "pacing_rows", "n_usable", "usable_share", "kept_rows"}
    qa = pd.DataFrame({"race": ["A"], "year": [2016], "n_rows": [2718], "n_usable": [2716], "d16_pass": [True]})
    assert P.table_leaks(qa, "outputs/tables/ext_editions.csv") == []
    attr = pd.DataFrame({"runners": [1000], "walls": [995]})
    assert P.table_leaks(attr, "outputs/tables/x.csv") == ["outputs/tables/x.csv: row 2: runners - walls = 5"]
