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
