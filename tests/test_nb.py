"""Notebook helpers: small-cell suppression, training filter, output scan."""
import json

import pandas as pd

from wall import nb


def test_small_cells_and_training_only():
    df = pd.DataFrame({"period": ["train", "test"], "n": [5, 50]})
    assert nb.small_cells(df, ["n"])["n"].isna().tolist() == [True, False]
    assert nb.training_only(df)["period"].tolist() == ["train"]


def write(tmp_path, html):
    p = tmp_path / "x.ipynb"
    p.write_text(json.dumps({"cells": [{"cell_type": "code", "outputs": [{"data": {"text/html": html}}]}]}))
    return p


def test_check_notebook_flags_row_level_output(tmp_path):
    assert nb.check_notebook(write(tmp_path, "<table><tr><th>race</th></tr><tr><td>A</td></tr></table>")) == []
    assert nb.check_notebook(write(tmp_path, "<tr><th>person_id</th></tr>"))
    long = "<table>" + "<tr><td>1</td></tr>" * 200 + "</table>"
    assert nb.check_notebook(write(tmp_path, long))


def test_feasibility_tables_exist():
    for name in ["f3_prevalence_by_race_train", "f5_mixture_train", "plan_section9_counts"]:
        assert len(nb.table(name)) > 0
