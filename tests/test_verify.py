"""Verification replay (README): content comparison and verify flags of the chains."""
import json
import os

from wall import guard as G
from wall import verify as V


def nb(outputs):
    return json.dumps({"cells": [{"cell_type": "markdown", "source": "x"},
                                 {"cell_type": "code", "outputs": outputs, "execution_count": 3}]}).encode()


def test_text_files_compared_without_line_endings():
    assert V.same_content("outputs/tables/t.csv", b"a,b\n1,2\n", b"a,b\r\n1,2\r\n")
    assert not V.same_content("outputs/tables/t.csv", b"a,b\n1,2\n", b"a,b\n1,3\n")


def test_notebooks_compared_on_text_outputs_only():
    a = nb([{"output_type": "execute_result", "data": {"text/html": "<table>1</table>", "image/png": "AAA"}}])
    b = nb([{"output_type": "execute_result", "data": {"text/html": "<table>1</table>", "image/png": "BBB"}}])
    c = nb([{"output_type": "execute_result", "data": {"text/html": "<table>2</table>"}}])
    assert V.same_content("notebooks/x.ipynb", a, b) and not V.same_content("notebooks/x.ipynb", a, c)


def test_verify_flag_sets_environment(monkeypatch):
    from wall.run_robustness import verify_flags
    for v in ("WALL_VERIFY", "WALL_NO_PUSH"):       # recorded by monkeypatch, so restored after the test
        monkeypatch.setenv(v, "x")
        monkeypatch.delenv(v)
    assert not verify_flags([])
    assert verify_flags(["--detach", "--verify"]) and os.environ["WALL_NO_PUSH"] == "1" and G.verify_mode()


def test_commit_skipped_in_verify_mode(monkeypatch):
    import logging

    import wall.run_robustness as RR
    monkeypatch.setenv("WALL_VERIFY", "1")
    monkeypatch.setattr(RR, "git", lambda *a: (_ for _ in ()).throw(AssertionError("git called")))
    out = RR.commit(["x"], "msg", logging.getLogger("t"))
    assert out["commit"].startswith("skipped")


def test_model_hash_difference_is_a_warning_unless_strict(monkeypatch, tmp_path):
    monkeypatch.setattr(V, "compare_manifest", lambda rel, tag: dict(manifest=rel, tag=tag, files=2, identical=1,
                                                                     missing=0, status="differs", details=[]))
    monkeypatch.setattr(V, "compare_outputs", lambda ref: [dict(file="outputs/tables/t.csv", status="identical")])
    monkeypatch.setattr(V, "project_path", lambda *a: tmp_path.joinpath(*a))
    assert V.main([]) == 0
    assert V.main(["--strict"]) == 1


def test_output_difference_still_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(V, "compare_manifest", lambda rel, tag: dict(manifest=rel, tag=tag, files=1, identical=1,
                                                                     missing=0, status="identical", details=[]))
    monkeypatch.setattr(V, "compare_outputs", lambda ref: [dict(file="outputs/tables/t.csv", status="differs")])
    monkeypatch.setattr(V, "project_path", lambda *a: tmp_path.joinpath(*a))
    assert V.main([]) == 1


def test_run_time_files_compared_on_structure_only():
    a = b'{"started": "2026-11-30T13:42:12-06:00", "wall_seconds": 15857.0, "tasks": 573}'
    b = b'{"started": "2027-01-02T09:00:00+01:00", "wall_seconds": 20000.5, "tasks": 573}'
    c = b'{"started": "2027-01-02T09:00:00+01:00", "wall_seconds": 20000.5}'
    rel = "outputs/tables/training_wallclock.json"
    assert V.compare(rel, a, b) == "same structure (run times)" and V.compare(rel, a, c) == "differs"


def test_timing_columns_ignored_in_tables_and_reports():
    a = b"model,n_rows,fit_seconds\nM1,100,12.5\n"
    b = b"model,n_rows,fit_seconds\nM1,100,40.1\n"
    c = b"model,n_rows,fit_seconds\nM1,101,40.1\n"
    assert V.compare("outputs/tables/rob_training.csv", a, b) == "identical apart from run times"
    assert V.compare("outputs/tables/rob_training.csv", a, c) == "differs"
    m1 = b"| p | n_rows | fit_seconds |\n|---|---|---|\n| P2a | 100 | 12.5 |\n\nwall-clock 4.40 h from " \
         b"2026-11-30T13:42:12-06:00 to 2026-11-30T18:06:29-06:00; 4.36 h of task time over 573 tasks.\n"
    m2 = b"| p | n_rows | fit_seconds |\n|---|---|---|\n| P2a | 100 | 99.0 |\n\nwall-clock 5.10 h from " \
         b"2027-01-02T09:00:00+01:00 to 2027-01-02T14:06:00+01:00; 5.02 h of task time over 573 tasks.\n"
    m3 = m2.replace(b"| P2a | 100 |", b"| P2a | 101 |")
    assert V.compare("research/modelling/x.md", m1, m2) == "identical apart from run times"
    assert V.compare("research/modelling/x.md", m1, m3) == "differs"
