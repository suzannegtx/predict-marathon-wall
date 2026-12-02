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
