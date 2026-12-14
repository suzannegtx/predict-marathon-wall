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


# ---------------------------------------------------------------- block D: boolean flags and opt-in push

import pytest  # noqa: E402

from wall.envflags import env_flag  # noqa: E402


@pytest.mark.parametrize("value,expected", [("1", True), ("true", True), ("YES", True), (" on ", True),
                                            ("0", False), ("false", False), ("No", False), ("off", False),
                                            ("", False)])
def test_env_flag_values(monkeypatch, value, expected):
    monkeypatch.setenv("WALL_TEST_FLAG", value)
    assert env_flag("WALL_TEST_FLAG") is expected


def test_env_flag_unset_and_invalid(monkeypatch):
    monkeypatch.delenv("WALL_TEST_FLAG", raising=False)
    assert env_flag("WALL_TEST_FLAG") is False and env_flag("WALL_TEST_FLAG", default=True) is True
    monkeypatch.setenv("WALL_TEST_FLAG", "maybe")
    with pytest.raises(ValueError, match="WALL_TEST_FLAG"):
        env_flag("WALL_TEST_FLAG")


def test_wall_verify_zero_is_not_verify_mode(monkeypatch):
    monkeypatch.setenv("WALL_VERIFY", "0")
    assert not G.verify_mode()
    monkeypatch.setenv("WALL_VERIFY", "false")
    assert not G.verify_mode()


def test_no_push_by_default(monkeypatch):
    import wall.run_robustness as RR
    for v in ("WALL_PUSH", "WALL_NO_PUSH"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(RR, "git", lambda *a: (_ for _ in ()).throw(AssertionError("git push called")))
    code, out = RR.push("origin", "some-tag")
    assert code == 1 and "no --push" in out


def test_push_only_with_flag_and_not_with_no_push(monkeypatch):
    import wall.run_robustness as RR
    for v in ("WALL_PUSH", "WALL_NO_PUSH"):
        monkeypatch.setenv(v, "0")
    calls = []
    monkeypatch.setattr(RR, "git", lambda *a: (calls.append(a), (0, "ok"))[1])
    assert not RR.push_flags([]) and RR.push()[0] == 1 and not calls
    assert RR.push_flags(["--detach", "--push"]) and RR.push("origin", "t") == (0, "ok") and calls
    monkeypatch.setenv("WALL_NO_PUSH", "1")
    assert not RR.push_enabled()
    monkeypatch.setenv("WALL_NO_PUSH", "0")
    assert RR.push_enabled()


def test_commit_does_not_push_by_default(monkeypatch, tmp_path):
    import logging

    import wall.run_robustness as RR
    for v in ("WALL_VERIFY", "WALL_PUSH", "WALL_NO_PUSH"):
        monkeypatch.delenv(v, raising=False)
    calls = []
    monkeypatch.setattr(RR, "git", lambda *a: (calls.append(a[0]), (0, "done"))[1])
    monkeypatch.setattr(RR.RB, "cache_dir", lambda: tmp_path)
    out = RR.commit(["x"], "msg", logging.getLogger("t"))
    assert "push" not in calls and calls[:2] == ["add", "commit"] and out["pushed"] is False


def test_historical_keys_are_not_compared():
    """D40: the post-hoc determinism record keeps the original-run fingerprints under `pre_d38`; a replay writes
    only the fingerprints of the masked tables it produces, and must still match."""
    rel = "outputs/tables/posthoc_determinism.json"
    published = {"all_identical": True, "files": [{"file": "t.csv", "sha256": "masked"}],
                 "pre_d38": {"note": "original run", "files": [{"file": "t.csv", "sha256": "original"}]}}
    replay = {"all_identical": True, "files": [{"file": "t.csv", "sha256": "masked"}]}
    dump = lambda d: json.dumps(d).encode()
    assert V.compare(rel, dump(published), dump(replay)) == "identical apart from historical keys"
    replay["files"][0]["sha256"] = "original"
    assert V.compare(rel, dump(published), dump(replay)) == "differs"
    # the exemption is limited to the listed file and key
    assert V.compare("outputs/tables/other.json", dump(published), dump({**replay, "files": published["files"]})) == "differs"


def test_published_posthoc_fingerprints_match_the_tracked_tables():
    """D40: `files` lists the SHA-256 of the published (masked) post-hoc tables as tracked."""
    import hashlib

    from wall.config import project_path
    rec = json.loads(project_path("outputs", "tables", "posthoc_determinism.json").read_text(encoding="utf-8"))
    assert {f["file"] for f in rec["files"]} == {f["file"] for f in rec["pre_d38"]["files"]}
    for f in rec["files"]:
        raw = project_path("outputs", "tables", f["file"]).read_bytes()
        assert f["sha256"] in {hashlib.sha256(raw).hexdigest(),
                               hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
                               hashlib.sha256(raw.replace(b"\n", b"\r\n").replace(b"\r\r\n", b"\r\n")).hexdigest()}
