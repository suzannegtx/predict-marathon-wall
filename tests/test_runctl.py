"""Run control: resume, PAUSE / STOP files, failure isolation, progress and status text."""
import json
import logging

import pytest

from wall import runctl as RC
from wall.run_status import summary


def runner(tmp_path, sleep=None):
    log = logging.getLogger(f"test.{tmp_path.name}")
    return RC.Runner("t", tmp_path, poll_seconds=0, sleep=sleep or (lambda s: None), log=log)


def test_default_threads():
    assert RC.default_threads(12) == 10
    assert RC.default_threads(3) == 2


def test_resume_skips_done_tasks(tmp_path):
    calls = []
    tasks = [RC.Task(f"a{i}", (lambda i=i: calls.append(i) or {"i": i}), group="g") for i in range(3)]
    runner(tmp_path).run(tasks)
    assert calls == [0, 1, 2]
    runner(tmp_path).run(tasks)
    assert calls == [0, 1, 2]
    assert runner(tmp_path).result("a1") == {"i": 1}


def test_failure_is_recorded_and_dependants_skipped(tmp_path):
    def boom():
        raise RuntimeError("x")
    tasks = [RC.Task("a", boom), RC.Task("b", lambda: {}, depends_on=("a",)), RC.Task("c", lambda: {})]
    st = runner(tmp_path).run(tasks)
    assert st == {"a": "failed", "b": "skipped", "c": "done"}
    rec = json.loads((tmp_path / "tasks" / "a.json").read_text())
    assert rec["status"] == "failed" and "RuntimeError" in rec["error"]
    # a failed task is retried at the next start
    st = runner(tmp_path).run([RC.Task("a", lambda: {}), *tasks[1:]])
    assert st["a"] == "done" and st["b"] == "done"


def test_stop_file_stops_between_tasks(tmp_path):
    def first():
        (tmp_path / "STOP").write_text("")
        return {}
    st = runner(tmp_path).run([RC.Task("a", first), RC.Task("b", lambda: {})])
    assert st == {"a": "done"}
    assert json.loads((tmp_path / "progress.json").read_text())["state"] == "stopped"


def test_pause_file_waits_until_removed(tmp_path):
    (tmp_path / "PAUSE").write_text("")
    waited = []

    def sleep(s):
        waited.append(s)
        if len(waited) == 3:
            (tmp_path / "PAUSE").unlink()
    st = runner(tmp_path, sleep).run([RC.Task("a", lambda: {})])
    assert len(waited) == 3 and st == {"a": "done"}


def test_keep_awake_restores_state_on_error():
    with pytest.raises(ValueError):
        with RC.keep_awake(True):
            raise ValueError
    with RC.keep_awake(False) as active:
        assert active is False


def test_status_text_in_french(tmp_path):
    tasks = [RC.Task("a", lambda: {}, group="M1"), RC.Task("b", lambda: {}, group="M1"),
             RC.Task("c", lambda: {}, group="M2", est_seconds=600)]

    def first():
        (tmp_path / "STOP").write_text("")
        return {}
    tasks[0] = RC.Task("a", first, group="M1")
    runner(tmp_path).run(tasks)
    text = summary(json.loads((tmp_path / "progress.json").read_text()))
    assert "1 faites" in text and "2 restantes" in text and "Temps restant estimé" in text
