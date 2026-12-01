"""Model manifest: every model file hashed, linked to its task, accepted by the test guard."""
import json

import pytest

from wall import guard as G
from wall import manifest as MF


def setup(tmp_path):
    models, tasks = tmp_path / "models", tmp_path / "tasks"
    models.mkdir()
    tasks.mkdir()
    (models / "m2_w.txt").write_text("tree", encoding="utf-8")
    (models / "m1_w.joblib").write_bytes(b"pipe")
    (models / "platt_m2_w.json").write_text(json.dumps({"label": "w", "a": 0.1, "b": 0.9}), encoding="utf-8")
    (tasks / "m2__w__final.json").write_text(json.dumps({"status": "done", "result": {
        "model": "M2", "label": "w", "params": {"num_leaves": 31}, "n_trees": 120, "n_rows": 1000,
        "positives": 300, "prevalence": 0.3, "files": ["m2_w.txt"]}}), encoding="utf-8")
    (tasks / "m1__w__final.json").write_text(json.dumps({"status": "done", "result": {
        "model": "M1", "label": "w", "selected_C": 1.0, "n_rows": 1000, "files": ["m1_w.joblib"]}}),
        encoding="utf-8")
    (tasks / "m1__w__fold0__C1.json").write_text(json.dumps({"status": "done", "result": {"log_loss": 0.5}}),
                                                  encoding="utf-8")
    return models, tasks


def test_manifest_records_and_guard(tmp_path):
    models, tasks = setup(tmp_path)
    m = MF.build(models, tasks)
    assert m["n_models"] == 3
    rec = {r["file"]: r for r in m["models"]}
    assert rec["m2_w.txt"]["n_trees"] == 120
    assert rec["m2_w.txt"]["recalibration"]["file"] == "platt_m2_w.json"
    assert rec["m1_w.joblib"]["config"]["selected_C"] == 1.0
    assert rec["m1_w.joblib"]["recalibration"].startswith("none")
    assert rec["platt_m2_w.json"]["step"] == 2
    (models / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    assert G.manifest_ok(models / "manifest.json") == (True, "ok")
    (models / "m2_w.txt").write_text("tree changed", encoding="utf-8")
    assert G.manifest_ok(models / "manifest.json")[0] is False


def test_manifest_refuses_unknown_and_missing_files(tmp_path):
    models, tasks = setup(tmp_path)
    (models / "stray.bin").write_bytes(b"x")
    with pytest.raises(ValueError):
        MF.build(models, tasks)
    (models / "stray.bin").unlink()
    (models / "m1_w.joblib").unlink()
    with pytest.raises(FileNotFoundError):
        MF.build(models, tasks)
