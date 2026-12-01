"""Model manifest (session 2, step 3): models/manifest.json.

For every file in models/ the manifest records its SHA-256, the model it belongs to, its configuration
(penalty C, LightGBM parameters), its number of trees, its recalibration (Platt for M2 / M2-H) and the
training rows used (counts only). It is the reference of the test guard (wall.guard.manifest_ok): test
rows open only if the tag `p06-models-frozen` exists and every hash still matches.

Sources: step-1 task results (outputs/run/tasks/*.json, aggregates only) and the step-2 files
written by wall.run_validation (models/platt_*.json, models/thresholds_top10.json).

Usage:
    python -m wall.manifest
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from wall.config import load_run, project_path
from wall.guard import sha256

MANIFEST = "manifest.json"
COUNT_KEYS = ("n_rows", "positives", "prevalence")
CONFIG_KEYS = ("selected_C", "C", "C_from", "selected_config", "params", "config_from", "tau",
               "n_iter", "converged", "n_columns")


def platt_file(model: str, label: str) -> str | None:
    if model == "M2":
        return f"platt_m2_{label}.json"
    if model == "M2-H":
        return f"platt_m2h_{label}.json"
    return None


def task_records(tasks_dir: Path) -> dict[str, dict]:
    """file name -> record, from the step-1 task results that list model files."""
    out = {}
    for p in sorted(tasks_dir.glob("*.json")):
        t = json.loads(p.read_text(encoding="utf-8"))
        r = t.get("result") or {}
        for f in r.get("files", []):
            rec = dict(file=f, task=p.stem, step=1, model=r.get("model"), label=r.get("label"))
            rec["config"] = {k: r[k] for k in CONFIG_KEYS if k in r}
            if "n_trees" in r:
                rec["n_trees"] = r["n_trees"]
            if "features" in r:
                rec["features"] = r["features"]
            rec["training_rows"] = {k: r[k] for k in COUNT_KEYS if k in r} or None
            pf = platt_file(r.get("model"), r.get("label"))
            rec["recalibration"] = ({"method": "Platt scaling", "file": pf} if pf
                                    else "none (plan v1 §5: only M2 and M2-H are recalibrated)")
            out[f] = rec
    return out


def build(models_dir: Path, tasks_dir: Path, extra: dict | None = None) -> dict:
    recs = task_records(tasks_dir)
    files = sorted(p.name for p in models_dir.iterdir() if p.is_file() and p.name != MANIFEST)
    models = []
    for f in files:
        if f in recs:
            rec = recs[f]
        elif f.startswith("platt_") or f == "thresholds_top10.json":
            content = json.loads((models_dir / f).read_text(encoding="utf-8"))
            rec = dict(file=f, task="wall.run_validation", step=2,
                       model="Platt parameters" if f.startswith("platt_") else "Top-10 % risk thresholds",
                       label=content.get("label"), config=content, training_rows=None,
                       recalibration=None)
        else:
            raise ValueError(f"{f} in {models_dir} is not produced by any known task: refusing to hash it blindly")
        models.append({**rec, "sha256": sha256(models_dir / f), "bytes": (models_dir / f).stat().st_size})
    missing = sorted(set(recs) - set(files))
    if missing:
        raise FileNotFoundError(f"model files listed by tasks but absent from {models_dir}: {missing}")
    return {**(extra or {}), "n_models": len(models), "models": models}


def git_head() -> str:
    out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_path(), capture_output=True, text=True)
    return out.stdout.strip()


def main() -> int:
    cfg = load_run()
    models_dir = project_path(cfg["paths"]["models_dir"])
    tasks_dir = project_path(cfg["paths"]["run_dir"], "tasks")
    extra = dict(project="Project 06 — Can we predict hitting the marathon wall?",
                 created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), code_commit=git_head(),
                 analysis_plan_tag="p06-analysis-plan-v1", seed=cfg["seed"],
                 training_period="editions <= 2019 (78 editions)",
                 validation_period="editions 2021-2022 (14 editions): Platt and top-10 % thresholds only",
                 test_period="editions 2023-2026: never read before the tag p06-models-frozen",
                 run_config=cfg)
    m = build(models_dir, tasks_dir, extra)
    out = models_dir / MANIFEST
    out.write_text(json.dumps(m, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"written {out}: {m['n_models']} files hashed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
