"""D37 chain (checks decided after the independent review): training, freeze, single evaluation run twice.

One resumable queue (wall.runctl: low priority, PAUSE / STOP files, resume, progress) in
outputs/run/posthoc/:
  1. preparation (training and validation rows only): history without the 2020 results (P2a), with a
     reproduction check (the same code with 2020 kept must rebuild the main history exactly);
  2. training of the 6 D37 models (models/posthoc/, C of the main models, no search); validation: leakage
     alarm only; manifest models/posthoc/manifest.json;
  3. checks: no failed task, main and robustness manifests intact, no leakage alarm, post-hoc manifest
     intact. Only if all hold: commit of the manifest and training tables, then the annotated tag
     `p06-posthoc-frozen`, both local (pushed only with `--push`, as in wall.run_robustness). Otherwise the
     chain stops: no tag, no evaluation;
  4. single evaluation (python -m wall.evaluate_posthoc), run twice, hash comparison.
The report (python -m wall.posthoc_report) and its commit are made by hand after reading the results.

Usage:
    python -m wall.run_posthoc --detach           # local commits and tag, no push
    python -m wall.run_posthoc --detach --push    # same, and push them to origin
    python -m wall.run_status posthoc
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from wall import evaluate as EV
from wall import guard as G
from wall import ladder as LD
from wall import posthoc as PH
from wall import robustness as RB
from wall import runctl as RC
from wall.config import load_run, project_path
from wall.data import KEYS
from wall.matrices import finalise, load_frame
from wall.run_robustness import (M1_BLAS_THREADS, commit, counts, git, git_head, push, push_flags,
                                 tables_from_tasks, verify_flags)
from wall.run_validation import metric_row

EST = {"M1": 120, "M1-H": 40}


class Context:
    def __init__(self, cfg: dict, models: Path):
        self.cfg, self.models = cfg, models
        self.models.mkdir(parents=True, exist_ok=True)
        self._base: dict[str, pd.DataFrame] = {}

    def base(self, period: str) -> pd.DataFrame:
        if period not in self._base:
            self._base[period] = load_frame(period, cfg=self.cfg)
        return self._base[period]

    def frame(self, p: str, period: str, label: str, history: bool) -> pd.DataFrame:
        f = self.base(period)
        if PH.SPECS[p].get("history") == "no2020":
            h = pd.read_parquet(PH.cache_dir() / "history_no2020_open.parquet")
            f = finalise({period: PH.replace_history(f, h)}, self.cfg["compute"]["dtype"],
                         train=self.base("train"))[period]
        f = f[f[label].notna()]
        if history:
            f = f[f["has_history"]]
        return f.reset_index(drop=True)


def score(models: Path, spec: dict, frame: pd.DataFrame) -> np.ndarray:
    pipe = joblib.load(models / spec["file"])
    feats = LD.m1_columns(history=spec["history"], **PH.columns(spec["p"]))
    return pipe.predict_proba(LD.m1_input(frame, feats))[:, 1]


def training_tasks(ctx: Context, runner: RC.Runner) -> list[RC.Task]:
    cfg, lg = ctx.cfg, ctx.cfg["logistic"]
    main_tasks = project_path(cfg["paths"]["run_dir"], "tasks")
    tasks: list[RC.Task] = []

    def add(id_, fn, group, deps=(), est=None):
        tasks.append(RC.Task(id_, fn, group=group, depends_on=tuple(deps), est_seconds=est))

    def prep_history():
        out = {}
        parts = []
        for period in ("train", "validation"):
            f = ctx.base(period)
            keys = f[[*KEYS, "year"]]
            same = PH.history(keys, ["train", "validation"], exclude_years=())
            ref = f[[*KEYS, "hist_n_earlier", "has_history"]]
            rep = PH.history_changes(ref, same)
            if rep["count_changed"] or rep["lost_history"] or rep["gained_history"]:
                raise RuntimeError(f"history code does not reproduce the main history ({period}): {rep}")
            h = PH.history(keys, ["train", "validation"])
            out[period] = PH.history_changes(ref, h)
            parts.append(h)
        pd.concat(parts, ignore_index=True).to_parquet(PH.cache_dir() / "history_no2020_open.parquet", index=False)
        return dict(step="history without 2020 (training, validation)", reproduction="exact", changes=out)

    add("prep__history", prep_history, "0 Preparation", est=300)

    def train(spec):
        def fn():
            from threadpoolctl import threadpool_limits
            p, m, label = spec["p"], spec["model"], spec["label"]
            st = RB.main_settings(main_tasks, label)
            f = ctx.frame(p, "train", label, spec["history"])
            y = f[label].to_numpy("float64").astype(int)
            cols = PH.columns(p)
            C = st["m1h_C"] if spec["history"] else st["m1_C"]
            feats = LD.m1_columns(history=spec["history"], **cols)
            pipe = LD.m1_pipeline(C, history=spec["history"], df=lg["spline_df"], max_iter=lg["max_iter"],
                                  seed=cfg["seed"], **cols)
            t0 = time.perf_counter()
            with threadpool_limits(M1_BLAS_THREADS):
                pipe.fit(LD.m1_input(f, feats), y)
            joblib.dump(pipe, ctx.models / spec["file"])
            it = int(pipe[-1].n_iter_[0])
            return dict(p=p, model=m, label=label, status=PH.STATUS, **counts(y),
                        n_editions=int(f.groupby(["race", "year"], observed=True).ngroups), files=[spec["file"]],
                        C=C, C_from=f"main {'M1-H' if spec['history'] else 'M1'} {label}", n_iter=it,
                        converged=it < lg["max_iter"], features=feats, fit_seconds=round(time.perf_counter() - t0, 1))
        return fn

    specs = PH.model_list()
    ids = []
    for spec in specs:
        tid = f"train__{spec['name']}"
        ids.append(tid)
        add(tid, train(spec), f"1 Training {spec['p']}", ["prep__history"] if spec["p"] == "P2a" else [],
            EST[spec["model"]])

    def validate():
        rows = []
        for spec in specs:
            f = ctx.frame(spec["p"], "validation", spec["label"], spec["history"])
            y = f[spec["label"]].to_numpy("float64").astype(int)
            rec = dict(p=spec["p"], model=spec["model"], label=spec["label"],
                       population="history" if spec["history"] else "all", stage="raw", status=PH.STATUS,
                       **metric_row(y, score(ctx.models, spec, f)))
            rec["leakage_alarm"] = bool(EV.leakage_alarm(rec["pr_auc"], rec["roc_auc"]))
            rows.append(rec)
        return dict(metrics=rows, files=[], leakage_alarm=any(r["leakage_alarm"] for r in rows))

    add("validate__all", validate, "2 Validation", ids, est=120)
    add("manifest", lambda: build_manifest(ctx.models, runner.tasks_dir), "3 Manifest",
        [t.id for t in tasks], est=10)
    return tasks


def build_manifest(models: Path, tasks_dir: Path) -> dict:
    recs = {}
    for p in sorted(tasks_dir.glob("train__*.json")):
        r = json.loads(p.read_text(encoding="utf-8")).get("result") or {}
        for f in r.get("files", []):
            recs[f] = dict(file=f, task=p.stem, status=PH.STATUS,
                           **{k: r[k] for k in ("p", "model", "label", "C", "C_from", "n_rows", "positives",
                                                "prevalence", "n_editions") if k in r})
    files = sorted(p.name for p in models.iterdir() if p.is_file() and p.name != "manifest.json")
    if set(files) != set(recs):
        raise RuntimeError(f"manifest: files {sorted(set(files) ^ set(recs))} without a matching task")
    m = dict(created=RC.now(), purpose="post-hoc checks decided after the independent review (D37), frozen before "
             "their single test evaluation", main_tag=G.FROZEN_TAG, robustness_tag=G.ROBUSTNESS_TAG,
             code_commit=git_head(),
             models=[{**recs[f], "sha256": G.sha256(models / f), "bytes": (models / f).stat().st_size} for f in files])
    (models / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    return dict(models=len(files), manifest=str(models / "manifest.json"))


def chain_tasks(ctx: Context, runner: RC.Runner, train_tasks: list[RC.Task], log) -> list[RC.Task]:
    out_tables = project_path("outputs", "tables")
    tasks: list[RC.Task] = []
    exe = Path(sys.executable).with_name("python.exe")
    py = str(exe) if exe.exists() else sys.executable

    def add(id_, fn, group, deps=(), est=None):
        tasks.append(RC.Task(id_, fn, group=group, depends_on=tuple(deps), est_seconds=est))

    def checks_and_tag():
        status = {t.id: (json.loads(runner.done_path(t.id).read_text(encoding="utf-8")).get("status")
                         if runner.done_path(t.id).exists() else "missing") for t in train_tasks}
        not_done = sorted(k for k, v in status.items() if v != "done")
        main_ok, why = G.manifest_ok(project_path("models", "manifest.json"))
        rob_ok, rob_why = G.manifest_ok(G.robustness_manifest())
        ph_ok, ph_why = G.manifest_ok(G.posthoc_manifest())
        tr, va = tables_from_tasks(runner.tasks_dir)
        alarms = va[va["leakage_alarm"]][["p", "model", "label"]].to_dict("records") if len(va) else []
        checks = dict(no_failed_task=not not_done, failed_or_missing=not_done, main_manifest_ok=main_ok,
                      main_manifest_detail=why, robustness_manifest_ok=rob_ok, no_leakage_alarm=not alarms,
                      alarms=alarms, posthoc_manifest_ok=ph_ok)
        log.info("checks: %s", checks)
        if not (checks["no_failed_task"] and main_ok and rob_ok and not alarms and ph_ok):
            raise RuntimeError(f"freeze checks failed, no tag and no evaluation: {checks}")
        tr.to_csv(out_tables / "posthoc_training.csv", index=False)
        va.to_csv(out_tables / "posthoc_validation.csv", index=False)
        n = len(json.loads(G.posthoc_manifest().read_text(encoding="utf-8"))["models"])
        c = commit(["models/posthoc/manifest.json", "outputs/tables/posthoc_training.csv",
                    "outputs/tables/posthoc_validation.csv"],
                   f"Freeze the D37 post-hoc models\n\n{n} models hashed in models/posthoc/manifest.json, trained on "
                   "training rows with the C of the main\nmodels; validation used for the leakage alarm only. "
                   "Checks decided after the independent review.", log)
        msg = (f"D37 post-hoc models frozen (checks decided after the independent review): {n} models in "
               f"models/posthoc/manifest.json.\n\nFreeze checks (all required for this tag):\n"
               f"- no failed preparation, training, validation or manifest task: {checks['no_failed_task']}\n"
               f"- main manifest intact (manifest_ok): {main_ok} ({why})\n"
               f"- robustness manifest intact: {rob_ok} ({rob_why})\n"
               f"- no leakage alarm on validation (PR-AUC > 0.90 or ROC-AUC > 0.95): {not alarms}\n")
        if G.verify_mode():
            log.info("verification replay: no tag created (published tag %s kept)", G.POSTHOC_TAG)
            return dict(checks=checks, commit=c, tag="not created (verification replay)")
        mf = PH.cache_dir() / "tag_message.txt"
        mf.write_bytes(msg.encode("utf-8"))
        code, out = git("tag", "-a", G.POSTHOC_TAG, "-F", str(mf))
        if code:
            raise RuntimeError(f"git tag failed: {out}")
        pc, pout = push("origin", G.POSTHOC_TAG)
        return dict(checks=checks, commit=c, tag=G.POSTHOC_TAG, tag_object=git("rev-parse", G.POSTHOC_TAG)[1],
                    tag_pushed=pc == 0, tag_push_output=pout[-300:] if pc else "")

    add("checks_and_tag", checks_and_tag, "4 Freeze", [t.id for t in train_tasks], est=30)

    def run_module(args: list[str]):
        def fn():
            t0 = time.perf_counter()
            p = subprocess.run([py, "-m", *args], cwd=project_path(), capture_output=True, text=True,
                               encoding="utf-8", errors="replace",
                               creationflags=0x08000000 if os.name == "nt" else 0)
            if p.returncode:
                raise RuntimeError(f"{' '.join(args)} exited {p.returncode}: {p.stderr[-1500:]}")
            return dict(command=" ".join(args), seconds=round(time.perf_counter() - t0), stdout=p.stdout[-1500:])
        return fn

    add("evaluate_run1", run_module(["wall.evaluate_posthoc"]), "5 Evaluation", ["checks_and_tag"], est=1800)
    add("evaluate_run2", run_module(["wall.evaluate_posthoc", "--out", "data/rerun_posthoc"]), "5 Evaluation",
        ["evaluate_run1"], est=1800)

    def determinism():
        from wall.determinism import compare
        res = compare(out_tables, project_path("data", "rerun_posthoc", "tables"),
                      project_path("data", "predictions", "posthoc"),
                      project_path("data", "rerun_posthoc", "predictions"), pattern="posthoc_test_*.csv",
                      predictions=None)
        (out_tables / "posthoc_determinism.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        return {k: v for k, v in res.items() if k != "files"}

    add("determinism", determinism, "5 Evaluation", ["evaluate_run2"], est=10)
    return tasks


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    verify_flags(argv)
    push_flags(argv)
    cfg = load_run()
    rd = RC.run_dir(cfg) / "posthoc"
    rd.mkdir(parents=True, exist_ok=True)
    lock = rd / "chain.lock"
    if lock.exists():
        from wall.run_status import process_alive
        if process_alive(int(lock.read_text() or 0)):
            print("post-hoc chain already running")
            return 1
    if "--detach" in argv:
        if (rd / "STOP").exists():
            (rd / "STOP").unlink()
        pid = RC.launch_detached("wall.run_posthoc")
        print(f"post-hoc chain started in the background (pid {pid}); python -m wall.run_status posthoc")
        return 0
    lock.write_text(str(os.getpid()))
    log = RC.setup_logging(rd / "posthoc.log")
    try:
        if cfg["compute"]["low_priority"]:
            RC.set_low_priority()
        ok, why = G.manifest_ok(project_path("models", "manifest.json"))
        log.info("start: main manifest_ok %s (%s)", ok, why)
        if not ok:
            raise RuntimeError(f"main manifest check failed at start: {why}")
        (rd / f"env_posthoc_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(
            {**RC.environment(), "run_config": cfg}, indent=1), encoding="utf-8")
        runner = RC.Runner("posthoc", rd, poll_seconds=cfg["paths"]["pause_poll_seconds"], log=log)
        ctx = Context(cfg, G.posthoc_manifest().parent)
        tr = training_tasks(ctx, runner)
        with RC.keep_awake(cfg["compute"]["keep_awake"]):
            st = runner.run(tr + chain_tasks(ctx, runner, tr, log))
        log.info("posthoc chain finished: %s", st)
    except Exception:
        log.exception("posthoc chain crashed")
        raise
    finally:
        lock.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
