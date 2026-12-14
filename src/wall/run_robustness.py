"""Session 4 night chain (D35, D36): robustness training, freeze, single evaluation, subgroups.

One resumable queue (wall.runctl: low priority, PAUSE / STOP files, resume, progress) in
outputs/run/robustness/, in this order:
  1. preparation (training and validation rows only): R6 / R7 labels, R5 history with medium links;
     training of the 39 robustness models (models/robustness/, settings of the main models, D35 a);
     validation: Platt recalibration of every M2 / M2-H variant and the leakage alarm; manifest
     models/robustness/manifest.json;
  2. checks: no failed task, main manifest intact (wall.guard.manifest_ok), no leakage alarm. Only if all
     three hold: commit of the manifest and training tables, then the annotated tag
     `p06-robustness-frozen` (check results in its message), both local; pushed only with `--push`. Otherwise
     the chain stops: no tag, no evaluation;
  3. single robustness evaluation (python -m wall.evaluate_robustness), run twice with hash comparison;
  4. subgroups D36 from the saved predictions of the main models (python -m wall.subgroups);
  5. research/modelling/robustness_report.md, then commit of the report and tables (pushed only with
     `--push`); summary in outputs/run/session4_summary.md.

Git side effects: the chain creates local commits and the local freeze tag; it never pushes unless `--push`
is given (sets WALL_PUSH=1 for the detached process); WALL_NO_PUSH=1 forbids pushing even with `--push`;
`--verify` creates no commit and no tag.

Usage:
    python -m wall.run_robustness --detach     # background, low priority; local commits and tag, no push
    python -m wall.run_robustness --detach --push   # same, and push the commits and the tag to origin
    python -m wall.run_status robustness       # progress (in French)
    python -m wall.run_robustness --smoke DIR  # code-path check on 3 % of the training rows: steps 1-2
                                               # without git, models and run files under DIR
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from wall import baselines as BL
from wall import evaluate as EV
from wall import guard as G
from wall.envflags import env_flag
from wall import ladder as LD
from wall import robustness as RB
from wall import runctl as RC
from wall import validate as VA
from wall.config import load_run, project_path
from wall.data import KEYS
from wall.matrices import finalise, load_frame
from wall.run_validation import metric_row

M1_BLAS_THREADS = 4                     # session-2 lesson (D35 a)
EST = {"B1": 5, "M1": 120, "M1-H": 30, "M2": 70, "M2-H": 15}


class Context:
    """Frames of the robustness variants (training and validation rows only), cached per process."""

    def __init__(self, cfg: dict, models: Path, smoke: float | None = None):
        self.cfg, self.models, self.smoke = cfg, models, smoke
        self.models.mkdir(parents=True, exist_ok=True)
        self._base: dict[str, pd.DataFrame] = {}
        self._cache: dict = {}

    def base(self, period: str) -> pd.DataFrame:
        if period not in self._base:
            f = load_frame(period, cfg=self.cfg)
            if self.smoke:                                     # code-path check only
                f = f.sample(frac=self.smoke, random_state=self.cfg["seed"]).reset_index(drop=True)
            self._base[period] = f
        return self._base[period]

    def frame(self, r: str, period: str, label: str, history: bool) -> pd.DataFrame:
        key = (r, period, label, history)
        if key in self._cache:
            return self._cache[key]
        if len(self._cache) > 2:
            self._cache = {}
            gc.collect()
        s = RB.SPECS[r]
        f = self.base(period)
        if r == "R1":
            f = RB.add_rank_all(f)
        if s.get("exclude_race"):
            f = f[f["race"].astype(str) != s["exclude_race"]]
        if s.get("history") == "robust":
            h = pd.read_parquet(RB.cache_dir() / "history_open.parquet")
            hist_cols = [c for c in h.columns if c.startswith("hist_")] + ["has_history"]
            f = f.drop(columns=hist_cols).merge(h, on=KEYS, how="left", validate="one_to_one")
            f["has_history"] = f["has_history"].fillna(False).astype(bool)
            f = finalise({period: f}, self.cfg["compute"]["dtype"], train=self.base("train"))[period]
        if label in RB.ROB_LABELS:
            lab = pd.read_parquet(RB.cache_dir() / "labels_open.parquet", columns=[*KEYS, label])
            f = f.merge(lab, on=KEYS, how="left", validate="one_to_one")
        f = f[f[label].notna()]
        if history:
            f = f[f["has_history"]]
        f = f.reset_index(drop=True)
        self._cache[key] = f
        return f


def counts(y) -> dict:
    y = np.asarray(y, dtype="float64")
    return dict(n_rows=int(len(y)), positives=int(np.nansum(y)), prevalence=float(np.nanmean(y)))


# ---------------------------------------------------------------- scoring (shared with the evaluation)


def score(models: Path, spec: dict, frame: pd.DataFrame, cfg: dict) -> np.ndarray:
    """Raw score of one robustness model (`spec` from robustness.model_list) on `frame`."""
    r, m = spec["r"], spec["model"]
    path = models / spec["file"]
    if m == "B1":
        return BL.B1Var.from_json(json.loads(path.read_text(encoding="utf-8"))).predict(frame)
    cols = RB.columns(r, spec["history"])
    if m in ("M1", "M1-H"):
        pipe = joblib.load(path)
        feats = LD.m1_columns(history=spec["history"], **cols)
        return pipe.predict_proba(LD.m1_input(frame, feats))[:, 1]
    import lightgbm as lgb
    b = lgb.Booster(model_file=str(path))
    X, _ = LD.lgb_matrix(frame, LD.lgb_columns(history=spec["history"], **cols))
    return b.predict(X, num_threads=cfg["compute"]["num_threads"])


def platt_path(models: Path, spec: dict) -> Path:
    return models / f"platt_{spec['name']}.json"


# ---------------------------------------------------------------- tasks


def training_tasks(ctx: Context, runner: RC.Runner) -> list[RC.Task]:
    cfg, lg = ctx.cfg, ctx.cfg["logistic"]
    main_tasks = project_path(cfg["paths"]["run_dir"], "tasks")
    tasks: list[RC.Task] = []

    def add(id_, fn, group, deps=(), est=None):
        tasks.append(RC.Task(id_, fn, group=group, depends_on=tuple(deps), est_seconds=est))

    def prep_labels():
        lab, checks = RB.load_variant_labels(["train", "validation"])
        for p, c in checks.items():
            if min(c["reproduce_peers"], c["reproduce_gamma"]) < 0.9999:
                raise RuntimeError(f"variant-label code does not reproduce the frozen wall_v2 ({p}): {c}")
        lab.to_parquet(RB.cache_dir() / "labels_open.parquet", index=False)
        return dict(step="R6/R7 labels (training, validation)", checks=checks)

    def prep_history():
        keys = pd.concat([load_frame(p, columns=[*KEYS, "year", "has_history"], cfg=cfg)
                          for p in ("train", "validation")], ignore_index=True)
        h = RB.robust_history(keys[[*KEYS, "year"]], ["train", "validation"])
        both = keys.merge(h[[*KEYS, "has_history"]], on=KEYS, suffixes=("_main", "_robust"))
        kept = float(both.loc[both.has_history_main, "has_history_robust"].mean())
        if kept < 0.999:
            raise RuntimeError(f"robust history loses main-link history ({kept:.4f} kept)")
        h.to_parquet(RB.cache_dir() / "history_open.parquet", index=False)
        return dict(step="R5 history with link_robust (training, validation)", rows=int(len(h)),
                    history_main=int(both.has_history_main.sum()), history_robust=int(both.has_history_robust.sum()),
                    main_history_kept=kept)

    add("prep__labels", prep_labels, "0 Preparation", est=600)
    add("prep__history", prep_history, "0 Preparation", est=600)

    def train(spec):
        def fn():
            from threadpoolctl import threadpool_limits
            r, m, label, base = spec["r"], spec["model"], spec["label"], spec["base_label"]
            st = RB.main_settings(main_tasks, base)
            f = ctx.frame(r, "train", label, spec["history"])
            y = f[label].to_numpy("float64").astype(int)
            cols = RB.columns(r, spec["history"])
            t0 = time.perf_counter()
            out = dict(r=r, model=m, label=label, base_label=base, status=RB.STATUS, **counts(y),
                       n_editions=int(f.groupby(["race", "year"], observed=True).ngroups), files=[spec["file"]])
            if m == "B1":
                b = BL.B1Var(**RB.SPECS[r]["b1"]) if "b1" in RB.SPECS[r] else BL.B1Var()
                b.fit(f, y)
                (ctx.models / spec["file"]).write_text(json.dumps(b.to_json()), encoding="utf-8")
                out.update(b1_keys=b.keys, b1_fixed_deciles=b.fixed, b1_cells=int(len(b.full_)))
            elif m in ("M1", "M1-H"):
                C = st["m1h_C"] if spec["history"] else st["m1_C"]
                feats = LD.m1_columns(history=spec["history"], **cols)
                pipe = LD.m1_pipeline(C, history=spec["history"], df=lg["spline_df"], max_iter=lg["max_iter"],
                                      seed=cfg["seed"], **cols)
                with threadpool_limits(M1_BLAS_THREADS):
                    pipe.fit(LD.m1_input(f, feats), y)
                joblib.dump(pipe, ctx.models / spec["file"])
                it = int(pipe[-1].n_iter_[0])
                out.update(C=C, C_from=f"main {'M1-H' if spec['history'] else 'M1'} {base}", n_iter=it,
                           converged=it < lg["max_iter"], features=feats)
            else:
                import lightgbm as lgb
                sel = st["m2h"] if spec["history"] else st["m2"]
                feats = LD.lgb_columns(history=spec["history"], **cols)
                X, cat = LD.lgb_matrix(f, feats)
                extra = {}
                if RB.SPECS[r].get("monotone"):
                    extra["monotone_constraints"] = [1 if c in RB.SPECS[r]["monotone"] else 0 for c in feats]
                d = lgb.Dataset(X, y.astype("float32"), categorical_feature=cat, params=LD.lgb_dataset_params(cfg))
                b = lgb.train(LD.lgb_params(cfg, sel["params"], **extra), d, num_boost_round=sel["n_trees"])
                b.save_model(str(ctx.models / spec["file"]))
                out.update(params=sel["params"], n_trees=sel["n_trees"],
                           config_from=f"main {'M2-H' if spec['history'] else 'M2'} {base}", features=feats,
                           monotone=list(RB.SPECS[r].get("monotone", ())))
                del X, d, b
                gc.collect()
            out["fit_seconds"] = round(time.perf_counter() - t0, 1)
            return out
        return fn

    specs = RB.model_list()
    train_ids = {}
    for spec in specs:
        deps = []
        if spec["label"] in RB.ROB_LABELS:
            deps.append("prep__labels")
        if RB.SPECS[spec["r"]].get("history") == "robust":
            deps.append("prep__history")
        tid = f"train__{spec['name']}"
        train_ids[spec["name"]] = tid
        add(tid, train(spec), f"1 Training {spec['r']}", deps, EST[spec["model"]])

    def validate(r):
        def fn():
            rows, platt = [], {}
            for spec in [s for s in specs if s["r"] == r]:
                f = ctx.frame(r, "validation", spec["label"], spec["history"])
                y = f[spec["label"]].to_numpy("float64").astype(int)
                p = score(ctx.models, spec, f, cfg)
                base = dict(r=r, model=spec["model"], label=spec["label"], population="history" if spec["history"]
                            else "all", status=RB.STATUS)
                rec = dict(**base, stage="raw", **metric_row(y, p))
                rec["leakage_alarm"] = bool(EV.leakage_alarm(rec["pr_auc"], rec["roc_auc"]))
                rows.append(rec)
                if spec["model"] in ("M2", "M2-H"):
                    pa = VA.platt_fit(y, p)
                    platt_path(ctx.models, spec).write_text(json.dumps(
                        {**pa, "fitted_on": "validation editions 2021-2022", "model": spec["name"]}), encoding="utf-8")
                    platt[spec["name"]] = pa
                    rec2 = dict(**base, stage="platt", **metric_row(y, VA.platt_apply(p, pa["a"], pa["b"])))
                    rec2["leakage_alarm"] = bool(EV.leakage_alarm(rec2["pr_auc"], rec2["roc_auc"]))
                    rows.append(rec2)
            return dict(r=r, metrics=rows, platt=platt, files=[platt_path(ctx.models, s).name for s in specs
                                                               if s["r"] == r and s["model"] in ("M2", "M2-H")],
                        leakage_alarm=any(x["leakage_alarm"] for x in rows))
        return fn

    for r in RB.SPECS:
        ids = [train_ids[s["name"]] for s in specs if s["r"] == r]
        if ids:
            add(f"validate__{r}", validate(r), "2 Validation and Platt", ids, est=60)

    def manifest():
        return build_manifest(ctx.models, runner.tasks_dir)

    add("manifest", manifest, "3 Manifest", [t.id for t in tasks], est=10)
    return tasks


def build_manifest(models: Path, tasks_dir: Path) -> dict:
    """models/robustness/manifest.json: SHA-256 of every robustness file with its configuration."""
    recs = {}
    for p in sorted(tasks_dir.glob("*.json")):
        t = json.loads(p.read_text(encoding="utf-8"))
        r = t.get("result") or {}
        for f in r.get("files", []):
            keep = ("r", "model", "label", "base_label", "C", "C_from", "params", "n_trees", "config_from",
                    "monotone", "b1_keys", "b1_fixed_deciles", "n_rows", "positives", "prevalence", "n_editions")
            recs[f] = dict(file=f, task=p.stem, status=RB.STATUS, **{k: r[k] for k in keep if k in r})
    files = sorted(p.name for p in models.iterdir() if p.is_file() and p.name != "manifest.json")
    unknown = sorted(set(files) - set(recs))
    missing = sorted(set(recs) - set(files))
    if unknown or missing:
        raise RuntimeError(f"manifest: files without task {unknown}, task files missing {missing}")
    models_out = [{**recs[f], "sha256": G.sha256(models / f), "bytes": (models / f).stat().st_size} for f in files]
    m = dict(created=RC.now(), purpose="robustness models of plan v1 §8 (D35), frozen before any test row is read",
             main_tag=G.FROZEN_TAG, code_commit=git_head(), models=models_out)
    (models / "manifest.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    return dict(models=len(models_out), manifest=str(models / "manifest.json"))


# ---------------------------------------------------------------- git and chain steps


def git(*args: str) -> tuple[int, str]:
    p = subprocess.run(["git", *args], cwd=project_path(), capture_output=True, text=True, encoding="utf-8",
                       creationflags=0x08000000 if os.name == "nt" else 0)
    return p.returncode, (p.stdout + p.stderr).strip()


def git_head() -> str:
    return git("rev-parse", "--short", "HEAD")[1]


def push_enabled() -> bool:
    """Push only when asked: WALL_PUSH true (set by `--push`) and WALL_NO_PUSH not true."""
    return env_flag("WALL_PUSH") and not env_flag("WALL_NO_PUSH")


def push_flags(argv: list[str]) -> bool:
    """`--push`: allow the chain to push its commits and tag (inherited by the detached process)."""
    if "--push" in argv:
        os.environ["WALL_PUSH"] = "1"
    return push_enabled()


def push(*args: str) -> tuple[int, str]:
    """git push, only with `--push` (WALL_PUSH); by default commits and tags stay in the local repository."""
    if not push_enabled():
        return 1, "push skipped (no --push: commits and tags stay local)"
    return git("push", *args)


def verify_flags(argv: list[str]) -> bool:
    """`--verify`: verification replay in a clone that already holds the published tags (README). Sets
    WALL_VERIFY (guard reports a differing manifest instead of refusing) and WALL_NO_PUSH; commits and tags are
    skipped. Inherited by the detached process and the evaluation subprocesses."""
    if "--verify" in argv:
        os.environ["WALL_VERIFY"] = "1"
        os.environ["WALL_NO_PUSH"] = "1"
    return G.verify_mode()


def commit(paths: list[str], message: str, log) -> dict:
    """Commit `paths` (message written UTF-8 without BOM), then push if `--push` was given; push failures are
    reported, not fatal.
    Skipped entirely in a verification replay."""
    if G.verify_mode():
        log.info("verification replay: commit skipped (%s)", ", ".join(paths))
        return dict(commit="skipped (verification replay)", pushed=False, push_output="")
    msg = RB.cache_dir() / "commit_message.txt"
    msg.write_bytes((message.rstrip() + "\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n").encode("utf-8"))
    code, out = git("add", "--", *paths)
    if code:
        raise RuntimeError(f"git add failed: {out}")
    code, out = git("commit", "-F", str(msg), "--", *paths)
    if code and "nothing to commit" not in out:
        raise RuntimeError(f"git commit failed: {out}")
    pc, pout = push()
    log.info("commit: %s | push: %s", out.splitlines()[0] if out else "", "ok" if pc == 0 else pout)
    return dict(commit=git_head(), pushed=pc == 0, push_output=pout[-300:] if pc else "")


def tables_from_tasks(tasks_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr, va = [], []
    for p in sorted(tasks_dir.glob("*.json")):
        t = json.loads(p.read_text(encoding="utf-8"))
        r = t.get("result") or {}
        if p.stem.startswith("train__"):
            tr.append({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()
                       if k not in ("files", "features")} | {"seconds": t.get("seconds")})
        if p.stem.startswith("validate__"):
            va += r.get("metrics", [])
    return pd.DataFrame(tr), pd.DataFrame(va)


def chain_tasks(ctx: Context, runner: RC.Runner, train_tasks: list[RC.Task], log) -> list[RC.Task]:
    cfg = ctx.cfg
    out_tables = project_path("outputs", "tables")
    tasks: list[RC.Task] = []
    py = str(Path(sys.executable).with_name("python.exe")) if Path(sys.executable).with_name("python.exe").exists() else sys.executable

    def add(id_, fn, group, deps=(), est=None):
        tasks.append(RC.Task(id_, fn, group=group, depends_on=tuple(deps), est_seconds=est))

    def checks_and_tag():
        status = {t.id: (json.loads(runner.done_path(t.id).read_text(encoding="utf-8")).get("status")
                         if runner.done_path(t.id).exists() else "missing") for t in train_tasks}
        not_done = sorted(k for k, v in status.items() if v != "done")
        main_ok, why = G.manifest_ok(project_path("models", "manifest.json"))
        _, va = tables_from_tasks(runner.tasks_dir)
        alarms = va[va["leakage_alarm"]][["r", "model", "label", "stage"]].to_dict("records") if len(va) else []
        rob_ok, rob_why = G.manifest_ok(G.robustness_manifest())
        checks = dict(no_failed_task=not not_done, failed_or_missing=not_done, main_manifest_ok=main_ok,
                      main_manifest_detail=why, no_leakage_alarm=not alarms, alarms=alarms,
                      robustness_manifest_ok=rob_ok)
        log.info("checks: %s", checks)
        if not (checks["no_failed_task"] and main_ok and not alarms and rob_ok):
            raise RuntimeError(f"freeze checks failed, no tag and no evaluation: {checks}")
        tr, va = tables_from_tasks(runner.tasks_dir)
        tr.to_csv(out_tables / "rob_training.csv", index=False)
        va.to_csv(out_tables / "rob_validation.csv", index=False)
        n = len(json.loads(G.robustness_manifest().read_text(encoding="utf-8"))["models"])
        c = commit(["models/robustness/manifest.json", "outputs/tables/rob_training.csv",
                    "outputs/tables/rob_validation.csv"],
                   f"Freeze the robustness models (session 4, D35)\n\n{n} files hashed in models/robustness/"
                   "manifest.json (39 models and their Platt parameters), trained on training rows with the\n"
                   "settings of the main models; validation used for Platt and the leakage alarm only.", log)
        msg = (f"Robustness models frozen (session 4, D35): {n} files in models/robustness/manifest.json.\n\n"
               f"Freeze checks (all required for this tag):\n"
               f"- no failed training, validation or manifest task: {checks['no_failed_task']} "
               f"({len(train_tasks)} tasks done)\n"
               f"- main manifest models/manifest.json intact (manifest_ok): {main_ok} ({why})\n"
               f"- no leakage alarm on validation (PR-AUC > 0.90 or ROC-AUC > 0.95): {not alarms}\n")
        if G.verify_mode():
            log.info("verification replay: no tag created (published tag %s kept)", G.ROBUSTNESS_TAG)
            return dict(checks=checks, commit=c, tag="not created (verification replay)")
        mf = RB.cache_dir() / "tag_message.txt"
        mf.write_bytes(msg.encode("utf-8"))
        code, out = git("tag", "-a", G.ROBUSTNESS_TAG, "-F", str(mf))
        if code:
            raise RuntimeError(f"git tag failed: {out}")
        pc, pout = push("origin", G.ROBUSTNESS_TAG)
        tag_obj = git("rev-parse", G.ROBUSTNESS_TAG)[1]
        return dict(checks=checks, commit=c, tag=G.ROBUSTNESS_TAG, tag_object=tag_obj, tag_pushed=pc == 0,
                    tag_push_output=pout[-300:] if pc else "")

    add("checks_and_tag", checks_and_tag, "4 Freeze", [t.id for t in train_tasks], est=60)

    def run_module(args: list[str]):
        def fn():
            t0 = time.perf_counter()
            p = subprocess.run([py, "-m", *args], cwd=project_path(), capture_output=True, text=True,
                               encoding="utf-8", errors="replace",
                               creationflags=0x08000000 if os.name == "nt" else 0)   # CREATE_NO_WINDOW
            if p.returncode:
                raise RuntimeError(f"{' '.join(args)} exited {p.returncode}: {p.stderr[-1500:]}")
            return dict(command=" ".join(args), seconds=round(time.perf_counter() - t0), stdout=p.stdout[-1500:])
        return fn

    add("evaluate_run1", run_module(["wall.evaluate_robustness"]), "5 Evaluation", ["checks_and_tag"], est=5400)
    add("evaluate_run2", run_module(["wall.evaluate_robustness", "--out", "data/rerun_robustness"]),
        "5 Evaluation", ["evaluate_run1"], est=5400)

    def determinism():
        from wall.determinism import compare
        res = compare(out_tables, project_path("data", "rerun_robustness", "tables"),
                      project_path("data", "predictions", "robustness"),
                      project_path("data", "rerun_robustness", "predictions"), pattern="rob_test_*.csv",
                      predictions=None)
        (out_tables / "rob_determinism.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        return {k: v for k, v in res.items() if k != "files"}

    add("determinism", determinism, "5 Evaluation", ["evaluate_run2"], est=30)
    add("subgroups", run_module(["wall.subgroups"]), "6 Subgroups D36", ["determinism"], est=3000)
    add("report", run_module(["wall.robustness_report"]), "7 Report and publish", ["subgroups"], est=20)

    def publish():
        paths = ["outputs/tables/rob_determinism.json", "research/modelling/robustness_report.md",
                 "outputs/tables/test_d36_subgroups.csv"]
        paths += [f"outputs/tables/{p.name}" for p in sorted(out_tables.glob("rob_test_*.csv"))]
        return commit(paths, "Record the robustness evaluation and the D36 subgroups (session 4)\n\n"
                             "Single evaluation of the frozen robustness models (tag p06-robustness-frozen), run twice\n"
                             "with hash comparison; D36 subgroups from the saved predictions of the main models\n"
                             "(added after seeing the results, descriptive). Aggregates only.", log)

    add("publish", publish, "7 Report and publish", ["report"], est=30)
    return tasks


def write_summary(runner: RC.Runner, path: Path, started: str) -> dict:
    rows, fails = [], []
    for p in sorted(runner.tasks_dir.glob("*.json")):
        t = json.loads(p.read_text(encoding="utf-8"))
        rows.append((p.stem, t.get("status"), t.get("seconds")))
        if t.get("status") != "done":
            fails.append(f"{p.stem}: {t.get('status')} {t.get('error', '')}")
    res = lambda tid: (json.loads(runner.done_path(tid).read_text(encoding="utf-8"))  # noqa: E731
                       if runner.done_path(tid).exists() else {})
    ck, det, pub = res("checks_and_tag"), res("determinism"), res("publish")
    main_ok = G.manifest_ok(project_path("models", "manifest.json"))
    L = [f"# Session 4 night chain — summary", "",
         f"Started {started}, finished {RC.now()}. Task files: outputs/run/robustness/tasks/.", "",
         "## Freeze checks and tag", ""]
    if ck.get("status") == "done":
        r = ck["result"]
        L += [f"- Checks: {json.dumps(r['checks'])}",
              f"- Freeze commit {r['commit']['commit']} (pushed: {r['commit']['pushed']}); tag {r['tag']} object "
              f"{r['tag_object']} (pushed: {r['tag_pushed']})."]
    else:
        L += [f"- No tag created. checks_and_tag status: {ck.get('status', 'not run')} {ck.get('error', '')}"]
    L += ["", "## Evaluation", "",
          f"- Determinism: {json.dumps(det.get('result')) if det else 'not run'}",
          f"- Publish: {json.dumps(pub.get('result')) if pub else 'not run'}",
          f"- Main manifest intact at the end (manifest_ok): {main_ok}", "",
          "## Tasks not done", ""] + ([f"- {x}" for x in fails] or ["- none"])
    L += ["", "## Task times (seconds)", "", "| task | status | seconds |", "|---|---|---|"]
    L += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return dict(summary=str(path), not_done=len(fails))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cfg = load_run()
    verify_flags(argv)
    push_flags(argv)
    smoke = Path(argv[argv.index("--smoke") + 1]) if "--smoke" in argv else None
    rd = smoke / "run" if smoke else RC.run_dir(cfg) / "robustness"
    rd.mkdir(parents=True, exist_ok=True)
    lock = rd / "chain.lock"
    if lock.exists():
        from wall.run_status import process_alive
        if process_alive(int(lock.read_text() or 0)):
            print("robustness chain already running")
            return 1
    if "--detach" in argv:
        if (rd / "STOP").exists():
            (rd / "STOP").unlink()
        pid = RC.launch_detached("wall.run_robustness")
        print(f"robustness chain started in the background (pid {pid}); python -m wall.run_status robustness")
        return 0
    lock.write_text(str(os.getpid()))
    log = RC.setup_logging(rd / "robustness.log")
    started = RC.now()
    try:
        if cfg["compute"]["low_priority"]:
            RC.set_low_priority()
        ok, why = G.manifest_ok(project_path("models", "manifest.json"))
        log.info("start: main manifest_ok %s (%s)", ok, why)
        if not ok:
            raise RuntimeError(f"main manifest check failed at start: {why}")
        (rd / f"env_robustness_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(
            {**RC.environment(), "run_config": cfg}, indent=1), encoding="utf-8")
        models = smoke / "models" if smoke else G.robustness_manifest().parent
        runner = RC.Runner("robustness", rd, poll_seconds=cfg["paths"]["pause_poll_seconds"], log=log)
        ctx = Context(cfg, models, smoke=0.03 if smoke else None)
        tr = training_tasks(ctx, runner)
        tasks = tr if smoke else tr + chain_tasks(ctx, runner, tr, log)
        with RC.keep_awake(cfg["compute"]["keep_awake"]):
            runner.run(tasks)
        if not smoke:
            log.info("summary: %s", write_summary(runner, RC.run_dir(cfg) / "session4_summary.md", started))
    except Exception:
        log.exception("robustness chain crashed")
        raise
    finally:
        lock.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
