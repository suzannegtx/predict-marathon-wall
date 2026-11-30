"""Step 1 orchestrator (session 2): fits every model of analysis plan v1 §5 on TRAINING editions.

Validation and test rows are never read here (validation is used in step 2, test in a later session
behind wall.guard). Queue, from cheapest to most expensive (dependencies respected):
  1. B0, B1, B2                                   (wall_smyth30, wall_v2)
  2. M1: C search (GroupKFold by edition, log loss), final fit
  3. M1-H: same on training runners with history (D30c, D30f)
  4. H5: M1 refitted per threshold-surface cell and per delta-grid cell (D30g)
  5. External validation M1 (no age, no race; D20c, D30h, D30i)
  6. Leave-one-race-out M1 within training years (H4b): calibration per held-out race
  7. M2: random search 20 configurations x 5 folds with early stopping, final fit with the rounded
     mean best iteration; then external M2 and leave-one-race-out M2 (they need the M2 choice)
  8. M2-H: same random search on runners with history (D30a)
  9. M3: quantile LightGBM of S, tau in {0.50, 0.75, 0.90, 0.95}, M2 wall_smyth30 configuration (D30b)

Each task writes outputs/run/tasks/<id>.json (aggregates only); models go to models/ (gitignored).
Run control (PAUSE / STOP / resume / progress): wall.runctl; status: python -m wall.run_status.

Usage:
    python -m wall.run_training --detach    # hidden, low-priority background process
    python -m wall.run_training             # foreground
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from wall import baselines as BL
from wall import evaluate as EV
from wall import ladder as LD
from wall import runctl as RC
from wall.config import load_labels, load_run, project_path
from wall.matrices import NOAGE, PRIMARY, SURFACE, delta_name, load_frame
from wall.splits import assert_training_only, group_kfold

TAUS = (0.50, 0.75, 0.90, 0.95)
EST = dict(b=20, m1_cv=55, m1_final=75, m1h_cv=20, m1h_final=25, h5=75, ext_m1=75, loro_m1=65,
           m2_cv=60, m2_final=75, m2h_cv=20, m2h_final=25, ext_m2=60, loro_m2=60, m3_cv=90, m3_final=110)


class Context:
    """Lazy data access shared by all tasks of one process (frames, folds, LightGBM datasets)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.models = project_path(cfg["paths"]["models_dir"])
        self.models.mkdir(parents=True, exist_ok=True)
        self._frames: dict[str, pd.DataFrame] = {}
        self._folds: dict = {}
        self._x: dict = {}
        self._ds: dict = {}

    def frame(self, name: str) -> pd.DataFrame:
        if name not in self._frames:
            f = load_frame(name, cfg=self.cfg)
            assert_training_only(f)
            self._frames[name] = f
        return self._frames[name]

    def sample(self, kind: str, label: str) -> pd.DataFrame:
        """Rows of a model population with a non-missing target: main, hist (has_history) or noage."""
        key = ("sample", kind, label)
        if key not in self._frames:
            f = self.frame(NOAGE if kind == "noage" else "train")
            if kind == "hist":
                f = f[f["has_history"]]
            self._frames[key] = f[f[label].notna()].reset_index(drop=True)
        return self._frames[key]

    def folds(self, kind: str, label: str):
        key = (kind, label)
        if key not in self._folds:
            self._folds[key] = list(group_kfold(self.sample(kind, label), self.cfg["lightgbm"]["n_folds"]))
        return self._folds[key]

    def y(self, kind: str, label: str) -> np.ndarray:
        return self.sample(kind, label)[label].to_numpy("float64")

    def lgb_x(self, kind: str, label: str, history: bool, drop=()):
        key = (kind, label, history, tuple(drop))
        if key not in self._x:
            self._x = {}                                # one matrix in memory at a time
            gc.collect()
            cols = LD.lgb_columns(history=history, no_age_race=(kind == "noage"), drop=tuple(drop))
            self._x[key] = (*LD.lgb_matrix(self.sample(kind, label), cols), cols)
        return self._x[key]

    def fold_datasets(self, kind, label, history, k, target=None):
        import lightgbm as lgb
        key = (kind, label, history, k, target)
        if key not in self._ds:
            self._ds = {}
            gc.collect()
            X, cat, _ = self.lgb_x(kind, label, history)
            y = self.sample(kind, label)[target or label].to_numpy("float32")
            tr, va = self.folds(kind, label)[k]
            dtr = lgb.Dataset(X[tr], y[tr], categorical_feature=cat, params=LD.lgb_dataset_params(self.cfg),
                              free_raw_data=False).construct()
            dva = lgb.Dataset(X[va], y[va], reference=dtr, categorical_feature=cat, params=LD.lgb_dataset_params(self.cfg),
                              free_raw_data=False).construct()
            self._ds[key] = (dtr, dva)
        return self._ds[key]

    def release_lgb(self):
        self._ds, self._x = {}, {}
        gc.collect()


def counts(y) -> dict:
    y = np.asarray(y, dtype="float64")
    return dict(n_rows=int(len(y)), positives=int(np.nansum(y)), prevalence=float(np.nanmean(y)))


# ---------------------------------------------------------------- task builders


def build_tasks(ctx: Context, runner: RC.Runner) -> list[RC.Task]:
    cfg, g, lg = ctx.cfg, ctx.cfg["lightgbm"], ctx.cfg["logistic"]
    tasks: list[RC.Task] = []
    res = runner.result

    def add(id_, fn, group, deps=(), est=None):
        tasks.append(RC.Task(id_, fn, group=group, depends_on=tuple(deps), est_seconds=est))

    # 1. baselines ------------------------------------------------------------
    def baselines(label):
        def fn():
            f, y = ctx.sample("main", label), ctx.y("main", label)
            b0, b1 = BL.B0().fit(y), BL.B1().fit(f, y)
            (ctx.models / f"b0_{label}.json").write_text(json.dumps({"prevalence": b0.prevalence_}), encoding="utf-8")
            b1.table().to_csv(ctx.models / f"b1_{label}.csv", index=False)
            return dict(model="B0+B1", label=label, **counts(y), b1_cells_full=int(len(b1.full_)),
                        b1_cells_fallback=int(len(b1.fallback_)),
                        files=[f"b0_{label}.json", f"b1_{label}.csv"])
        return fn

    for lab in PRIMARY:
        add(f"b__{lab}", baselines(lab), "1 Baselines B0-B2", est=EST["b"])

    def b2():
        (ctx.models / "b2.json").write_text(json.dumps(
            {"score": "drift_15_20_vs_5_10", "fit": None, "note": "risk score used directly (plan v1 §5)"}), encoding="utf-8")
        return dict(model="B2", files=["b2.json"])
    add("b__b2", b2, "1 Baselines B0-B2", est=1)

    # 2-3. M1 and M1-H --------------------------------------------------------
    def m1_cv(kind, label, C, k):
        def fn():
            f, y = ctx.sample(kind, label), ctx.y(kind, label).astype(int)
            hist = kind == "hist"
            cols = LD.m1_columns(history=hist)
            tr, va = ctx.folds(kind, label)[k]
            m = LD.m1_pipeline(C, history=hist, df=lg["spline_df"], max_iter=lg["max_iter"], seed=cfg["seed"])
            m.fit(LD.m1_input(f.iloc[tr], cols), y[tr])
            p = m.predict_proba(LD.m1_input(f.iloc[va], cols))[:, 1]
            it = int(m[-1].n_iter_[0])
            return dict(model="M1-H" if hist else "M1", label=label, C=C, fold=k, log_loss=float(log_loss(y[va], p)),
                        n_iter=it, converged=it < lg["max_iter"], n_train=int(len(tr)), n_heldout=int(len(va)))
        return fn

    def m1_final(kind, label, cv_ids, name):
        def fn():
            cv = pd.DataFrame([res(i) for i in cv_ids])
            mean = cv.groupby("C")["log_loss"].mean()
            C = float(mean.idxmin())
            f, y = ctx.sample(kind, label), ctx.y(kind, label).astype(int)
            hist = kind == "hist"
            cols = LD.m1_columns(history=hist)
            t0 = time.perf_counter()
            m = LD.m1_pipeline(C, history=hist, df=lg["spline_df"], max_iter=lg["max_iter"], seed=cfg["seed"])
            m.fit(LD.m1_input(f, cols), y)
            joblib.dump(m, ctx.models / f"{name}.joblib")
            it = int(m[-1].n_iter_[0])
            return dict(model="M1-H" if hist else "M1", label=label, selected_C=C,
                        cv_mean_log_loss={str(c): float(v) for c, v in mean.items()},
                        fit_seconds=round(time.perf_counter() - t0, 1), n_iter=it, converged=it < lg["max_iter"],
                        n_columns=int(m[-1].coef_.shape[1]), features=cols, **counts(y), files=[f"{name}.joblib"])
        return fn

    for kind, group, cvk, fk, prefix in [("main", "2 M1", "m1_cv", "m1_final", "m1"),
                                         ("hist", "3 M1-H", "m1h_cv", "m1h_final", "m1h")]:
        for lab in PRIMARY:
            ids = []
            for k in range(g["n_folds"]):
                for C in lg["c_grid"]:
                    i = f"{prefix}__{lab}__fold{k}__C{C}"
                    add(i, m1_cv(kind, lab, C, k), group, est=EST[cvk])
                    ids.append(i)
            add(f"{prefix}__{lab}__final", m1_final(kind, lab, ids, f"{prefix}_{lab}"), group, ids, EST[fk])

    # 4. H5 ------------------------------------------------------------------
    def h5(cell, ref_label):
        def fn():
            C = res(f"m1__{ref_label}__final")["selected_C"]
            f = ctx.frame("train")
            f = f[f[cell].notna()].reset_index(drop=True)
            y = f[cell].to_numpy("float64").astype(int)
            cols = LD.m1_columns()
            m = LD.m1_pipeline(C, df=lg["spline_df"], max_iter=lg["max_iter"], seed=cfg["seed"])
            m.fit(LD.m1_input(f, cols), y)
            joblib.dump(m, ctx.models / f"h5_{cell}.joblib")
            it = int(m[-1].n_iter_[0])
            return dict(model="M1 (H5)", label=cell, C=C, C_from=f"M1 {ref_label}", n_iter=it,
                        converged=it < lg["max_iter"], **counts(y), files=[f"h5_{cell}.joblib"])
        return fn

    dl = load_labels()["wall_v2"]["delta_grid"]
    for cell in SURFACE:
        add(f"h5__{cell}", h5(cell, "wall_smyth30"), "4 H5 grid", ["m1__wall_smyth30__final"], EST["h5"])
    for d in dl:
        cell = delta_name(d)
        add(f"h5__{cell}", h5(cell, "wall_v2"), "4 H5 grid", ["m1__wall_v2__final"], EST["h5"])

    # 5. external validation M1 ---------------------------------------------
    def ext_m1(label):
        def fn():
            C = res(f"m1__{label}__final")["selected_C"]
            f, y = ctx.sample("noage", label), ctx.y("noage", label).astype(int)
            cols = LD.m1_columns(no_age_race=True)
            m = LD.m1_pipeline(C, no_age_race=True, df=lg["spline_df"], max_iter=lg["max_iter"], seed=cfg["seed"])
            m.fit(LD.m1_input(f, cols), y)
            joblib.dump(m, ctx.models / f"ext_m1_{label}.joblib")
            it = int(m[-1].n_iter_[0])
            return dict(model="M1 no age/race (external)", label=label, C=C, n_iter=it, converged=it < lg["max_iter"],
                        features=cols, **counts(y), files=[f"ext_m1_{label}.joblib"])
        return fn

    for lab in PRIMARY:
        add(f"ext_m1__{lab}", ext_m1(lab), "5 External M1", [f"m1__{lab}__final"], EST["ext_m1"])

    # 6. leave-one-race-out M1 (training years) ------------------------------
    races = sorted(ctx.frame("train")["race"].dropna().astype(str).unique())

    def loro_m1(label, race):
        def fn():
            C = res(f"m1__{label}__final")["selected_C"]
            f, y = ctx.sample("main", label), ctx.y("main", label).astype(int)
            held = (f["race"].astype(str) == race).to_numpy()
            cols = LD.m1_columns(drop=("race",))
            m = LD.m1_pipeline(C, df=lg["spline_df"], max_iter=lg["max_iter"], seed=cfg["seed"], drop=("race",))
            m.fit(LD.m1_input(f[~held], cols), y[~held])
            p = m.predict_proba(LD.m1_input(f[held], cols))[:, 1]
            met = EV.metrics(y[held], p)
            return dict(model="M1 (LORO)", label=label, held_out_race=race, C=C,
                        n_editions=int(f.loc[held, "year"].nunique()), **met,
                        calibration_acceptable=EV.calibration_ok(met["calibration_slope"], met["calibration_intercept"]))
        return fn

    for lab in PRIMARY:
        for r in races:
            add(f"loro_m1__{lab}__{r.replace(' ', '_')}", loro_m1(lab, r), "6 LORO M1",
                [f"m1__{lab}__final"], EST["loro_m1"])

    # 7-8. M2 and M2-H ---------------------------------------------------------
    configs = LD.random_configs(g["search_space"], g["n_random_configs"], cfg["seed"])

    def m2_cv(kind, label, k, i):
        def fn():
            import lightgbm as lgb
            hist = kind == "hist"
            dtr, dva = ctx.fold_datasets(kind, label, hist, k)
            ev: dict = {}
            t0 = time.perf_counter()
            b = lgb.train(LD.lgb_params(cfg, configs[i]), dtr, num_boost_round=g["max_trees"], valid_sets=[dva],
                          valid_names=["heldout"],
                          callbacks=[lgb.early_stopping(g["early_stopping_rounds"], verbose=False),
                                     lgb.record_evaluation(ev)])
            ll = ev["heldout"]["binary_logloss"][b.best_iteration - 1]
            return dict(model="M2-H" if hist else "M2", label=label, fold=k, config=i, params=configs[i],
                        best_iteration=int(b.best_iteration), log_loss=float(ll),
                        fit_seconds=round(time.perf_counter() - t0, 1))
        return fn

    def m2_final(kind, label, cv_ids, name):
        def fn():
            import lightgbm as lgb
            cv = pd.DataFrame([res(i) for i in cv_ids])
            agg = cv.groupby("config").agg(log_loss=("log_loss", "mean"), best_iter=("best_iteration", "mean"))
            ci = int(agg["log_loss"].idxmin())
            n_trees = int(round(agg.loc[ci, "best_iter"]))
            hist = kind == "hist"
            ctx.release_lgb()
            X, cat, cols = ctx.lgb_x(kind, label, hist)
            y = ctx.y(kind, label)
            t0 = time.perf_counter()
            d = lgb.Dataset(X, y, categorical_feature=cat, params=LD.lgb_dataset_params(cfg))
            b = lgb.train(LD.lgb_params(cfg, configs[ci]), d, num_boost_round=n_trees)
            b.save_model(str(ctx.models / f"{name}.txt"))
            return dict(model="M2-H" if hist else "M2", label=label, selected_config=ci, params=configs[ci],
                        n_trees=n_trees, fold_best_iterations=cv[cv.config == ci].sort_values("fold")["best_iteration"].tolist(),
                        cv_mean_log_loss={int(c): float(v) for c, v in agg["log_loss"].items()},
                        fit_seconds=round(time.perf_counter() - t0, 1), features=cols, **counts(y),
                        files=[f"{name}.txt"])
        return fn

    def lgb_fixed(kind, label, name, drop=(), held_race=None, model=""):
        """Fit with the selected M2 configuration and number of trees (external / LORO, D30h)."""
        def fn():
            import lightgbm as lgb
            sel = res(f"m2__{label}__final")
            ctx.release_lgb()
            X, cat, cols = ctx.lgb_x(kind, label, False, drop)
            f, y = ctx.sample(kind, label), ctx.y(kind, label)
            fit = np.ones(len(y), bool) if held_race is None else (f["race"].astype(str) != held_race).to_numpy()
            d = lgb.Dataset(X[fit], y[fit], categorical_feature=cat, params=LD.lgb_dataset_params(cfg))
            b = lgb.train(LD.lgb_params(cfg, sel["params"]), d, num_boost_round=sel["n_trees"])
            out = dict(model=model, label=label, params=sel["params"], n_trees=sel["n_trees"], features=cols)
            if held_race is None:
                b.save_model(str(ctx.models / f"{name}.txt"))
                out.update(**counts(y), files=[f"{name}.txt"])
            else:
                p = b.predict(X[~fit])
                met = EV.metrics(y[~fit], p)
                out.update(held_out_race=held_race, n_editions=int(f.loc[~fit, "year"].nunique()), **met,
                           calibration_acceptable=EV.calibration_ok(met["calibration_slope"], met["calibration_intercept"]))
            return out
        return fn

    for kind, group, cvk, fk, prefix in [("main", "7 M2", "m2_cv", "m2_final", "m2"),
                                         ("hist", "8 M2-H", "m2h_cv", "m2h_final", "m2h")]:
        for lab in PRIMARY:
            ids = []
            for k in range(g["n_folds"]):
                for i in range(len(configs)):
                    t = f"{prefix}__{lab}__fold{k}__cfg{i:02d}"
                    add(t, m2_cv(kind, lab, k, i), group, est=EST[cvk])
                    ids.append(t)
            add(f"{prefix}__{lab}__final", m2_final(kind, lab, ids, f"{prefix}_{lab}"), group, ids, EST[fk])
        if prefix == "m2":
            for lab in PRIMARY:
                add(f"ext_m2__{lab}", lgb_fixed("noage", lab, f"ext_m2_{lab}", model="M2 no age/race (external)"),
                    "7b External + LORO M2", [f"m2__{lab}__final"], EST["ext_m2"])
            for lab in PRIMARY:
                for r in races:
                    add(f"loro_m2__{lab}__{r.replace(' ', '_')}",
                        lgb_fixed("main", lab, "", drop=("race",), held_race=r, model="M2 (LORO)"),
                        "7b External + LORO M2", [f"m2__{lab}__final"], EST["loro_m2"])

    # 9. M3 -------------------------------------------------------------------
    def m3_cv(tau, k):
        def fn():
            import lightgbm as lgb
            sel = res("m2__wall_smyth30__final")
            dtr, dva = ctx.fold_datasets("main", "wall_smyth30", False, k, target="severity")
            ev: dict = {}
            params = LD.lgb_params(cfg, sel["params"], objective="quantile", alpha=tau, metric="quantile")
            t0 = time.perf_counter()
            b = lgb.train(params, dtr, num_boost_round=g["max_trees"], valid_sets=[dva], valid_names=["heldout"],
                          callbacks=[lgb.early_stopping(g["early_stopping_rounds"], verbose=False),
                                     lgb.record_evaluation(ev)])
            return dict(model="M3", tau=tau, fold=k, best_iteration=int(b.best_iteration),
                        pinball=float(ev["heldout"]["quantile"][b.best_iteration - 1]),
                        fit_seconds=round(time.perf_counter() - t0, 1))
        return fn

    def m3_final(tau, cv_ids):
        def fn():
            import lightgbm as lgb
            sel = res("m2__wall_smyth30__final")
            cv = pd.DataFrame([res(i) for i in cv_ids])
            n_trees = int(round(cv["best_iteration"].mean()))
            ctx.release_lgb()
            X, cat, cols = ctx.lgb_x("main", "wall_smyth30", False)
            y = ctx.sample("main", "wall_smyth30")["severity"].to_numpy("float64")
            d = lgb.Dataset(X, y, categorical_feature=cat, params=LD.lgb_dataset_params(cfg))
            params = LD.lgb_params(cfg, sel["params"], objective="quantile", alpha=tau, metric="quantile")
            b = lgb.train(params, d, num_boost_round=n_trees)
            name = f"m3_tau{int(round(tau * 100))}"
            b.save_model(str(ctx.models / f"{name}.txt"))
            return dict(model="M3", tau=tau, params=sel["params"], config_from="M2 wall_smyth30 (D30b)",
                        n_trees=n_trees, fold_best_iterations=cv.sort_values("fold")["best_iteration"].tolist(),
                        cv_mean_pinball=float(cv["pinball"].mean()), features=cols, n_rows=int(len(y)),
                        files=[f"{name}.txt"])
        return fn

    for k in range(g["n_folds"]):
        for tau in TAUS:
            add(f"m3__tau{int(round(tau * 100))}__fold{k}", m3_cv(tau, k), "9 M3", ["m2__wall_smyth30__final"],
                EST["m3_cv"])
    for tau in TAUS:
        ids = [f"m3__tau{int(round(tau * 100))}__fold{k}" for k in range(g["n_folds"])]
        add(f"m3__tau{int(round(tau * 100))}__final", m3_final(tau, ids), "9 M3", ids, EST["m3_final"])
    return tasks


# ---------------------------------------------------------------- entry point


def lock_path(cfg) -> Path:
    return RC.run_dir(cfg) / "training.lock"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cfg = load_run()
    rd = RC.run_dir(cfg)
    lock = lock_path(cfg)
    if lock.exists():
        pid = int(lock.read_text() or 0)
        try:
            import psutil
            alive = psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower()
        except Exception:
            alive = False
        if alive:
            print(f"training already running (pid {pid})")
            return 1
    if "--detach" in argv:
        if (rd / "STOP").exists():
            (rd / "STOP").unlink()
            print("stale STOP file removed")
        pid = RC.launch_detached("wall.run_training")
        print(f"training started in the background (launcher pid {pid}); follow it with python -m wall.run_status")
        return 0
    lock.write_text(str(os.getpid()))
    log = RC.setup_logging(rd / "training.log")
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(cfg["compute"]["num_threads"])      # BLAS threads of the logistic regression
        if cfg["compute"]["low_priority"]:
            RC.set_low_priority()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        (rd / f"env_training_{stamp}.json").write_text(json.dumps(
            {**RC.environment(), "run_config": cfg}, indent=1), encoding="utf-8")
        runner = RC.Runner("training", rd, poll_seconds=cfg["paths"]["pause_poll_seconds"], log=log)
        ctx = Context(cfg)
        tasks = build_tasks(ctx, runner)
        with RC.keep_awake(cfg["compute"]["keep_awake"]):
            runner.run(tasks)
    except Exception:
        log.exception("orchestrator crashed")
        raise
    finally:
        lock.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
