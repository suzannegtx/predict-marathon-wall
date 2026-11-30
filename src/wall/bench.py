"""Step 0 compute benchmark (session 2): real fitting time on TRAINING editions only.

- M2: the first 2 configurations of the frozen random search, 5 GroupKFold-by-edition folds, one
  label (wall_smyth30), early stopping (50 rounds) on the held-out fold, one lgb.Dataset per fold
  reused for both configurations.
- M1: one fit per C in {0.01, 10} (extremes of the grid) on fold 0, wall_smyth30, to bound the
  convergence time of the logistic regression.

Only timings and iteration counts are kept for the estimate. The held-out log loss is computed by the
early-stopping mechanism itself; it is recorded in the task files but not reported, and nothing is
selected from it (selection happens in step 1 on all 20 configurations).

Runs as a detached, low-priority process through wall.runctl (PAUSE / STOP / resume / progress).

Usage:
    python -m wall.bench            # foreground
    python -m wall.bench --detach   # hidden background process
"""
from __future__ import annotations

import gc
import json
import sys
import time

import numpy as np

from wall import ladder as LD
from wall import runctl as RC
from wall.config import load_run
from wall.matrices import load_frame
from wall.splits import assert_training_only, group_kfold

LABEL = "wall_smyth30"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--detach" in argv:
        pid = RC.launch_detached("wall.bench")
        print(f"benchmark started in the background, pid {pid}")
        return 0
    cfg = load_run()
    rd = RC.run_dir(cfg)
    runner = RC.Runner("bench", rd, poll_seconds=cfg["paths"]["pause_poll_seconds"])
    (rd / "env_bench.json").write_text(json.dumps(RC.environment(), indent=1), encoding="utf-8")
    RC.set_low_priority()
    import lightgbm as lgb

    cols = LD.lgb_columns()
    frame = load_frame("train")
    frame = frame[frame[LABEL].notna()].reset_index(drop=True)
    assert_training_only(frame)
    X, cat_idx = LD.lgb_matrix(frame, cols)
    y = frame[LABEL].to_numpy("float32")
    folds = list(group_kfold(frame, cfg["lightgbm"]["n_folds"]))
    configs = LD.random_configs(cfg["lightgbm"]["search_space"], cfg["lightgbm"]["n_random_configs"], cfg["seed"])[:2]
    g = cfg["lightgbm"]
    state: dict = {}

    def fold_data(k):
        if state.get("k") != k:
            state.clear()
            gc.collect()
            tr, va = folds[k]
            t0 = time.perf_counter()
            dtr = lgb.Dataset(X[tr], y[tr], categorical_feature=cat_idx, params=LD.lgb_dataset_params(cfg),
                              free_raw_data=False).construct()
            dva = lgb.Dataset(X[va], y[va], reference=dtr, categorical_feature=cat_idx, free_raw_data=False).construct()
            state.update(k=k, dtr=dtr, dva=dva, build=time.perf_counter() - t0)
        return state

    def m2_task(k, i):
        def fn():
            s = fold_data(k)
            build = s.pop("build", 0.0)
            t0 = time.perf_counter()
            ev: dict = {}
            b = lgb.train(LD.lgb_params(cfg, configs[i]), s["dtr"], num_boost_round=g["max_trees"],
                          valid_sets=[s["dva"]], valid_names=["heldout"],
                          callbacks=[lgb.early_stopping(g["early_stopping_rounds"], verbose=False),
                                     lgb.record_evaluation(ev)])
            return dict(model="M2", label=LABEL, fold=k, config=i, params=configs[i], best_iteration=b.best_iteration,
                        trees_grown=b.current_iteration(), fit_seconds=round(time.perf_counter() - t0, 1),
                        dataset_build_seconds=round(build, 1), n_train=int(len(folds[k][0])), threads=cfg["compute"]["num_threads"])
        return fn

    def m1_task(C):
        def fn():
            mcols = LD.m1_columns()
            tr, _ = folds[0]
            x = LD.m1_input(frame.iloc[tr], mcols)
            t0 = time.perf_counter()
            m = LD.m1_pipeline(C, max_iter=cfg["logistic"]["max_iter"]).fit(x, y[tr].astype(int))
            return dict(model="M1", label=LABEL, fold=0, C=C, fit_seconds=round(time.perf_counter() - t0, 1),
                        n_iter=int(m[-1].n_iter_[0]), n_columns=int(m[-1].coef_.shape[1]), n_train=int(len(tr)))
        return fn

    tasks = [RC.Task(f"bench__m2__{LABEL}__fold{k}__cfg{i:02d}", m2_task(k, i), group="M2 benchmark")
             for k in range(len(folds)) for i in range(len(configs))]
    tasks += [RC.Task(f"bench__m1__{LABEL}__fold0__C{C}", m1_task(C), group="M1 benchmark") for C in (0.01, 10)]
    with RC.keep_awake(cfg["compute"]["keep_awake"]):
        runner.run(tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
