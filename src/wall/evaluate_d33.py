"""D33 (approved 2026-11-30, decided after seeing the test results): share of walls captured by the 10 %
of test runners with the highest score of each model, descriptive, with edition-bootstrap 95 % CI.

Complements the pre-specified captures at the frozen validation thresholds (test_confirmatory.csv),
which stay the planned result. Reads the per-runner predictions of the single pass
(data/predictions/test_core.parquet) and the guarded test frame for the labels; no model is used or
refitted. Same bootstrap resamples as the confirmatory tests (2,000, seed 20261129); within each
resample the top 10 % is recomputed on the resampled runners. Ties at the boundary count fractionally
(test_eval.TopShare).

Outputs: outputs/tables/test_d33_top10_capture.csv, outputs/tables/test_d33_comparisons.csv.

Usage:
    python -m wall.evaluate_d33
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from wall import guard as G
from wall import runctl as RC
from wall import test_eval as TE
from wall.config import load_run, project_path
from wall.data import KEYS
from wall.evaluate_test import CONFIRMATORY, H3, N_BOOT, edition_of
from wall.matrices import PRIMARY
from wall.test_frames import load_test_frame

SHARE = 0.10
MODELS = {"all": ["B1", "B2", "M1", "M2"], "history": ["B1", "B2", "M1", "M2", "M1-H", "M2-H"]}


def _boot(ts: TE.TopShare, counts: np.ndarray) -> np.ndarray:
    return np.array([ts.capture(c) for c in counts])


def run(cfg: dict, out, log) -> tuple[pd.DataFrame, pd.DataFrame]:
    main = load_test_frame("test", cfg=cfg)
    main = main[main["in_main_test"]].reset_index(drop=True)
    pred = pd.read_parquet(project_path("data", "predictions", "test_core.parquet"))
    if not main[KEYS].reset_index(drop=True).equals(pred[KEYS]):
        raise RuntimeError("prediction rows do not match the test frame")
    ed_main = edition_of(main)
    editions = sorted(set(ed_main))
    ed_idx = np.searchsorted(editions, ed_main)
    hist = main["has_history"].to_numpy()
    counts = TE.bootstrap_counts(len(editions), N_BOOT, cfg["seed"])

    jobs = []
    for lab in PRIMARY:
        y = main[lab].to_numpy("float64").astype(int)
        for pop, m in (("all", np.ones(len(main), bool)), ("history", hist)):
            for mod in MODELS[pop]:
                p = pred["B2"] if mod == "B2" else pred[f"{mod}|{lab}"]
                jobs.append((lab, pop, mod, int(m.sum()), int(y[m].sum()), TE.TopShare(y[m], p.to_numpy()[m], ed_idx[m], SHARE)))
    t0 = time.perf_counter()
    boots = Parallel(n_jobs=int(cfg["compute"]["num_threads"]), backend="loky")(
        delayed(_boot)(j[-1], counts) for j in jobs)
    log.info("D33 bootstrap: %d models x %d resamples in %.0f s", len(jobs), N_BOOT, time.perf_counter() - t0)

    rows, B = [], {}
    for (lab, pop, mod, n, walls, ts), b in zip(jobs, boots):
        lo, hi = TE.percentile_ci(b)
        rows.append(dict(model=mod, label=lab, population=pop, n=n, walls=walls, flagged_share=SHARE,
                         walls_captured=ts.capture(), ci_low=lo, ci_high=hi, chance=SHARE))
        B[(lab, pop, mod)] = b
    cap = pd.DataFrame(rows)
    obs = {(r.label, r.population, r.model): r.walls_captured for r in cap.itertuples()}
    comp = []
    for kind, defs in (("confirmatory", CONFIRMATORY), ("H3", H3)):
        for test, lab, pop, a, b in defs:
            d = B[(lab, pop, a)] - B[(lab, pop, b)]
            lo, hi = TE.percentile_ci(d)
            comp.append(dict(family=kind, test=test, label=lab, population=pop, model=a, reference=b,
                             captured_model=obs[(lab, pop, a)], captured_reference=obs[(lab, pop, b)],
                             delta=obs[(lab, pop, a)] - obs[(lab, pop, b)], ci_low=lo, ci_high=hi))
    comp = pd.DataFrame(comp)
    cap.to_csv(out / "test_d33_top10_capture.csv", index=False)
    comp.to_csv(out / "test_d33_comparisons.csv", index=False)
    return cap, comp


def main() -> int:
    cfg = load_run()
    out = project_path("outputs", "tables")
    rd = RC.run_dir(cfg)
    log = RC.setup_logging(rd / "evaluate_d33.log")
    if not G.tag_exists():
        log.error("tag %s missing: stop", G.FROZEN_TAG)
        return 3
    ok, why = G.manifest_ok(project_path("models", "manifest.json"))
    if not ok:
        log.error("manifest check failed (%s): stop", why)
        return 3
    if cfg["compute"]["low_priority"]:
        RC.set_low_priority()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (rd / f"env_d33_{stamp}.json").write_text(json.dumps(
        {**RC.environment(), "run_config": cfg}, indent=1), encoding="utf-8")
    t0 = time.perf_counter()
    run(cfg, out, log)
    log.info("evaluate_d33 finished in %.0f s", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
