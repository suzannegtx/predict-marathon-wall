"""D36 subgroup analyses (session 4, step 3): added after seeing the test results, purely descriptive.

From the saved per-runner predictions of the main models (data/predictions/test_core.parquet; no model is
fitted or scored here): M1 and M2 (after Platt) on all main test runners, M1-H and M2-H (after Platt) on
runners with history, by sex, `age_band_common`, within-edition t20 decile (B1 rule, 0 = fastest) and race.
Per cell: runners, walls, prevalence, PR-AUC, PR-AUC / prevalence, share of walls captured by the cell's own
top 10 % (D33 rule), calibration slope and O/E; edition-bootstrap 95 % CI (2,000 resamples, seed 20261129)
for PR-AUC and the capture. Cells with fewer than 10 runners with, or without, a wall are suppressed.

Output: outputs/tables/test_d36_subgroups.csv (column `status` on every row).

Usage:
    python -m wall.subgroups
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from wall import baselines as BL
from wall import runctl as RC
from wall import test_eval as TE
from wall.config import load_run, project_path
from wall.data import KEYS
from wall.evaluate_test import N_BOOT, edition_of
from wall.matrices import PRIMARY
from wall.run_validation import metric_row

STATUS = "subgroup analysis added after seeing the test results (D36), descriptive"
MIN_CELL = 10
MODELS = {"M1": "all", "M2": "all", "M1-H": "history", "M2-H": "history"}


def subgroup_columns(main: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"sex": main["sex"].astype(str).to_numpy(),
                         "age_band_common": main["age_band_common"].astype(str).to_numpy(),
                         "t20_decile": BL.edition_decile(main).to_numpy().astype(str),
                         "race": main["race"].astype(str).to_numpy()})


def cell_stats(y: np.ndarray, p: np.ndarray, ed_raw: np.ndarray, n_boot: int, seed: int) -> dict:
    """Point metrics and bootstrap CI of one subgroup x model (suppressed when a class has < 10 runners)."""
    n, pos = len(y), int(y.sum())
    out = dict(runners=n, walls=pos)
    if pos < MIN_CELL or n - pos < MIN_CELL:
        return dict(out, suppressed=True)
    _, ed = np.unique(ed_raw, return_inverse=True)
    m = metric_row(y, p)
    ts = TE.TopShare(y, p, ed)
    counts = TE.bootstrap_counts(int(ed.max()) + 1, n_boot, seed)
    pr = np.empty(n_boot)
    cap = np.empty(n_boot)
    for r in range(n_boot):
        w = counts[r][ed]
        pr[r] = TE.weighted_pr(y, p, w) if (w * y).sum() > 0 else np.nan
        cap[r] = ts.capture(counts[r]) if (w * y).sum() > 0 else np.nan
    ok = ~np.isnan(pr)
    lo, hi = TE.percentile_ci(pr[ok]) if ok.any() else (np.nan, np.nan)
    clo, chi = TE.percentile_ci(cap[ok]) if ok.any() else (np.nan, np.nan)
    return dict(out, suppressed=False, prevalence=pos / n, editions=int(ed.max()) + 1, pr_auc=m["pr_auc"],
                pr_ci_low=lo, pr_ci_high=hi, pr_over_prevalence=m["pr_auc"] / (pos / n),
                top10_capture=ts.capture(), capture_ci_low=clo, capture_ci_high=chi,
                calibration_slope=m["calibration_slope"], calibration_intercept=m["calibration_intercept"],
                observed_expected=m["observed_expected"],
                resamples_without_wall=int((~ok).sum()))


def run(main: pd.DataFrame, P: pd.DataFrame, cfg: dict, log, n_boot: int = N_BOOT) -> pd.DataFrame:
    if not main[KEYS].reset_index(drop=True).equals(P[KEYS]):
        raise RuntimeError("predictions do not match the main test frame")
    sg = subgroup_columns(main)
    ed = edition_of(main)
    hist = main["has_history"].to_numpy()
    jobs = []
    for label in PRIMARY:
        y = main[label].to_numpy("float64")
        for model, pop in MODELS.items():
            p = P[f"{model}|{label}"].to_numpy("float64")
            base = hist if pop == "history" else np.ones(len(main), bool)
            for dim in sg.columns:
                for level in sorted(sg[dim].unique()):
                    m = base & (sg[dim].to_numpy() == level) & ~np.isnan(y)
                    if m.any():
                        jobs.append((dict(label=label, model=model, population=pop, dimension=dim, level=level),
                                     y[m].astype(int), p[m], ed[m]))
    t0 = time.perf_counter()
    res = Parallel(n_jobs=int(cfg["compute"]["num_threads"]), backend="loky")(
        delayed(cell_stats)(y, p, e, n_boot, cfg["seed"]) for _, y, p, e in jobs)
    log.info("D36: %d cells in %.0f s", len(jobs), time.perf_counter() - t0)
    out = pd.DataFrame([{**k, **r} for (k, *_), r in zip(jobs, res)])
    out["status"] = STATUS
    return out


def main() -> int:
    from wall import guard as G
    from wall.test_frames import load_test_frame
    cfg = load_run()
    rd = RC.run_dir(cfg) / "robustness"
    rd.mkdir(parents=True, exist_ok=True)
    log = RC.setup_logging(rd / "subgroups.log")
    try:
        G.assert_test_access()
    except G.TestAccessError as e:
        log.error("guard: %s", e)
        return 3
    if cfg["compute"]["low_priority"]:
        RC.set_low_priority()
    t = load_test_frame("test", cfg=cfg)
    main_ = t[t["in_main_test"]].reset_index(drop=True)
    P = pd.read_parquet(project_path("data", "predictions", "test_core.parquet"))
    out = run(main_, P, cfg, log)
    out.to_csv(project_path("outputs", "tables", "test_d36_subgroups.csv"), index=False)
    log.info("test_d36_subgroups.csv: %d rows, %d suppressed", len(out), int(out["suppressed"].sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
