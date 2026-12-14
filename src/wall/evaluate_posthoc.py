"""Single test evaluation of the D37 checks (decided after the independent review; post hoc).

Guard: tags `p06-models-frozen`, `p06-robustness-frozen` and `p06-posthoc-frozen`, each manifest intact and
identical to its version at its tag, checked before any test row is read. No model is fitted here.

- P2a: H2 on runners whose history, rebuilt without the 2020 results, is non-empty: P2a M1-H vs main M1;
  next to it the main M1-H vs main M1 on the same rows (main history, with 2020).
- P2b: H2 without field-context features on runners with history: P2b M1-H vs R3 M1 (frozen robustness
  model); next to it the main M1-H vs main M1 on the same rows.
- P2c: H1 ablation on all main test runners: P2c M1 vs main B1, main M1 vs main B1, main M1 vs P2c M1.
Delta PR-AUC with the edition-bootstrap 95 % CI (2,000 resamples, seed 20261129, percentile), no p-value;
top-10 % capture (D33 rule) with CI.

Outputs (aggregates, column `status`): outputs/tables/posthoc_test_metrics.csv, posthoc_test_comparisons.csv,
posthoc_test_populations.csv; per-runner scores in data/predictions/posthoc/ (gitignored).

Usage:
    python -m wall.evaluate_posthoc
    python -m wall.evaluate_posthoc --out data/rerun_posthoc
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from wall import guard as G
from wall import posthoc as PH
from wall import robustness as RB
from wall import runctl as RC
from wall.config import load_run, project_path
from wall.data import KEYS
from wall.evaluate_robustness import codes, evaluate_cell
from wall.matrices import PRIMARY, finalise, load_frame
from wall.run_posthoc import score as ph_score
from wall.run_robustness import score as rob_score


def build_cells(cfg: dict, log, pred_dir: Path) -> list[dict]:
    from wall.test_frames import load_test_frame
    full = load_test_frame("test", cfg=cfg)
    main = full[full["in_main_test"]].reset_index(drop=True)
    P = pd.read_parquet(project_path("data", "predictions", "test_core.parquet"))
    if not main[KEYS].reset_index(drop=True).equals(P[KEYS]):
        raise RuntimeError("main predictions do not match the main test frame")
    ph_models, rob_models = G.posthoc_manifest().parent, G.robustness_manifest().parent
    specs = {s["name"]: s for s in PH.model_list()}
    rspecs = {s["name"]: s for s in RB.model_list()}
    hist = main["has_history"].to_numpy()
    ed = codes(main)

    h = PH.history(main[[*KEYS, "year"]], ["train", "validation", "test"], include_test=True)
    change = PH.history_changes(main, h)
    log.info("test history without 2020: %s", change)
    f_a = finalise({"test": PH.replace_history(main, h)}, cfg["compute"]["dtype"],
                   train=load_frame("train", cfg=cfg))["test"]
    h_a = f_a["has_history"].to_numpy()
    if (h_a & ~hist).any():
        raise RuntimeError("removing 2020 cannot create a history")

    cells, saved = [], {}

    def cell(p, label, population, mask, scores, comparisons, note=""):
        y = np.where(mask, main[label].to_numpy("float64"), np.nan)
        ok = ~np.isnan(y)
        _, e = np.unique(ed[ok], return_inverse=True)
        cells.append(dict(r=p, label=label, population=population, y=y[ok].astype(int), ed=e,
                          scores={k: v[ok] for k, v in scores.items()}, calibrated=set(), comparisons=comparisons,
                          note=note))
        for k, v in scores.items():
            saved[f"{p}|{label}|{k}"] = v

    def on(mask, values):
        out = np.full(len(main), np.nan)
        out[mask] = values
        return out

    for label in PRIMARY:
        s = specs[PH.model_name("P2a", "M1-H", label)]
        cell("P2a", label, "runners with a history without 2020", h_a,
             {"P2a M1-H": on(h_a, ph_score(ph_models, s, f_a[h_a].reset_index(drop=True))),
              "main M1": P[f"M1|{label}"].to_numpy(), "main M1-H": P[f"M1-H|{label}"].to_numpy()},
             [("H2", "P2a M1-H", "main M1"), ("H2 (main models, same rows)", "main M1-H", "main M1")],
             note=f"history counts changed for {change['count_changed']} runners; {change['lost_history']} lose "
                  f"their history ({change['history_before']} -> {change['history_after']})")
        fh = main[hist].reset_index(drop=True)
        s = specs[PH.model_name("P2b", "M1-H", label)]
        cell("P2b", label, "runners with history", hist,
             {"P2b M1-H": on(hist, ph_score(ph_models, s, fh)),
              "R3 M1": rob_score(rob_models, rspecs[RB.model_name("R3", "M1", label)], main, cfg),
              "main M1": P[f"M1|{label}"].to_numpy(), "main M1-H": P[f"M1-H|{label}"].to_numpy()},
             [("H2", "P2b M1-H", "R3 M1"), ("H2 (main models, same rows)", "main M1-H", "main M1")])
        s = specs[PH.model_name("P2c", "M1", label)]
        cell("P2c", label, "main test", np.ones(len(main), bool),
             {"P2c M1": ph_score(ph_models, s, main), "main B1": P[f"B1|{label}"].to_numpy(),
              "main M1": P[f"M1|{label}"].to_numpy()},
             [("H1", "P2c M1", "main B1"), ("H1 (main models, same rows)", "main M1", "main B1"),
              ("rest of the information", "main M1", "P2c M1")])

    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([main[KEYS].reset_index(drop=True), pd.DataFrame(saved)], axis=1).to_parquet(
        pred_dir / "posthoc_test.parquet", index=False)
    return cells


def run(cfg: dict, out: Path, pred_dir: Path, log) -> None:
    M, C, POP = [], [], []
    for c in build_cells(cfg, log, pred_dir):
        m, cmp, pop = evaluate_cell(c, cfg, log, status=PH.STATUS)
        M += m
        C += cmp
        POP.append(pop)
    from wall.privacy import protect_posthoc              # D38: P2a is a subset of P2b
    protect_posthoc(pd.DataFrame(M).rename(columns={"r": "check"})).to_csv(out / "posthoc_test_metrics.csv",
                                                                           index=False)
    pd.DataFrame(C).rename(columns={"r": "check"}).to_csv(out / "posthoc_test_comparisons.csv", index=False)
    protect_posthoc(pd.DataFrame(POP).rename(columns={"r": "check"})).to_csv(
        out / "posthoc_test_populations.csv", index=False)
    log.info("post-hoc tables written: %d metric rows, %d comparisons", len(M), len(C))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cfg = load_run()
    out, pred_dir = project_path("outputs", "tables"), project_path("data", "predictions", "posthoc")
    if "--out" in argv:
        base = argv[argv.index("--out") + 1]
        out, pred_dir = project_path(base, "tables"), project_path(base, "predictions")
    out.mkdir(parents=True, exist_ok=True)
    rd = RC.run_dir(cfg) / "posthoc"
    rd.mkdir(parents=True, exist_ok=True)
    log = RC.setup_logging(rd / "evaluate_posthoc.log")
    try:
        G.assert_posthoc_access()                     # before any test row is read
    except G.TestAccessError as e:
        log.error("guard: %s", e)
        return 3
    from threadpoolctl import threadpool_limits
    threadpool_limits(cfg["compute"]["num_threads"])
    if cfg["compute"]["low_priority"]:
        RC.set_low_priority()
    (rd / f"env_evaluate_posthoc_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(
        {**RC.environment(), "run_config": cfg, "out": str(out)}, indent=1), encoding="utf-8")
    t0 = time.perf_counter()
    run(cfg, out, pred_dir, log)
    log.info("evaluate_posthoc finished in %.0f s", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
