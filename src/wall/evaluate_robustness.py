"""Single test evaluation of the robustness models (session 4, plan v1 §8, D35; pre-specified).

Guard (D35 k): the tag `p06-models-frozen` with an intact models/manifest.json AND the tag
`p06-robustness-frozen` with an intact models/robustness/manifest.json, checked before any test row is read.
No model is fitted here. For every robustness variant the H1 / H2 comparisons (and, for R8, constrained M2 vs
M2 and vs M1) are recomputed: delta PR-AUC with edition-bootstrap 95 % CI (2,000 resamples, seed 20261129,
percentile), top-10 % capture (D33 rule) with CI, calibration slope and O/E (M2 variants after their Platt
recalibration), delta ROC-AUC as a point estimate. Next to each comparison: the main models on the same rows
(R4, R9) or the main result on the main test set (outputs/tables/test_confirmatory.csv, read by the report).

Outputs (aggregates only, column `status` on every row): outputs/tables/rob_test_metrics.csv,
rob_test_comparisons.csv, rob_test_populations.csv; per-runner scores in data/predictions/robustness/
(gitignored). Deterministic: a second run (`--out data/rerun_robustness`) must give identical hashes.

Usage:
    python -m wall.evaluate_robustness
    python -m wall.evaluate_robustness --out data/rerun_robustness
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from wall import guard as G
from wall import robustness as RB
from wall import runctl as RC
from wall import test_eval as TE
from wall import validate as VA
from wall.config import load_run, project_path
from wall.data import KEYS
from wall.evaluate_test import N_BOOT, edition_of
from wall.matrices import PRIMARY, finalise, load_frame
from wall.run_robustness import score
from wall.run_validation import Scorer, metric_row

HOLD_FAMILIES = ("H1", "H2")


# ---------------------------------------------------------------- data sources (test rows, behind the guard)


class Sources:
    """Test-side inputs. Every method is called after `assert_robustness_access`."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.models = G.robustness_manifest().parent
        self.main_models = project_path(cfg["paths"]["models_dir"])

    def main_frame(self) -> pd.DataFrame:
        from wall.test_frames import load_test_frame
        return load_test_frame("test", cfg=self.cfg)

    def r1_frame(self) -> pd.DataFrame:
        """Test rows after D29 only (published sex M, F, X or missing), New York 2026 excluded."""
        from wall.matrices import build_frames
        from wall.samples import without_missing_temperature
        p = RB.cache_dir() / "frame_test_r1.parquet"
        if not p.exists():
            raw = build_frames(("test",), uses_age=True, include_test=True, apply_sex_rule=False)["test"]
            f = finalise({"test": raw}, self.cfg["compute"]["dtype"], train=load_frame("train", cfg=self.cfg))["test"]
            f = f[without_missing_temperature(pd.DataFrame({"race": f["race"].astype(str), "year": f["year"]}))
                  .to_numpy()].reset_index(drop=True)
            f.to_parquet(p, index=False)
        return pd.read_parquet(p)

    def predictions(self) -> pd.DataFrame:
        return pd.read_parquet(project_path("data", "predictions", "test_core.parquet"))

    def variant_labels(self) -> tuple[pd.DataFrame, dict]:
        return RB.load_variant_labels(["test"], include_test=True)

    def robust_history(self, keys: pd.DataFrame) -> pd.DataFrame:
        return RB.robust_history(keys, ["train", "validation", "test"], include_test=True)

    def persons(self, keys: pd.DataFrame) -> tuple[set, pd.DataFrame]:
        b = G.load_base_rows("core", [*KEYS, "person_id", "link_main"], include_test=True)
        return RB.training_persons(), keys.merge(b.drop(columns="year"), on=KEYS, how="left")


# ---------------------------------------------------------------- bootstrap of one cell


def _boot_chunk(rows, counts, y, ed, scores, tops):
    out = []
    for r in rows:
        w = counts[r][ed]
        rec = {}
        for name, p in scores.items():
            rec[f"{name}|pr"] = TE.weighted_pr(y, p, w)
            rec[f"{name}|cap"] = tops[name].capture(counts[r])
        out.append(rec)
    return out


def evaluate_cell(cell: dict, cfg: dict, log, status: str = RB.STATUS) -> tuple[list[dict], list[dict], dict]:
    """cell: r, label, population, y, ed (edition codes), scores {name: p}, calibrated {name}, comparisons
    [(family, a, b)]. Returns metric rows, comparison rows and the population record (column `status`)."""
    y, ed, scores = cell["y"], cell["ed"], cell["scores"]
    n_ed = int(ed.max()) + 1
    counts = TE.bootstrap_counts(n_ed, N_BOOT, cfg["seed"])
    tops = {k: TE.TopShare(y, p, ed) for k, p in scores.items()}
    n_jobs = int(cfg["compute"]["num_threads"])
    chunks = [list(c) for c in np.array_split(np.arange(N_BOOT), n_jobs * 4)]
    t0 = time.perf_counter()
    res = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_boot_chunk)(c, counts, y, ed, scores, tops) for c in chunks)
    boot = pd.DataFrame([r for chunk in res for r in chunk])
    log.info("%s %s %s: %d scores, %d runners, %d editions, bootstrap %.0f s", cell["r"], cell["label"],
             cell["population"], len(scores), len(y), n_ed, time.perf_counter() - t0)
    key = dict(r=cell["r"], label=cell["label"], population=cell["population"])
    metrics, point = [], {}
    for name, p in scores.items():
        m = metric_row(y, p, calibrated=name in cell["calibrated"])
        cap = tops[name].capture()
        lo, hi = TE.percentile_ci(boot[f"{name}|pr"])
        clo, chi = TE.percentile_ci(boot[f"{name}|cap"])
        point[name] = dict(pr=m["pr_auc"], roc=m["roc_auc"], cap=cap)
        metrics.append(dict(**key, model=name, n=int(len(y)), positives=int(y.sum()), prevalence=float(y.mean()),
                            n_editions=n_ed, pr_auc=m["pr_auc"], pr_ci_low=lo, pr_ci_high=hi, roc_auc=m["roc_auc"],
                            calibration_slope=m.get("calibration_slope", np.nan),
                            observed_expected=m.get("observed_expected", np.nan),
                            top10_capture=cap, capture_ci_low=clo, capture_ci_high=chi, status=status))
    comps = []
    for family, a, b in cell["comparisons"]:
        d = boot[f"{a}|pr"] - boot[f"{b}|pr"]
        lo, hi = TE.percentile_ci(d)
        dc = boot[f"{a}|cap"] - boot[f"{b}|cap"]
        clo, chi = TE.percentile_ci(dc)
        delta = point[a]["pr"] - point[b]["pr"]
        holds = bool(delta > 0 and lo > 0) if family in HOLD_FAMILIES else None
        comps.append(dict(**key, family=family, model=a, reference=b, pr_model=point[a]["pr"],
                          pr_reference=point[b]["pr"], delta_pr=delta, delta_pr_ci_low=lo, delta_pr_ci_high=hi,
                          delta_roc=point[a]["roc"] - point[b]["roc"], cap_model=point[a]["cap"],
                          cap_reference=point[b]["cap"], delta_cap=point[a]["cap"] - point[b]["cap"],
                          delta_cap_ci_low=clo, delta_cap_ci_high=chi, conclusion_holds=holds, status=status))
    pop = dict(**key, editions=n_ed, runners=int(len(y)), positives=int(y.sum()), note=cell.get("note", ""),
               status=status)
    return metrics, comps, pop


# ---------------------------------------------------------------- cells


def codes(frame: pd.DataFrame) -> np.ndarray:
    e = edition_of(frame)
    return np.searchsorted(np.unique(e), e)


def build_cells(src: Sources, cfg: dict, log, pred_dir: Path) -> list[dict]:
    specs = {s["name"]: s for s in RB.model_list()}
    main_scorer = Scorer(cfg, project_path(cfg["paths"]["run_dir"], "tasks"))
    main_scorer.models = src.main_models

    def rob(r, model, label, frame, platt=False):
        s = specs[RB.model_name(r, model, label)]
        p = score(src.models, s, frame, cfg)
        if platt:
            pa = json.loads((src.models / f"platt_{s['name']}.json").read_text(encoding="utf-8"))
            p = VA.platt_apply(p, pa["a"], pa["b"])
        return p

    full = src.main_frame()
    main = full[full["in_main_test"]].reset_index(drop=True)
    P = src.predictions()
    if not main[KEYS].reset_index(drop=True).equals(P[KEYS]):
        raise RuntimeError("main predictions do not match the main test frame")
    hist = main["has_history"].to_numpy()
    cells, saved = [], {}

    def cell(r, label, population, frame_mask_y, scores, calibrated, comparisons, ed, note=""):
        y = frame_mask_y
        ok = ~np.isnan(y)
        cells.append(dict(r=r, label=label, population=population, y=y[ok].astype(int), ed=None, _ed=ed[ok],
                          scores={k: v[ok] for k, v in scores.items()}, calibrated=set(calibrated),
                          comparisons=comparisons, note=note))
        for k, v in scores.items():
            saved.setdefault(r, {})[f"{label}|{population}|{k}"] = (v, frame_keys[r])

    frame_keys: dict[str, pd.DataFrame] = {}
    ed_main = codes(main)
    lab_v, checks = src.variant_labels()
    log.info("variant labels on test: %s", checks)
    mv = main[KEYS].merge(lab_v, on=KEYS, how="left", validate="one_to_one")

    for label in PRIMARY:
        y = main[label].to_numpy("float64")
        # R1: no sex, rows with missing or X sex added
        f1 = RB.add_rank_all(src.r1_frame())
        frame_keys["R1"] = f1[KEYS]
        n_other = int((~f1["sex"].astype(str).isin(["M", "F"])).sum())
        cell("R1", label, "main test + rows without sex M/F", f1[label].to_numpy("float64"),
             {"R1 B1": rob("R1", "B1", label, f1), "R1 M1": rob("R1", "M1", label, f1),
              "R1 M2": rob("R1", "M2", label, f1, platt=True)},
             ["R1 B1", "R1 M1", "R1 M2"], [("H1", "R1 M1", "R1 B1")], codes(f1),
             note=f"{n_other} rows with sex other than M/F")
        # R2: no temperature, New York 2026 added
        f2 = full
        frame_keys["R2"] = f2[KEYS]
        cell("R2", label, "main test + New York 2026", f2[label].to_numpy("float64"),
             {"main B1": main_scorer.b1(label, f2), "R2 M1": rob("R2", "M1", label, f2),
              "R2 M2": rob("R2", "M2", label, f2, platt=True)},
             ["main B1", "R2 M1", "R2 M2"], [("H1", "R2 M1", "main B1")], codes(f2),
             note=f"{int((~f2['in_main_test']).sum())} New York 2026 rows")
        # R3: no field context
        frame_keys["R3"] = main[KEYS]
        cell("R3", label, "main test", y,
             {"R3 B1": rob("R3", "B1", label, main), "R3 M1": rob("R3", "M1", label, main),
              "R3 M2": rob("R3", "M2", label, main, platt=True)},
             ["R3 B1", "R3 M1", "R3 M2"], [("H1", "R3 M1", "R3 B1")], ed_main)
        # R4: without Boston (B1 scored on the whole main frame, deciles within edition)
        nb = (main["race"].astype(str) != "Boston").to_numpy()
        f4 = main[nb].reset_index(drop=True)
        frame_keys["R4"] = main[KEYS]
        sc = {"R4 B1": rob("R4", "B1", label, main), "R4 M1": rob("R4", "M1", label, main),
              "R4 M2": rob("R4", "M2", label, main, platt=True), "main B1": P[f"B1|{label}"].to_numpy(),
              "main M1": P[f"M1|{label}"].to_numpy(), "main M2": P[f"M2|{label}"].to_numpy()}
        cell("R4", label, "main test without Boston", np.where(nb, y, np.nan), sc, list(sc),
             [("H1", "R4 M1", "R4 B1"), ("H1 (main models, same rows)", "main M1", "main B1")], ed_main)
        hb = nb & hist
        fh = main[hb].reset_index(drop=True)
        sch = {k: np.full(len(main), np.nan) for k in ("R4 M1", "R4 M1-H", "R4 M2-H")}
        sch["R4 M1"][hb] = rob("R4", "M1", label, fh)
        sch["R4 M1-H"][hb] = rob("R4", "M1-H", label, fh)
        sch["R4 M2-H"][hb] = rob("R4", "M2-H", label, fh, platt=True)
        sch.update({"main M1": P[f"M1|{label}"].to_numpy(), "main M1-H": P[f"M1-H|{label}"].to_numpy(),
                    "main M2-H": P[f"M2-H|{label}"].to_numpy()})
        cell("R4", label, "runners with history, without Boston", np.where(hb, y, np.nan), sch, list(sch),
             [("H2", "R4 M1-H", "R4 M1"), ("H2 (main models, same rows)", "main M1-H", "main M1")], ed_main)
        del f4
        # R5: history with medium links
        h = src.robust_history(main[[*KEYS, "year"]])
        hist_cols = [c for c in h.columns if c.startswith("hist_")] + ["has_history"]
        f5 = main.drop(columns=hist_cols).merge(h, on=KEYS, how="left", validate="one_to_one")
        f5["has_history"] = f5["has_history"].fillna(False).astype(bool)
        f5 = finalise({"test": f5}, cfg["compute"]["dtype"], train=load_frame("train", cfg=cfg))["test"]
        h5 = f5["has_history"].to_numpy()
        frame_keys["R5"] = main[KEYS]
        s5 = {k: np.full(len(main), np.nan) for k in ("R5 M1-H", "R5 M2-H")}
        s5["R5 M1-H"][h5] = rob("R5", "M1-H", label, f5[h5].reset_index(drop=True))
        s5["R5 M2-H"][h5] = rob("R5", "M2-H", label, f5[h5].reset_index(drop=True), platt=True)
        s5["main M1"] = P[f"M1|{label}"].to_numpy()
        cell("R5", label, "runners with history (main or medium links)", np.where(h5, y, np.nan), s5, list(s5),
             [("H2", "R5 M1-H", "main M1")], ed_main,
             note=f"history: {int(hist.sum())} runners with main links, {int(h5.sum())} with link_robust")
        # R8: monotone M2
        frame_keys["R8"] = main[KEYS]
        s8 = {"R8 M2": rob("R8", "M2", label, main, platt=True), "main M2": P[f"M2|{label}"].to_numpy(),
              "main M1": P[f"M1|{label}"].to_numpy()}
        cell("R8", label, "main test", y, s8, list(s8),
             [("R8", "R8 M2", "main M2"), ("R8", "R8 M2", "main M1"), ("H3 (main models)", "main M2", "main M1")],
             ed_main)
        # R9: runners present in training removed
        trained, pk = src.persons(main[KEYS])
        seen = (pk["link_main"].fillna(False).astype(bool) & pk["person_id"].astype(str).isin(trained)).to_numpy()
        keep = ~seen
        frame_keys["R9"] = main[KEYS]
        s9 = {"main B1": P[f"B1|{label}"].to_numpy(), "main M1": P[f"M1|{label}"].to_numpy(),
              "main M2": P[f"M2|{label}"].to_numpy()}
        cell("R9", label, "main test without runners seen in training", np.where(keep, y, np.nan), s9, list(s9),
             [("H1", "main M1", "main B1")], ed_main, note=f"{int(seen.sum())} runners removed")
        s9h = {"main M1": P[f"M1|{label}"].to_numpy(), "main M1-H": P[f"M1-H|{label}"].to_numpy(),
               "main M2-H": P[f"M2-H|{label}"].to_numpy()}
        cell("R9", label, "runners with history, without runners seen in training", np.where(keep & hist, y, np.nan),
             s9h, list(s9h), [("H2", "main M1-H", "main M1")], ed_main,
             note=f"{int((seen & hist).sum())} runners with history removed")

    # R6 and R7: wall_v2 variants
    frame_keys["R6"] = frame_keys["R7"] = main[KEYS]
    y6 = mv[RB.R6_LABEL].to_numpy("float64")
    cell("R6", RB.R6_LABEL, "main test", y6,
         {"R6 B1": rob("R6", "B1", RB.R6_LABEL, main), "R6 M1": rob("R6", "M1", RB.R6_LABEL, main),
          "R6 M2": rob("R6", "M2", RB.R6_LABEL, main, platt=True)},
         ["R6 B1", "R6 M1", "R6 M2"], [("H1", "R6 M1", "R6 B1")], ed_main,
         note=f"label defined for {int(np.isfinite(y6).sum())} runners")
    for lab in RB.R7_LABELS:
        y7 = mv[lab].to_numpy("float64")
        cell("R7", lab, "main test", y7, {"R7 B1": rob("R7", "B1", lab, main), "R7 M1": rob("R7", "M1", lab, main)},
             ["R7 B1", "R7 M1"], [("H1", "R7 M1", "R7 B1")], ed_main)

    # per-runner scores (gitignored), one file per robustness, for the determinism check
    pred_dir.mkdir(parents=True, exist_ok=True)
    for r, cols in saved.items():
        keys = None
        out = {}
        for k, (v, kf) in cols.items():
            keys = kf if keys is None else keys
            out[k] = v
        pd.concat([keys.reset_index(drop=True), pd.DataFrame(out)], axis=1).to_parquet(
            pred_dir / f"rob_{r}.parquet", index=False)
    for c in cells:                             # edition codes recomputed on the cell's rows
        _, c["ed"] = np.unique(c.pop("_ed"), return_inverse=True)
    return cells


def run(cfg: dict, out: Path, pred_dir: Path, log, src: Sources | None = None) -> None:
    src = src or Sources(cfg)
    cells = build_cells(src, cfg, log, pred_dir)
    M, C, POP = [], [], []
    for c in cells:
        m, cmp, pop = evaluate_cell(c, cfg, log)
        M += m
        C += cmp
        POP.append(pop)
    pd.DataFrame(M).to_csv(out / "rob_test_metrics.csv", index=False)
    pd.DataFrame(C).to_csv(out / "rob_test_comparisons.csv", index=False)
    pd.DataFrame(POP).to_csv(out / "rob_test_populations.csv", index=False)
    log.info("robustness tables written: %d metric rows, %d comparisons", len(M), len(C))


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cfg = load_run()
    out = project_path("outputs", "tables")
    pred_dir = project_path("data", "predictions", "robustness")
    if "--out" in argv:
        base = argv[argv.index("--out") + 1]
        out, pred_dir = project_path(base, "tables"), project_path(base, "predictions")
    out.mkdir(parents=True, exist_ok=True)
    rd = RC.run_dir(cfg) / "robustness"
    rd.mkdir(parents=True, exist_ok=True)
    log = RC.setup_logging(rd / "evaluate_robustness.log")
    try:
        G.assert_robustness_access()                 # before any test row is read (D35 k)
    except G.TestAccessError as e:
        log.error("guard: %s", e)
        return 3
    from threadpoolctl import threadpool_limits
    threadpool_limits(cfg["compute"]["num_threads"])
    if cfg["compute"]["low_priority"]:
        RC.set_low_priority()
    (rd / f"env_evaluate_robustness_{time.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(
        {**RC.environment(), "run_config": cfg, "out": str(out)}, indent=1), encoding="utf-8")
    t0 = time.perf_counter()
    log.info("evaluate_robustness start -> %s", out)
    run(cfg, out, pred_dir, log)
    log.info("evaluate_robustness finished in %.0f s", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
