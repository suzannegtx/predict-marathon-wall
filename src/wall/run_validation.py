"""Step 2 of session 2: scores the frozen-to-be models on VALIDATION editions (2021-2022).

Uses of validation (analysis plan v1 §5, CLAUDE.md modelling rule 3):
- Platt recalibration of M2 and M2-H (parameters saved to models/platt_<model>_<label>.json);
- top-10 % risk thresholds (models/thresholds_top10.json);
- leakage alarm: validation PR-AUC > 0.90 or ROC-AUC > 0.95 for any model -> exit code 2, stop.
The validation metrics of every model (before and after Platt for M2 / M2-H) are reported, with the
leave-one-race-out results of step 1 (training years, H4b), the model selection and the compute time.

Test and external rows are never read (wall.matrices.load_frame refuses them). Outputs are aggregated
tables in outputs/tables/ (validation_*.csv, loro_*.csv, model_selection_*.csv, training_compute.csv).

Usage:
    python -m wall.run_validation
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from wall import baselines as BL
from wall import evaluate as EV
from wall import ladder as LD
from wall import runctl as RC
from wall import validate as VA
from wall.config import load_labels, load_run, project_path
from wall.matrices import PRIMARY, SURFACE, delta_name, load_frame

TAUS = (0.50, 0.75, 0.90, 0.95)
M3_EXCEEDANCE_S = 0.25           # P(S > 0.25) used as a wall_smyth30 risk score (leakage alarm only)


def task(tasks_dir: Path, tid: str) -> dict:
    return json.loads((tasks_dir / f"{tid}.json").read_text(encoding="utf-8"))


def metric_row(y, p, calibrated: bool = True) -> dict:
    """Metric set; constant scores (B0) get no slope, scores that are not probabilities (B2) get
    discrimination only."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype="float64")
    if not calibrated:
        return EV.metrics(y, p, with_calibration=False)
    if np.ptp(p) == 0:
        out = EV.metrics(y, p, with_calibration=False)
        pc = np.clip(p, EV.EPS, 1 - EV.EPS)
        out.update(brier=float(brier_score_loss(y, pc)), log_loss=float(log_loss(y, pc, labels=[0, 1])),
                   calibration_slope=np.nan,
                   calibration_intercept=float(EV.logit(y.mean())[()] - EV.logit(p[0])[()]),
                   observed_expected=float(y.sum() / p.sum()))
        return out
    return EV.metrics(y, p)


class Scorer:
    """Loads frozen model files and scores validation rows."""

    def __init__(self, cfg: dict, tasks_dir: Path):
        self.cfg, self.tasks = cfg, tasks_dir
        self.models = project_path(cfg["paths"]["models_dir"])

    def m1(self, name: str, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
        m = joblib.load(self.models / f"{name}.joblib")
        return m.predict_proba(LD.m1_input(frame, features))[:, 1]

    def lgb(self, name: str, frame: pd.DataFrame, features: list[str]) -> np.ndarray:
        import lightgbm as lgb
        b = lgb.Booster(model_file=str(self.models / f"{name}.txt"))
        if b.feature_name() != [f"Column_{i}" for i in range(len(features))] and b.feature_name() != features:
            raise ValueError(f"{name}: unexpected feature names {b.feature_name()}")
        X, _ = LD.lgb_matrix(frame, features)
        return b.predict(X, num_threads=self.cfg["compute"]["num_threads"])

    def b1(self, label: str, frame: pd.DataFrame) -> np.ndarray:
        prev = json.loads((self.models / f"b0_{label}.json").read_text(encoding="utf-8"))["prevalence"]
        t = pd.read_csv(self.models / f"b1_{label}.csv", keep_default_na=False, na_values=[""])
        return BL.B1.from_table(t, prev).predict(frame)

    def b0(self, label: str, n: int) -> np.ndarray:
        prev = json.loads((self.models / f"b0_{label}.json").read_text(encoding="utf-8"))["prevalence"]
        return np.full(n, prev)


def edition(frame: pd.DataFrame) -> np.ndarray:
    return (frame["race"].astype(str) + "|" + frame["year"].astype(str)).to_numpy()


def run(cfg: dict, log) -> int:
    rd = RC.run_dir(cfg)
    tasks_dir = rd / "tasks"
    out = project_path("outputs", "tables")
    S = Scorer(cfg, tasks_dir)
    val = load_frame("validation", cfg=cfg)
    log.info("validation frame: %d rows, %d editions", len(val), len(np.unique(edition(val))))

    # start temperature outside the training range (plan v1 §2): metrics also reported separately
    ttr = load_frame("train", columns=["temp_c"], cfg=cfg)["temp_c"]
    t_lo, t_hi = float(ttr.min()), float(ttr.max())
    outside_temp = ((val["temp_c"] < t_lo) | (val["temp_c"] > t_hi)).to_numpy()
    log.info("training temperature range %.1f-%.1f C; validation rows outside: %d", t_lo, t_hi, int(outside_temp.sum()))

    metrics, thresholds, platt, bins, curves, m3rows, h5rows = [], [], {}, [], [], [], []
    scores: dict = {}

    def record(model, label, pop, stage, y, p, calibrated=True, curve=True, cal_bins=True, threshold=True):
        r = dict(model=model, label=label, population=pop, stage=stage, **metric_row(y, p, calibrated))
        r["leakage_alarm"] = EV.leakage_alarm(r["pr_auc"], r["roc_auc"])
        metrics.append(r)
        key = dict(model=model, label=label, population=pop, stage=stage)
        if cal_bins and calibrated:
            bins.append(VA.calibration_bins(y, p).assign(**key))
        if curve:
            curves.append(VA.curve_points(y, p).assign(**key))
        if threshold:
            thr = VA.top_share_threshold(p)
            thresholds.append(dict(**key, threshold=thr, **VA.capture(y, p, thr)))
        log.info("%s %s %s %s: PR-AUC %.3f ROC-AUC %.3f", model, label, pop, stage, r["pr_auc"], r["roc_auc"])

    for lab in PRIMARY:
        main = val[val[lab].notna()].reset_index(drop=True)
        hist = main[main["has_history"]].reset_index(drop=True)
        for pop, f in (("all", main), ("history", hist)):
            y = f[lab].to_numpy("float64").astype(int)
            ed = edition(f)
            record("B0", lab, pop, "raw", y, S.b0(lab, len(f)), curve=False, cal_bins=False, threshold=False)
            record("B1", lab, pop, "raw", y, S.b1(lab, f))
            record("B2", lab, pop, "score", y, f["drift_15_20_vs_5_10"].to_numpy("float64"), calibrated=False)
            m1 = task(tasks_dir, f"m1__{lab}__final")["result"]
            record("M1", lab, pop, "raw", y, S.m1(f"m1_{lab}", f, m1["features"]))
            m2 = task(tasks_dir, f"m2__{lab}__final")["result"]
            p2 = S.lgb(f"m2_{lab}", f, m2["features"])
            if pop == "all":
                # Platt of M2 is fitted on all validation runners; applied as is to the history subset
                platt[("M2", lab)] = VA.platt_fit(y, p2)
                record("M2", lab, pop, "raw", y, p2, threshold=False)
                record("M2", lab, pop, "platt_cross_edition", y, VA.platt_cross_edition(y, p2, ed),
                       curve=False, threshold=False)
            record("M2", lab, pop, "platt", y, VA.platt_apply(p2, **platt[("M2", lab)]))
            if pop == "history":
                m1h = task(tasks_dir, f"m1h__{lab}__final")["result"]
                record("M1-H", lab, pop, "raw", y, S.m1(f"m1h_{lab}", f, m1h["features"]))
                m2h = task(tasks_dir, f"m2h__{lab}__final")["result"]
                ph = S.lgb(f"m2h_{lab}", f, m2h["features"])
                platt[("M2-H", lab)] = VA.platt_fit(y, ph)
                record("M2-H", lab, pop, "raw", y, ph, threshold=False)
                record("M2-H", lab, pop, "platt_cross_edition", y, VA.platt_cross_edition(y, ph, ed),
                       curve=False, threshold=False)
                record("M2-H", lab, pop, "platt", y, VA.platt_apply(ph, **platt[("M2-H", lab)]))
            else:
                e1 = task(tasks_dir, f"ext_m1__{lab}")["result"]
                record("M1 no age/race (external)", lab, pop, "raw", y, S.m1(f"ext_m1_{lab}", f, e1["features"]),
                       curve=False, cal_bins=False, threshold=False)
                e2 = task(tasks_dir, f"ext_m2__{lab}")["result"]
                record("M2 no age/race (external)", lab, pop, "raw", y, S.lgb(f"ext_m2_{lab}", f, e2["features"]),
                       curve=False, cal_bins=False, threshold=False)

        # editions outside the training temperature range: M1 and M2 (after Platt) reported separately
        f = val[val[lab].notna() & outside_temp].reset_index(drop=True)
        if len(f):
            y = f[lab].to_numpy("float64").astype(int)
            record("M1", lab, "temp_outside_training", "raw", y,
                   S.m1(f"m1_{lab}", f, task(tasks_dir, f"m1__{lab}__final")["result"]["features"]),
                   curve=False, cal_bins=False, threshold=False)
            p2 = S.lgb(f"m2_{lab}", f, task(tasks_dir, f"m2__{lab}__final")["result"]["features"])
            record("M2", lab, "temp_outside_training", "platt", y, VA.platt_apply(p2, **platt[("M2", lab)]),
                   curve=False, cal_bins=False, threshold=False)

    # H5 cells: leakage alarm only (their analysis is on the test set, plan v1 §7)
    cells = [*SURFACE, *[delta_name(d) for d in load_labels()["wall_v2"]["delta_grid"]]]
    for cell in cells:
        f = val[val[cell].notna()].reset_index(drop=True)
        y = f[cell].to_numpy("float64").astype(int)
        r = task(tasks_dir, f"h5__{cell}")["result"]
        p = S.m1(f"h5_{cell}", f, LD.m1_columns())
        m = EV.metrics(y, p, with_calibration=False)
        h5rows.append(dict(model="M1 (H5)", label=cell, C=r["C"], **m,
                           leakage_alarm=EV.leakage_alarm(m["pr_auc"], m["roc_auc"])))
    log.info("H5: %d cells scored", len(h5rows))

    # M3: pinball loss, coverage of each quantile, crossing, P(S > 0.25) as a wall_smyth30 score
    f = val[val["severity"].notna() & val["wall_smyth30"].notna()].reset_index(drop=True)
    s = f["severity"].to_numpy("float64")
    q = np.column_stack([S.lgb(f"m3_tau{int(round(t * 100))}", f,
                               task(tasks_dir, f"m3__tau{int(round(t * 100))}__final")["result"]["features"])
                         for t in TAUS])
    for j, t in enumerate(TAUS):
        m3rows.append(dict(tau=t, n=int(len(s)), pinball=EV.pinball(s, q[:, j], t),
                           coverage=float(np.mean(s <= q[:, j]))))
    crossing = float(np.mean(np.any(np.diff(q, axis=1) < 0, axis=1)))
    pex = EV.exceedance_probability(q, TAUS, M3_EXCEEDANCE_S)
    y = f["wall_smyth30"].to_numpy("float64").astype(int)
    m = EV.metrics(y, pex, with_calibration=False)
    metrics.append(dict(model="M3 P(S>0.25)", label="wall_smyth30", population="all", stage="score", **m,
                        leakage_alarm=EV.leakage_alarm(m["pr_auc"], m["roc_auc"])))
    m3 = pd.DataFrame(m3rows).assign(crossing_share=crossing)

    # temperature outside the training range (plan v1 §2): validation editions flagged
    temp = val.groupby(["race", "year"], observed=True)["temp_c"].first().reset_index()
    outside = temp[(temp["temp_c"] < t_lo) | (temp["temp_c"] > t_hi)].assign(training_min=t_lo, training_max=t_hi)

    # files ------------------------------------------------------------------
    mt = pd.DataFrame(metrics)
    mt.to_csv(out / "validation_metrics.csv", index=False)
    pd.DataFrame(h5rows).to_csv(out / "validation_h5_alarm.csv", index=False)
    pd.DataFrame(thresholds).to_csv(out / "validation_thresholds.csv", index=False)
    pd.concat(bins, ignore_index=True).to_csv(out / "validation_calibration_bins.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(out / "validation_curves.csv", index=False)
    m3.to_csv(out / "validation_m3.csv", index=False)
    outside.to_csv(out / "validation_temperature_outside_range.csv", index=False)
    pl = pd.DataFrame([dict(model=k[0], label=k[1], **v) for k, v in platt.items()])
    pl.to_csv(out / "validation_platt.csv", index=False)
    for (model, lab), v in platt.items():
        name = f"platt_{'m2h' if model == 'M2-H' else 'm2'}_{lab}.json"
        (S.models / name).write_text(json.dumps(dict(model=model, label=lab, method="Platt scaling on logit(p)",
                                                     fitted_on="validation editions 2021-2022, all runners"
                                                     if model == "M2" else
                                                     "validation editions 2021-2022, runners with history",
                                                     **v), indent=1), encoding="utf-8")
    th = pd.DataFrame(thresholds)
    th_json = {f"{r.model}|{r.label}|{r.population}|{r.stage}": r.threshold for r in th.itertuples()}
    (S.models / "thresholds_top10.json").write_text(json.dumps(
        dict(share=VA.TOP_SHARE, fitted_on="validation editions 2021-2022", thresholds=th_json), indent=1),
        encoding="utf-8")

    alarm = bool(mt["leakage_alarm"].any() or pd.DataFrame(h5rows)["leakage_alarm"].any())
    log.info("leakage alarm: %s", alarm)
    return 2 if alarm else 0


def step1_tables(cfg: dict) -> None:
    """Aggregates of step 1 for the report: LORO per race and dispersion, model selection, compute."""
    rd = RC.run_dir(cfg)
    tasks_dir = rd / "tasks"
    out = project_path("outputs", "tables")
    loro = [task(tasks_dir, p.stem)["result"] for p in sorted(tasks_dir.glob("loro_m*__*.json"))]
    keep = ["model", "label", "held_out_race", "n_editions", "n", "positives", "prevalence", "pr_auc", "roc_auc",
            "brier", "log_loss", "calibration_slope", "calibration_intercept", "observed_expected",
            "calibration_acceptable"]
    lr = pd.DataFrame(loro)[keep]
    lr.to_csv(out / "loro_by_race.csv", index=False)
    VA.log_oe_dispersion(lr).to_csv(out / "loro_dispersion.csv", index=False)

    sel = []
    for prefix, model in (("m1", "M1"), ("m1h", "M1-H")):
        for lab in PRIMARY:
            r = task(tasks_dir, f"{prefix}__{lab}__final")["result"]
            for c, v in r["cv_mean_log_loss"].items():
                sel.append(dict(model=model, label=lab, C=float(c), cv_mean_log_loss=v,
                                selected=float(c) == r["selected_C"], n_iter_final=r["n_iter"],
                                converged_final=r["converged"], n_rows=r["n_rows"]))
    pd.DataFrame(sel).to_csv(out / "model_selection_m1.csv", index=False)
    sel = []
    for prefix, model in (("m2", "M2"), ("m2h", "M2-H")):
        for lab in PRIMARY:
            r = task(tasks_dir, f"{prefix}__{lab}__final")["result"]
            ll = pd.Series(r["cv_mean_log_loss"]).sort_values()
            sel.append(dict(model=model, label=lab, selected_config=r["selected_config"], **r["params"],
                            n_trees=r["n_trees"], fold_best_iterations=" ".join(map(str, r["fold_best_iterations"])),
                            cv_log_loss_selected=float(ll.iloc[0]), cv_log_loss_second=float(ll.iloc[1]),
                            cv_log_loss_worst=float(ll.iloc[-1]), n_rows=r["n_rows"]))
    for t in TAUS:
        r = task(tasks_dir, f"m3__tau{int(round(t * 100))}__final")["result"]
        sel.append(dict(model=f"M3 tau={t}", label="severity", selected_config="M2 wall_smyth30 (D30b)",
                        **r["params"], n_trees=r["n_trees"],
                        fold_best_iterations=" ".join(map(str, r["fold_best_iterations"])), n_rows=r["n_rows"]))
    pd.DataFrame(sel).to_csv(out / "model_selection_lgb.csv", index=False)

    prog = json.loads((rd / "progress.json").read_text(encoding="utf-8"))
    t = pd.DataFrame(prog["tasks"])
    comp = (t.groupby("group").agg(tasks=("id", "size"), done=("status", lambda s: int((s == "done").sum())),
                                   compute_seconds=("seconds", "sum"), estimated_seconds=("est_seconds", "sum"))
            .reset_index())
    comp.to_csv(out / "training_compute.csv", index=False)
    started = pd.Timestamp(prog["started"])
    updated = pd.Timestamp(prog["updated"])
    (out / "training_wallclock.json").write_text(json.dumps(dict(
        started=prog["started"], finished=prog["updated"], wall_seconds=(updated - started).total_seconds(),
        compute_seconds=float(t["seconds"].sum()), tasks=int(len(t)))), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    cfg = load_run()
    rd = RC.run_dir(cfg)
    log = RC.setup_logging(rd / "validation.log")
    from threadpoolctl import threadpool_limits
    threadpool_limits(cfg["compute"]["num_threads"])
    if cfg["compute"]["low_priority"]:
        RC.set_low_priority()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (rd / f"env_validation_{stamp}.json").write_text(json.dumps(
        {**RC.environment(), "run_config": cfg}, indent=1), encoding="utf-8")
    t0 = time.perf_counter()
    step1_tables(cfg)
    code = run(cfg, log)
    log.info("validation finished in %.0f s (exit code %d)", time.perf_counter() - t0, code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
