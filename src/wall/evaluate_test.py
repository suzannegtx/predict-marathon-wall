"""Single test evaluation (session 3): analysis plan v1 §6-§7 with D31 and D32.

One pass computes every planned prediction and metric on the test editions (2023-2026), with the frozen
models of models/manifest.json (tag p06-models-frozen). Nothing is refitted: M2 / M2-H use the frozen
Platt parameters, every threshold is the frozen validation threshold (models/thresholds_top10.json).

Steps:
  0. guard: tag p06-models-frozen exists and every model hash matches the manifest (else stop);
  1. predictions on the main test set (25 editions, New York 2026 excluded) and on the 18 external
     editions; per-runner predictions saved to data/predictions/ (gitignored);
  2. confirmatory tests H1-a/b, H2-a/b: edition bootstrap (2,000 resamples, seed 20261129), percentile
     CI, p = 2 x share(delta <= 0), Holm over the 4 tests (D32a, a-prime, b); H3 with the same resamples;
  3. exploratory: all metrics (overall, per race), H4a, H5, M3, B2, decision curves, external validation,
     interpretation (TreeSHAP on M2, M1 contributions and marginal effects), H7 (V2-V4 on test editions).
Outputs: outputs/tables/test_*.csv (aggregates only, cells < 10 suppressed where counts are shown).
Deterministic: re-running without a code change gives identical tables (D32l).

Usage:
    python -m wall.evaluate_test                       # official pass -> outputs/tables
    python -m wall.evaluate_test --out data/rerun      # determinism check -> another folder
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr

from wall import evaluate as EV
from wall import f5f6 as F6
from wall import guard as G
from wall import labels as L
from wall import ladder as LD
from wall import runctl as RC
from wall import test_eval as TE
from wall import validate as VA
from wall.config import load_labels, load_run, project_path
from wall.data import KEYS
from wall.matrices import PRIMARY, SURFACE, delta_name
from wall.run_validation import Scorer, metric_row, task
from wall.test_frames import load_test_frame

TAUS = (0.50, 0.75, 0.90, 0.95)
N_BOOT = 2000
SHAP_N = 100_000
S_GRID = [round(0.05 * i, 2) for i in range(11)]
DC_GRID = {"wall_smyth30": np.round(np.arange(0.05, 0.6001, 0.01), 3),
           "wall_v2": np.round(np.arange(0.01, 0.2001, 0.005), 3)}
T_TRAIN = (0.0, 19.1)                 # training start-temperature range (plan v1 §2)
CONFIRMATORY = [("H1-a", "wall_smyth30", "all", "M1", "B1"), ("H1-b", "wall_v2", "all", "M1", "B1"),
                ("H2-a", "wall_smyth30", "history", "M1-H", "M1"), ("H2-b", "wall_v2", "history", "M1-H", "M1")]
H3 = [("H3", "wall_smyth30", "all", "M2", "M1"), ("H3", "wall_v2", "all", "M2", "M1"),
      ("H3-H", "wall_smyth30", "history", "M2-H", "M1-H"), ("H3-H", "wall_v2", "history", "M2-H", "M1-H")]
BOOT_MODELS = {"all": ["B1", "M1", "M2"], "history": ["M1", "M1-H", "M2-H"]}


def edition_of(f: pd.DataFrame) -> np.ndarray:
    return (f["race"].astype(str) + "|" + f["year"].astype(str)).to_numpy()


# ---------------------------------------------------------------- bootstrap (module level for joblib)


def _boot_chunk(rows: list[int], counts: np.ndarray, specs: dict) -> list[dict]:
    out = []
    for r in rows:
        rec = {"resample": int(r)}
        for key, s in specs.items():
            w = counts[r][s["ed"]]
            for m, p in s["scores"].items():
                pr, roc = TE.weighted_scores(s["y"], p, w)
                rec[f"{key}|{m}|pr"], rec[f"{key}|{m}|roc"] = pr, roc
                rec[f"{key}|{m}|cap"] = TE.weighted_capture(s["y"], p, s["thr"][m], w)
        out.append(rec)
    return out


def bootstrap(specs: dict, n_editions: int, cfg: dict, log) -> pd.DataFrame:
    counts = TE.bootstrap_counts(n_editions, N_BOOT, cfg["seed"])
    n_jobs = int(cfg["compute"]["num_threads"])
    chunks = [list(c) for c in np.array_split(np.arange(N_BOOT), n_jobs * 4)]
    t0 = time.perf_counter()
    res = Parallel(n_jobs=n_jobs, backend="loky")(delayed(_boot_chunk)(c, counts, specs) for c in chunks)
    log.info("bootstrap: %d resamples in %.0f s", N_BOOT, time.perf_counter() - t0)
    return pd.DataFrame([r for chunk in res for r in chunk]).sort_values("resample").reset_index(drop=True)


def comparisons(defs, obs: dict, boot: pd.DataFrame, with_p: bool) -> pd.DataFrame:
    rows = []
    for test, lab, pop, a, b in defs:
        key = f"{lab}|{pop}"
        r = dict(test=test, label=lab, population=pop, model=a, reference=b, n=obs[key]["n"],
                 positives=obs[key]["positives"], prevalence=obs[key]["prevalence"])
        for met in ("pr", "roc", "cap"):
            va, vb = obs[key][a][met], obs[key][b][met]
            d = boot[f"{key}|{a}|{met}"] - boot[f"{key}|{b}|{met}"]
            lo, hi = TE.percentile_ci(d)
            r.update({f"{met}_model": va, f"{met}_reference": vb, f"delta_{met}": va - vb,
                      f"delta_{met}_ci_low": lo, f"delta_{met}_ci_high": hi})
            if met == "pr" and with_p:
                r["p_raw"] = TE.p_value(d)
        rows.append(r)
    out = pd.DataFrame(rows)
    if with_p:
        out["p_holm"] = TE.holm(out["p_raw"])
        out["supported"] = (out["p_holm"] < 0.05) & (out["delta_pr"] > 0)
    return out


# ---------------------------------------------------------------- main pass


def run(cfg: dict, out: Path, pred_dir: Path, log) -> dict:
    rd = RC.run_dir(cfg)
    tasks_dir = rd / "tasks"
    S = Scorer(cfg, tasks_dir)
    feats = lambda tid: task(tasks_dir, tid)["result"]["features"]      # noqa: E731
    platt = {(m, lab): json.loads((S.models / f"platt_{p}_{lab}.json").read_text(encoding="utf-8"))
             for m, p in (("M2", "m2"), ("M2-H", "m2h")) for lab in PRIMARY}
    thr = json.loads((S.models / "thresholds_top10.json").read_text(encoding="utf-8"))["thresholds"]

    T = load_test_frame("test", cfg=cfg)
    main = T[T["in_main_test"]].reset_index(drop=True)
    del T
    ed_main = edition_of(main)
    editions = sorted(set(ed_main))
    ed_idx = np.searchsorted(editions, ed_main)
    hist = main["has_history"].to_numpy()
    log.info("main test: %d runners, %d editions, %d with history", len(main), len(editions), int(hist.sum()))

    # 1. predictions ---------------------------------------------------------------------------------
    P: dict[str, np.ndarray] = {}
    for lab in PRIMARY:
        P[f"B0|{lab}"] = S.b0(lab, len(main))
        P[f"B1|{lab}"] = S.b1(lab, main)
        P[f"M1|{lab}"] = S.m1(f"m1_{lab}", main, feats(f"m1__{lab}__final"))
        raw = S.lgb(f"m2_{lab}", main, feats(f"m2__{lab}__final"))
        P[f"M2raw|{lab}"] = raw
        P[f"M2|{lab}"] = VA.platt_apply(raw, platt[("M2", lab)]["a"], platt[("M2", lab)]["b"])
        P[f"EXT_M1|{lab}"] = S.m1(f"ext_m1_{lab}", main, feats(f"ext_m1__{lab}"))
        P[f"EXT_M2|{lab}"] = S.lgb(f"ext_m2_{lab}", main, feats(f"ext_m2__{lab}"))
        h = main[hist]
        for name, key in (("M1-H", "m1h"),):
            v = np.full(len(main), np.nan)
            v[hist] = S.m1(f"{key}_{lab}", h, feats(f"{key}__{lab}__final"))
            P[f"{name}|{lab}"] = v
        v = np.full(len(main), np.nan)
        v[hist] = S.lgb(f"m2h_{lab}", h, feats(f"m2h__{lab}__final"))
        P[f"M2-Hraw|{lab}"] = v
        P[f"M2-H|{lab}"] = VA.platt_apply(v, platt[("M2-H", lab)]["a"], platt[("M2-H", lab)]["b"])
    P["B2"] = main["drift_15_20_vs_5_10"].to_numpy("float64")
    q = np.column_stack([S.lgb(f"m3_tau{int(round(t * 100))}", main, feats(f"m3__tau{int(round(t * 100))}__final"))
                         for t in TAUS])
    for j, t in enumerate(TAUS):
        P[f"M3_q{int(round(t * 100))}"] = q[:, j]
    P["M3_p025"] = TE.exceedance(q, TAUS, 0.25)
    cells = [*SURFACE, *[delta_name(d) for d in load_labels()["wall_v2"]["delta_grid"]]]
    for cell in cells:
        P[f"H5|{cell}"] = S.m1(f"h5_{cell}", main, LD.m1_columns())
    log.info("predictions: %d columns", len(P))
    pred_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([main[KEYS].reset_index(drop=True), pd.DataFrame(P)], axis=1).to_parquet(
        pred_dir / "test_core.parquet", index=False)

    def pick(model, lab):
        return P["B2"] if model == "B2" else P[f"{model}|{lab}"]

    # 2. metrics, overall ---------------------------------------------------------------------------
    metrics, bins, curves = [], [], []
    stage_of = {"B2": "score", "M2": "platt", "M2-H": "platt"}

    def record(model, lab, pop, stage, y, p, mask, calibrated=True, cal=True, curve=True, **extra):
        yy, pp = y[mask], p[mask]
        r = dict(model=model, label=lab, population=pop, stage=stage, **extra, **metric_row(yy, pp, calibrated))
        k = f"{model}|{lab}|{pop}|{stage}"
        if k in thr:
            r.update(threshold=thr[k], **VA.capture(yy, pp, thr[k]))
        metrics.append(r)
        key = dict(model=model, label=lab, population=pop, stage=stage)
        if cal and calibrated:
            bins.append(VA.calibration_bins(yy, pp).assign(**key))
        if curve:
            curves.append(VA.curve_points(yy, pp).assign(**key))
        return r

    allm = np.ones(len(main), bool)
    for lab in PRIMARY:
        y = main[lab].to_numpy("float64").astype(int)
        for pop, m in (("all", allm), ("history", hist)):
            record("B0", lab, pop, "raw", y, pick("B0", lab), m, curve=False, cal=False)
            record("B1", lab, pop, "raw", y, pick("B1", lab), m)
            record("B2", lab, pop, "score", y, P["B2"], m, calibrated=False)
            record("M1", lab, pop, "raw", y, pick("M1", lab), m)
            record("M2", lab, pop, "raw", y, P[f"M2raw|{lab}"], m, curve=False)
            record("M2", lab, pop, "platt", y, pick("M2", lab), m)
            if pop == "history":
                record("M1-H", lab, pop, "raw", y, pick("M1-H", lab), m)
                record("M2-H", lab, pop, "raw", y, P[f"M2-Hraw|{lab}"], m, curve=False)
                record("M2-H", lab, pop, "platt", y, pick("M2-H", lab), m)
            else:
                record("M1 no age/race (external)", lab, pop, "raw", y, P[f"EXT_M1|{lab}"], m, curve=False, cal=False)
                record("M2 no age/race (external)", lab, pop, "raw", y, P[f"EXT_M2|{lab}"], m, curve=False, cal=False)
        hot = ((main["temp_c"] < T_TRAIN[0]) | (main["temp_c"] > T_TRAIN[1])).to_numpy()
        if hot.any():
            record("M1", lab, "temp_outside_training", "raw", y, pick("M1", lab), hot, curve=False, cal=False)
            record("M2", lab, "temp_outside_training", "platt", y, pick("M2", lab), hot, curve=False, cal=False)
    y30 = main["wall_smyth30"].to_numpy("float64").astype(int)
    record("M3 P(S>0.25)", "wall_smyth30", "all", "score", y30, P["M3_p025"], allm, calibrated=False, curve=False)
    mt = pd.DataFrame(metrics)
    mt["leakage_alarm"] = [EV.leakage_alarm(a, b) for a, b in zip(mt.pr_auc, mt.roc_auc)]
    mt.to_csv(out / "test_metrics.csv", index=False)
    pd.concat(bins, ignore_index=True).to_csv(out / "test_calibration_bins.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(out / "test_curves.csv", index=False)
    log.info("metrics: %d rows", len(mt))

    # 3. confirmatory tests and H3 (edition bootstrap) ------------------------------------------------
    specs, obs = {}, {}
    for lab in PRIMARY:
        y = main[lab].to_numpy("float64").astype(int)
        for pop, m in (("all", allm), ("history", hist)):
            key = f"{lab}|{pop}"
            scores = {mod: pick(mod, lab)[m] for mod in BOOT_MODELS[pop]}
            tkeys = {mod: f"{mod}|{lab}|{pop}|{stage_of.get(mod, 'raw')}" for mod in BOOT_MODELS[pop]}
            specs[key] = dict(y=y[m], ed=ed_idx[m], scores=scores, thr={k: thr[v] for k, v in tkeys.items()})
            o = dict(n=int(m.sum()), positives=int(y[m].sum()), prevalence=float(y[m].mean()))
            for mod, p in scores.items():
                pr, roc = TE.weighted_scores(y[m], p, np.ones(int(m.sum())))
                o[mod] = dict(pr=pr, roc=roc, cap=TE.weighted_capture(y[m], p, specs[key]["thr"][mod], np.ones(int(m.sum()))))
            obs[key] = o
    boot = bootstrap(specs, len(editions), cfg, log)
    boot.round(10).to_csv(out / "test_bootstrap_resamples.csv", index=False)
    conf = comparisons(CONFIRMATORY, obs, boot, with_p=True)
    conf.to_csv(out / "test_confirmatory.csv", index=False)
    comparisons(H3, obs, boot, with_p=False).assign(
        little_gain=lambda d: d["delta_pr"] < 0.02).to_csv(out / "test_h3.csv", index=False)

    # 4. per race -------------------------------------------------------------------------------------
    race = main["race"].astype(str).to_numpy()
    rows = []
    for lab in PRIMARY:
        y = main[lab].to_numpy("float64").astype(int)
        for rc in sorted(set(race)):
            for pop, base_mask, models in (("all", allm, [("B0", "raw"), ("B1", "raw"), ("B2", "score"), ("M1", "raw"),
                                                          ("M2raw", "raw"), ("M2", "platt")]),
                                           ("history", hist, [("M1", "raw"), ("M1-H", "raw"), ("M2-Hraw", "raw"),
                                                              ("M2-H", "platt")])):
                msk = base_mask & (race == rc)
                for mod, stage in models:
                    p = pick(mod, lab)[msk]
                    name = mod.replace("raw", "")
                    calibrated = mod != "B2"
                    mr = metric_row(y[msk], p, calibrated)
                    rows.append(dict(race=rc, model=name, label=lab, population=pop, stage=stage,
                                     n_editions=int(len(set(ed_main[msk]))), **mr))
    pd.DataFrame(rows).to_csv(out / "test_metrics_by_race.csv", index=False)

    # 5. H4a: O/E per edition vs start temperature ------------------------------------------------------
    temp = main.groupby(ed_main)["temp_c"].first()
    rows, rho = [], []
    for lab in PRIMARY:
        y = main[lab].to_numpy("float64")
        for mod, pop, m in (("B0", "all", allm), ("B1", "all", allm), ("M1", "all", allm), ("M2raw", "all", allm),
                            ("M2", "all", allm), ("M1-H", "history", hist), ("M2-H", "history", hist)):
            p = pick(mod, lab)
            d = pd.DataFrame({"ed": ed_main[m], "y": y[m], "p": p[m]}).groupby("ed").agg(
                n=("y", "size"), observed=("y", "sum"), expected=("p", "sum"))
            d["observed_expected"] = d["observed"] / d["expected"]
            d["temp_c"] = temp.loc[d.index].to_numpy()
            d["outside_training_range"] = (d["temp_c"] < T_TRAIN[0]) | (d["temp_c"] > T_TRAIN[1])
            name = mod.replace("raw", "") + (" (raw)" if mod == "M2raw" else (" (Platt)" if mod in ("M2", "M2-H") else ""))
            rows.append(d.reset_index(names="edition").assign(model=name, label=lab, population=pop))
            for subset, dd in (("all editions", d), ("without editions outside the range", d[~d.outside_training_range])):
                r = spearmanr(dd["temp_c"], dd["observed_expected"])
                rho.append(dict(model=name, label=lab, population=pop, editions=subset, n_editions=len(dd),
                                spearman_rho=float(r[0]), p_value=float(r[1])))
    pd.concat(rows, ignore_index=True).drop(columns=["observed"]).to_csv(out / "test_h4a_editions.csv", index=False)
    pd.DataFrame(rho).to_csv(out / "test_h4a_spearman.csv", index=False)

    # 6. H5 -------------------------------------------------------------------------------------------
    rows = []
    for cell in cells:
        y = main[cell].to_numpy("float64")
        m = ~np.isnan(y)
        mr = metric_row(y[m].astype(int), P[f"H5|{cell}"][m])
        rows.append(dict(label=cell, **mr, pr_auc_over_prevalence=mr["pr_auc"] / mr["prevalence"]))
    pd.DataFrame(rows).to_csv(out / "test_h5.csv", index=False)

    # 7. M3 -------------------------------------------------------------------------------------------
    s = main["severity"].to_numpy("float64")
    rows = [dict(tau=t, n=int(len(s)), pinball=EV.pinball(s, q[:, j], t), coverage=float(np.mean(s <= q[:, j])))
            for j, t in enumerate(TAUS)]
    pd.DataFrame(rows).assign(crossing_share=float(np.mean(np.any(np.diff(q, axis=1) < 0, axis=1)))).to_csv(
        out / "test_m3_quantiles.csv", index=False)
    rows = []
    for sv in S_GRID:
        pex = TE.exceedance(q, TAUS, sv)
        ob = (s > sv).astype(float)
        rows.append(VA.calibration_bins(ob, pex).assign(s=sv, level="decile"))
        rows.append(pd.DataFrame([dict(bin=-1, n=len(s), mean_predicted=float(pex.mean()),
                                       observed_rate=float(ob.mean()), s=sv, level="overall")]))
    pd.concat(rows, ignore_index=True).to_csv(out / "test_m3_exceedance.csv", index=False)

    # 8. B2 self-diagnosis ----------------------------------------------------------------------------
    rows = []
    for lab in PRIMARY:
        rows.append(TE.drift_band_table(P["B2"], main[lab].to_numpy("float64")).assign(label=lab))
    pd.concat(rows, ignore_index=True).to_csv(out / "test_b2_drift_bands.csv", index=False)

    # 9. decision curves ------------------------------------------------------------------------------
    rows = []
    for lab in PRIMARY:
        y = main[lab].to_numpy("float64")
        for mod, pop, m in (("B1", "all", allm), ("M1", "all", allm), ("M2", "all", allm),
                            ("M1", "history", hist), ("M1-H", "history", hist), ("M2-H", "history", hist)):
            rows.append(TE.net_benefit(y[m], pick(mod, lab)[m], DC_GRID[lab]).assign(model=mod, label=lab, population=pop))
    pd.concat(rows, ignore_index=True).to_csv(out / "test_decision_curves.csv", index=False)
    log.info("exploratory core tables written")

    # 10. external validation --------------------------------------------------------------------------
    X = load_test_frame("external", cfg=cfg)
    hot_x = ((X["temp_c"] < T_TRAIN[0]) | (X["temp_c"] > T_TRAIN[1])).to_numpy()
    ed_x = (X["race_id"].astype(str) + " " + X["year"].astype(str)).to_numpy()
    rows, per_ed, PX = [], [], {}
    for lab in PRIMARY:
        y = X[lab].to_numpy("float64").astype(int)
        pm1 = S.m1(f"ext_m1_{lab}", X, feats(f"ext_m1__{lab}"))
        pm2 = S.lgb(f"ext_m2_{lab}", X, feats(f"ext_m2__{lab}"))
        PX[f"EXT_M1|{lab}"], PX[f"EXT_M2|{lab}"] = pm1, pm2
        for name, p in (("M1 no age/race", pm1), ("M2 no age/race", pm2)):
            for pop, m in (("external, 18 editions", np.ones(len(X), bool)),
                           ("external, without Singapore 2025 and Stockholm 2024", ~hot_x),
                           *[(f"external, {e}", ed_x == e) for e in sorted(set(ed_x[hot_x]))]):
                rows.append(dict(model=name, label=lab, population=pop, n_editions=int(len(set(ed_x[m]))),
                                 **metric_row(y[m], p[m])))
            core = "M1 no age/race (external)" if name.startswith("M1") else "M2 no age/race (external)"
            r = mt[(mt.model == core) & (mt.label == lab) & (mt.population == "all")].iloc[0]
            rows.append(dict(model=name, label=lab, population="core main test", n_editions=len(editions),
                             **{k: r[k] for k in ("n", "positives", "prevalence", "pr_auc", "roc_auc", "brier",
                                                  "log_loss", "calibration_slope", "calibration_intercept",
                                                  "observed_expected")}))
            for e in sorted(set(ed_x)):
                m = ed_x == e
                per_ed.append(dict(model=name, label=lab, edition=e, temp_c=float(X.loc[m, "temp_c"].iloc[0]),
                                   outside_training_range=bool(hot_x[m][0]), **metric_row(y[m], p[m])))
    pd.DataFrame(rows).to_csv(out / "test_external.csv", index=False)
    pd.DataFrame(per_ed).to_csv(out / "test_external_by_edition.csv", index=False)
    pd.concat([X[KEYS].reset_index(drop=True), pd.DataFrame(PX)], axis=1).to_parquet(
        pred_dir / "test_external.parquet", index=False)
    del X
    log.info("external validation written")

    # 11. interpretation -------------------------------------------------------------------------------
    import joblib
    import lightgbm as lgb
    idx = np.sort(np.random.default_rng(cfg["seed"]).choice(len(main), SHAP_N, replace=False))
    smp = main.iloc[idx].reset_index(drop=True)
    blocks, ames, agree, signs, feat_imp = [], [], [], [], []
    for lab in PRIMARY:
        f2 = feats(f"m2__{lab}__final")
        b = lgb.Booster(model_file=str(S.models / f"m2_{lab}.txt"))
        Xs, _ = LD.lgb_matrix(smp, f2)
        sh = TE.shap_by_feature(b.predict(Xs, pred_contrib=True, num_threads=cfg["compute"]["num_threads"]), f2)
        f1 = feats(f"m1__{lab}__final")
        pipe = joblib.load(S.models / f"m1_{lab}.joblib")
        c1 = TE.m1_contributions(pipe, LD.m1_input(smp, f1))
        b1, b2 = TE.block_importance(c1), TE.block_importance(sh)
        for model, bb in (("M1", b1), ("M2", b2)):
            blocks.append(pd.DataFrame({"block": bb.index, "mean_abs_contribution": bb.values,
                                        "rank": bb.rank(ascending=False).astype(int).values}).assign(model=model, label=lab))
        feat_imp.append(pd.DataFrame({"feature": f2, "mean_abs_shap": sh.abs().mean().values}).assign(model="M2", label=lab))
        feat_imp.append(pd.DataFrame({"feature": c1.columns, "mean_abs_shap": c1.abs().mean().values}).assign(model="M1", label=lab))
        a = TE.m1_ame(pipe, smp[f1], f1)
        ames.append(a.assign(label=lab))
        g = TE.agreement(b1, b2, a, sh, smp)
        signs.append(g.pop("signs").assign(label=lab))
        agree.append(dict(label=lab, **g))
    pd.concat(blocks, ignore_index=True).to_csv(out / "test_interpretation_blocks.csv", index=False)
    pd.concat(feat_imp, ignore_index=True).to_csv(out / "test_interpretation_features.csv", index=False)
    pd.concat(ames, ignore_index=True).to_csv(out / "test_m1_marginal_effects.csv", index=False)
    pd.concat(signs, ignore_index=True).to_csv(out / "test_interpretation_signs.csv", index=False)
    pd.DataFrame(agree).to_csv(out / "test_interpretation_agreement.csv", index=False)
    log.info("interpretation written")

    # 12. H7: V2-V4 on test editions (F6 code and rules, D32k) -----------------------------------------
    h7 = h7_tables(cfg)
    for name, t in h7.items():
        t.to_csv(out / f"{name}.csv", index=False)
    log.info("H7 written")
    return dict(confirmatory=conf)


def h7_tables(cfg: dict) -> dict[str, pd.DataFrame]:
    import pyarrow.parquet as pq
    labels = load_labels()
    path = project_path("data", "labels", "labels_core.parquet")
    cols = [c for c in pq.read_schema(path).names if c != "period"]
    lab = G.load_labelled_rows(["test"], cols)
    base = G.load_base_rows("core", [*KEYS, "person_id", "link_main", "temp_c", "race_date"], include_test=True)
    t = lab.merge(base.drop(columns="year"), on=KEYS, how="left", validate="one_to_one")
    delta, gamma = labels["wall_v2"]["delta"], labels["wall_v2"]["gamma"]
    d = t[[c for c in t.columns if c.startswith("D_")]]
    v2 = L.wall_v2(d, delta, gamma, labels)
    t["wall_v2"], t["onset_v2"] = v2["wall_v2"], v2["onset_v2"]
    t["onset_felt30"] = F6.felt30_onset(t, labels)
    races = set(t["race"].astype(str))
    hilly = [(r, s) for r, s in F6.HILLY_SEGMENTS if r in races]
    flat = [r for r in F6.FLAT_RACES if r in races]
    out = {"test_h7_v2_course": F6.v2_course(t, hilly, flat),
           "test_h7_v2_exceedance": F6.v2_exceedance(t, delta, labels, hilly, flat)}
    v3 = F6.v3_heat(t[t["temp_c"].notna()].reset_index(drop=True))
    out["test_h7_v3_heat_bands"] = v3["f6_v3_heat_bands_train"]
    out["test_h7_v3_heat_edition_rho"] = v3["f6_v3_heat_edition_rho_train"]
    out["test_h7_v4_repeatability"] = F6.v4_repeatability(t)
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cfg = load_run()
    out = project_path("outputs", "tables")
    pred_dir = project_path("data", "predictions")
    if "--out" in argv:
        out = project_path(argv[argv.index("--out") + 1], "tables")
        pred_dir = project_path(argv[argv.index("--out") + 1], "predictions")
    out.mkdir(parents=True, exist_ok=True)
    rd = RC.run_dir(cfg)
    log = RC.setup_logging(rd / "evaluate_test.log")
    # rule 1: tag and manifest, before any test row is read
    if not G.tag_exists():
        log.error("tag %s missing: stop", G.FROZEN_TAG)
        return 3
    ok, why = G.manifest_ok(project_path("models", "manifest.json"))
    if not ok:
        log.error("manifest check failed (%s): stop", why)
        return 3
    from threadpoolctl import threadpool_limits
    threadpool_limits(cfg["compute"]["num_threads"])
    if cfg["compute"]["low_priority"]:
        RC.set_low_priority()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (rd / f"env_test_{stamp}.json").write_text(json.dumps(
        {**RC.environment(), "run_config": cfg, "out": str(out)}, indent=1), encoding="utf-8")
    t0 = time.perf_counter()
    log.info("evaluate_test start -> %s", out)
    with RC.keep_awake(cfg["compute"]["keep_awake"]):
        run(cfg, out, pred_dir, log)
    log.info("evaluate_test finished in %.0f s", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
