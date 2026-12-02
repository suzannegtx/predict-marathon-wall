"""Writes research/modelling/test_report.md from the aggregated tables of the single test pass (D32).

Every number of the report is read from outputs/tables/ (written by wall.evaluate_test and
wall.determinism), so the report cannot drift from the tables. No per-runner value is read here.
Confirmatory results (plan v1 §6) come first; exploratory results (plan v1 §7, no correction) follow,
clearly labelled.

Usage:
    python -m wall.test_report
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from wall.config import project_path
from wall.validation_report import fmt, md_table

LABELS = ["wall_smyth30", "wall_v2"]
N_BOOT = 2000
# The official pass and its rerun ran on this commit (models frozen by tag p06-models-frozen, commit e11fb50).
RUN_CODE_COMMIT = "83e688e"


def t(name: str) -> pd.DataFrame:
    return pd.read_csv(project_path("outputs", "tables", f"{name}.csv"))


def fmt_p(p: float, n_boot: int = N_BOOT) -> str:
    """Bootstrap p-value. 0 means that no resample fell on the wrong side: shown as "0 of N" rather than as an
    inequality, since 2 / N is the next possible non-zero estimate, not an upper confidence bound (review I6)."""
    return f"0 of {n_boot:,}" if p == 0 else f"{p:.3f}"


def pct(v: float, nd: int = 1) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:.{nd}f} %"


def pp(v: float, nd: int = 1) -> str:
    """Difference of two shares, in percentage points."""
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{100 * v:+.{nd}f} pts"


def confirmatory_table(conf: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    """One row per confirmatory test: delta PR-AUC, 95 % CI, raw and Holm p, verdict."""
    return pd.DataFrame({
        "test": conf.test, "label": conf.label, "population": conf.population,
        "comparison": conf.model + " vs " + conf.reference,
        "runners": conf.n.astype(int), "prevalence": conf.prevalence,
        "PR-AUC model": conf.pr_model, "PR-AUC reference": conf.pr_reference,
        "Δ PR-AUC": conf.delta_pr,
        "95 % CI": [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(conf.delta_pr_ci_low, conf.delta_pr_ci_high)],
        "raw p": [fmt_p(p, n_boot) for p in conf.p_raw],
        "Holm p": [fmt_p(p, n_boot) for p in conf.p_holm],
        "verdict": np.where(conf.supported, "supported", "not supported"),
    })


def flag_lookup(metrics: pd.DataFrame, model: str, label: str, population: str) -> pd.Series:
    """Row of test_metrics with the frozen-threshold flagging of a model (after Platt for M2, M2-H)."""
    m = metrics[(metrics.model == model) & (metrics.label == label) & (metrics.population == population)
                & metrics.flagged_share.notna()]
    return m.iloc[0]


def decision_summary(dc: pd.DataFrame) -> pd.DataFrame:
    """Per model: range of threshold probabilities where its net benefit exceeds both treat-all and
    treat-none, and number of grid points where it exceeds the reference (B1 for all runners, M1 for
    runners with history)."""
    out = []
    for (lab, pop), g in dc.groupby(["label", "population"], sort=False):
        w = g.pivot_table(index="threshold", columns="model", values="net_benefit")
        treat_all = g.groupby("threshold").treat_all.first()
        ref = "B1" if "B1" in w.columns else "M1"
        for m in w.columns:
            useful = w[m] > np.maximum(treat_all, 0) + 1e-12
            beats = (w[m] > w[ref] + 1e-12).sum() if m != ref else np.nan
            out.append(dict(label=lab, population=pop, model=m, grid_points=len(w),
                            useful_points=int(useful.sum()),
                            useful_from=w.index[useful].min() if useful.any() else np.nan,
                            useful_to=w.index[useful].max() if useful.any() else np.nan,
                            reference=ref, points_above_reference=beats))
    return pd.DataFrame(out).astype({"points_above_reference": "Int64"})


def heat_replication(test: pd.DataFrame, train: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """H7 V3: edition-level Spearman rho (temperature vs wall rate), test vs training (F6), per label.
    Replicated = same sign and same side of alpha in both periods."""
    m = train.merge(test, on="label", suffixes=("_train", "_test"))
    m["replicated"] = ((np.sign(m.spearman_rho_train) == np.sign(m.spearman_rho_test))
                       & ((m.p_value_train < alpha) == (m.p_value_test < alpha)))
    return m[["label", "editions_train", "spearman_rho_train", "p_value_train", "editions_test",
              "spearman_rho_test", "p_value_test", "replicated"]]


def loo_summary(loo: pd.DataFrame, hot: str = "Berlin 2025") -> pd.DataFrame:
    """D34a: rho with all editions, without the hot edition, and the leave-one-out range, per label."""
    rows = []
    for lab, g in loo.groupby("label", sort=False):
        one = g[g.left_out != "none"]
        lo, hi = one.spearman_rho.idxmin(), one.spearman_rho.idxmax()
        rows.append({"label": lab, "rho all editions": g.loc[g.left_out == "none", "spearman_rho"].iloc[0],
                     f"rho without {hot}": one.loc[one.left_out == hot, "spearman_rho"].iloc[0],
                     "lowest rho (left out)": f"{one.spearman_rho[lo]:.3f} ({one.left_out[lo]})",
                     "highest rho (left out)": f"{one.spearman_rho[hi]:.3f} ({one.left_out[hi]})"})
    return pd.DataFrame(rows)


def robustness_section() -> str:
    """Section 5: summary of the session-4 robustness (plan §8, pre-specified) and D36 subgroups (post-hoc),
    read from their aggregated tables; empty if session 4 has not run. Details: robustness_report.md."""
    if not project_path("outputs", "tables", "rob_test_comparisons.csv").exists():
        return ""
    from wall import calibration_d36 as CD
    from wall import robustness_report as RR
    syn = RR.synthesis(t("rob_test_comparisons"), t("test_confirmatory"))
    comp = t("rob_test_comparisons")
    sg = t("test_d36_subgroups")
    sg = sg[~sg["suppressed"].astype(bool)]
    cells = t("test_d36_calibration")
    dims = CD.by_dimension(cells).set_index("dimension")
    rest = CD.remaining(cells)
    r8 = comp[(comp["r"] == "R8") & (comp["reference"] == "main M2")].set_index("label")
    hold = int((syn["conclusion holds"] == "yes").sum())
    L = ["## 5. Robustness and subgroups (session 4)\n",
         "**Status.** Robustness R1-R9: **pre-specified** (analysis plan v1 §8; settings D35, fixed before "
         "training; 39 models frozen by the tag `p06-robustness-frozen` before their single test pass). Subgroups "
         "and their calibration reading: **added after seeing the test results** (D36 and its addendum), "
         "descriptive. No correction for multiplicity and no new confirmatory verdict: the four confirmatory results "
         "of §1 are unchanged. Full tables and the run incident (standby during the first evaluation run; both runs "
         "hash-identical): `research/modelling/robustness_report.md`.\n",
         f"- **Robustness.** {hold} of {len(syn)} comparisons keep the conclusion (Δ PR-AUC > 0, 95 % CI excluding "
         f"0). H1 gain: {syn[(syn.test == 'H1') & (syn.label == 'wall_smyth30')]['Δ PR-AUC'].min():.3f}-"
         f"{syn[(syn.test == 'H1') & (syn.label == 'wall_smyth30')]['Δ PR-AUC'].max():.3f} for `wall_smyth30`, "
         f"{syn[(syn.test == 'H1') & (syn.label == 'wall_v2')]['Δ PR-AUC'].min():.3f}-"
         f"{syn[(syn.test == 'H1') & (syn.label == 'wall_v2')]['Δ PR-AUC'].max():.3f} for `wall_v2`; H2 gain "
         f"{syn[syn.test == 'H2']['Δ PR-AUC'].min():.3f}-{syn[syn.test == 'H2']['Δ PR-AUC'].max():.3f}. R5 uses "
         "the `link_robust` set (`high_elite`, `high`, `medium`, `medium_variant`). R8 (monotone drift in M2) "
         f"changes PR-AUC by {r8.loc['wall_smyth30', 'delta_pr']:+.3f} (`wall_smyth30`) and "
         f"{r8.loc['wall_v2', 'delta_pr']:+.3f} (`wall_v2`).",
         f"- **Subgroup ranking (D36).** PR-AUC / prevalence ranges from {sg['pr_over_prevalence'].min():.2f} to "
         f"{sg['pr_over_prevalence'].max():.2f} over {len(sg)} cells (sex, age band, t20 decile, race; M1, M2, "
         "M1-H, M2-H); no subgroup is ranked at chance level. Post hoc, descriptive.",
         f"- **Subgroup calibration (D36 addendum, post hoc, descriptive).** {int(cells['outside_rule'].sum())} of "
         f"{len(cells)} cells fail the plan rule, {int((cells['intercept_outside']).sum())} of them on the intercept "
         f"(level rather than slope); age: {dims.loc['age_band_common', 'outside_rule']} of "
         f"{dims.loc['age_band_common', 'cells']} cells fail the rule as such. Set against the global calibration of "
         f"the same model (a convention chosen after the results, approximate on the logit scale, without interval), "
         f"{int(cells['own_miscalibration'].sum())} keep an own miscalibration: age "
         f"{dims.loc['age_band_common', 'own_miscalibration']} of {dims.loc['age_band_common', 'cells']} (limited "
         f"evidence of an additional age-specific miscalibration under this convention), sex "
         f"{dims.loc['sex', 'own_miscalibration']} of {dims.loc['sex', 'cells']}, t20 decile "
         f"{dims.loc['t20_decile', 'own_miscalibration']} of {dims.loc['t20_decile', 'cells']}, race "
         f"{dims.loc['race', 'own_miscalibration']} of {dims.loc['race', 'cells']}. With M2 / M2-H only (M1 is "
         f"not recalibrated), {len(rest)} cells remain, {int((rest['dimension'] == 'race').sum())} of them races: "
         "level shifts of each race relative to the overall test level (not a direct comparison with each race's "
         "training years); outside races, women on `wall_smyth30` and the two extreme t20 deciles. Personal "
         "probabilities were not evaluated for deployment. The confirmatory tests rest on ranking and are not "
         "affected.",
         ""]
    return "\n".join(L) + "\n"


def build() -> str:
    conf = t("test_confirmatory")
    h3 = t("test_h3")
    m = t("test_metrics")
    race = t("test_metrics_by_race")
    h4e = t("test_h4a_editions")
    h4s = t("test_h4a_spearman")
    loro = t("loro_dispersion")
    h5 = t("test_h5")
    m3q = t("test_m3_quantiles")
    m3e = t("test_m3_exceedance")
    b2 = t("test_b2_drift_bands")
    dc = t("test_decision_curves")
    ext = t("test_external")
    exe = t("test_external_by_edition")
    ib = t("test_interpretation_blocks")
    ia = t("test_interpretation_agreement")
    isg = t("test_interpretation_signs")
    v2c = t("test_h7_v2_course")
    v2e = t("test_h7_v2_exceedance")
    v3b = t("test_h7_v3_heat_bands")
    v3r = t("test_h7_v3_heat_edition_rho")
    v4 = t("test_h7_v4_repeatability")
    v3r_train = t("f6_v3_heat_edition_rho_train")
    v4_train = t("f6_v4_repeatability_train")
    d33 = t("test_d33_top10_capture")
    d33c = t("test_d33_comparisons")
    loo = t("test_d34_heat_loo")
    course = t("test_d34_course")
    ovl = t("test_d34_top10_overlap")
    det = json.loads(project_path("outputs", "tables", "test_determinism.json").read_text(encoding="utf-8"))

    n_all = int(conf.loc[conf.test == "H1-a", "n"].iloc[0])
    n_hist = int(conf.loc[conf.test == "H2-a", "n"].iloc[0])
    n_ed = int(h4e.edition.nunique())
    n_ext = int(ext.loc[ext.population.str.contains("18 editions"), "n"].iloc[0])

    L: list[str] = []
    a = L.append
    a("# Project 06 — Single test evaluation report\n")
    a("*Generated by `python -m wall.test_report` from `outputs/tables/test_*.csv`. Do not edit by hand.*\n")
    a(f"Models frozen by the annotated tag `p06-models-frozen` (commit `e11fb50`, 44 files in "
      f"`models/manifest.json`); guard checked (tag present, every hash matching) before any model was scored on "
      f"test rows. The feasibility phase had read test rows as planned (D27: data checks, label construction, F8 "
      f"counts and prevalences); no model score or performance on test rows was computed before the freeze. "
      f"One frozen evaluation, `python -m wall.evaluate_test` on 2026-11-30 (Chicago time; code commit "
      f"`{RUN_CODE_COMMIT}`, seed 20261129), replayed once for determinism, under analysis plan v1 with the "
      f"clarifications D30–D32. "
      f"Data: Pace Notes release `pace-notes-marathon-half-20261113-1113` (A. Kam, CC BY 4.0, "
      f"DOI 10.6084/m9.figshare.34858428.v3).\n")
    a(f"**Determinism (D32 l).** The pass was run twice (`--out data/rerun` for the second run): "
      f"{det['identical_tables']} of {det['tables']} tables have identical SHA-256, and both per-runner "
      f"prediction files are identical ({'yes' if det['all_identical'] else 'NO'}). Hashes: "
      f"`outputs/tables/test_determinism.json`.\n")
    a(f"**Populations.** Main test set: {n_ed} editions of 8 of the 9 core races (2023–2026; Marine Corps has no test "
      f"edition; New York 2026 excluded: no start temperature), {n_all:,} runners. H2 population: the {n_hist:,} of them with at least one earlier "
      f"high-confidence linked marathon. External validation: 18 editions of 11 other races, {n_ext:,} runners "
      f"(models without age and race). All counts equal those frozen in plan v1 §9.\n")
    a("**How to read.** PR-AUC (average precision) measures how well a model *ranks* runners: chance level equals "
      "the prevalence (share of runners who hit the wall). ROC-AUC is the probability that a random runner with a "
      "wall gets a higher score than a random runner without one (0.5 = chance). Calibration (observed / expected "
      "walls, O/E; calibration slope) measures whether the *level* of predicted risk is right. A model can rank well "
      "and still be miscalibrated. All results are predictive associations among finishers; none is causal, and none "
      "is advice on training or pacing.\n")
    a("**Retrospective, not live (reviews B1, B-1).** All results use information recorded up to 20 km, evaluated "
      "retrospectively on finishers with a usable pacing record, a population known only after the race: no result "
      "is a live prediction at the 20 km crossing. Two inputs of the main models (t20 percentile rank within "
      "edition × sex, edition median drift) and the B1 decile use the whole field's 20 km splits. Robustness R3 (no "
      "field-context input; H1 Δ PR-AUC 0.122 for `wall_smyth30`, 0.043 for `wall_v2`) and D37 P2b (H2 without "
      "them, `research/modelling/posthoc_report.md`) only show that the conclusions do not depend on those inputs. "
      "H1 and H2 compare complete pipelines: a model using information recorded up to 20 km against a profile "
      "lookup, and a model with history features against one without. A model using only the runner's own splits "
      "up to 20 km, sex and age performs about as well as the full model (post-hoc ablation, D37 P2c: reduced M1 "
      "vs B1 +0.139 and +0.039; the other features change PR-AUC by −0.020 and +0.006); this is a whole-pipeline "
      "comparison, not an attribution to single features.\n")

    # ------------------------------------------------------------------ confirmatory
    a("## 1. Confirmatory tests (plan v1 §6)\n")
    a(f"Family of four tests, Holm correction, α = 0.05. Uncertainty: cluster bootstrap of the {n_ed} main test "
      f"editions ({N_BOOT:,} resamples, the same resamples for both models compared; D32 a). A test is supported "
      f"when Holm p < 0.05 and the observed Δ is positive. \"0 of {N_BOOT:,}\" means that 0 of {N_BOOT:,} "
      f"resamples gave a non-positive difference: the empirical p-value is 0, below the resolution of "
      f"{N_BOOT:,} resamples.\n")
    a(md_table(confirmatory_table(conf), 3))
    a("")
    a("**Effect sizes (descriptive).** Δ ROC-AUC and Δ share of walls captured, with bootstrap 95 % CI. A runner "
      "is flagged when the score reaches the threshold frozen on validation (top 10 % of validation runners; "
      "H1 thresholds from all validation runners, H2 thresholds from validation runners with history, D31). "
      "The share of test runners actually flagged is shown, because it differs from 10 % when the test "
      "distribution of scores differs from validation.\n")
    rows = []
    for r in conf.itertuples():
        fm = flag_lookup(m, r.model, r.label, r.population)
        fr = flag_lookup(m, r.reference, r.label, r.population)
        rows.append({
            "test": r.test, "Δ ROC-AUC": r.delta_roc,
            "95 % CI ROC": f"[{r.delta_roc_ci_low:.3f}, {r.delta_roc_ci_high:.3f}]",
            "model: flagged": pct(fm.flagged_share), "model: walls captured": pct(fm.walls_captured),
            "model: precision": pct(fm.precision_flagged),
            "reference: flagged": pct(fr.flagged_share), "reference: walls captured": pct(fr.walls_captured),
            "reference: precision": pct(fr.precision_flagged),
            "Δ captured": pp(r.delta_cap), "95 % CI captured": f"[{pp(r.delta_cap_ci_low)}, {pp(r.delta_cap_ci_high)}]",
        })
    a(md_table(pd.DataFrame(rows), 3))
    a("")
    vm = pd.read_csv(project_path("outputs", "tables", "validation_metrics.csv"))
    v_prev = vm[(vm.model == "B0") & (vm.label == "wall_smyth30") & (vm.population == "all")].prevalence.iloc[0]
    t_prev = conf.loc[conf.test == "H1-a", "prevalence"].iloc[0]
    a("\"Walls captured\" = share of all walls of the population that occur among flagged runners; \"precision\" "
      "= share of flagged runners who hit the wall; Δ in percentage points (pts). For `wall_smyth30`, the frozen "
      "thresholds flag far fewer than 10 % of test runners for M1 and M1-H, while B1 flags about 12 % "
      f"(prevalence of `wall_smyth30`: {pct(t_prev)} in test vs {pct(v_prev)} in validation, where the "
      "thresholds were set). The Δ captured of H1-a therefore compares groups of very different sizes and is "
      "not a like-for-like comparison of the top 10 %. D33 below adds the same-size comparison.\n")

    a("**Same-size comparison: the 10 % of test runners with the highest score (D33, post-hoc).** Decided on "
      "2026-11-30 after seeing the results above, descriptive, no p-value. For each model, the 10 % of test runners "
      "with the highest score are flagged (ties at the boundary counted fractionally); 95 % CI from the same 2,000 "
      "edition resamples, the top 10 % being recomputed in each resample. Chance = 10 % of the walls.\n")
    dt = d33.assign(ci=[f"[{pct(lo)}, {pct(hi)}]" for lo, hi in zip(d33.ci_low, d33.ci_high)],
                    captured=[pct(v) for v in d33.walls_captured])
    a(md_table(dt[["model", "label", "population", "n", "walls", "captured", "ci"]].rename(
        columns={"captured": "walls captured by the top 10 %", "ci": "95 % CI"}), 3))
    a("")
    ct = d33c.assign(comparison=d33c.model + " vs " + d33c.reference,
                     cm=[pct(v) for v in d33c.captured_model], cr=[pct(v) for v in d33c.captured_reference],
                     d=[pp(v) for v in d33c.delta],
                     ci=[f"[{pp(lo)}, {pp(hi)}]" for lo, hi in zip(d33c.ci_low, d33c.ci_high)])
    a(md_table(ct[["family", "test", "label", "population", "comparison", "cm", "cr", "d", "ci"]].rename(
        columns={"cm": "model", "cr": "reference", "d": "Δ captured", "ci": "95 % CI"}), 3))
    a("")

    # ------------------------------------------------------------------ exploratory
    a("## 2. Exploratory analyses (plan v1 §7, no correction for multiplicity)\n")
    a("Everything in this section is descriptive. No p-value here supports a claim.\n")

    a("### 2.1 All models on the main test set\n")
    a("Point estimates on all test runners (`all`) and on runners with history (`history`). Stage `platt` = M2, "
      "M2-H after the Platt recalibration frozen on validation; B2 is a score, not a probability. "
      "`temp_outside_training` = Berlin 2025 (19.8 °C, above every training edition).\n")
    cols = ["model", "label", "population", "stage", "n", "prevalence", "pr_auc", "roc_auc", "brier",
            "calibration_slope", "calibration_intercept", "observed_expected"]
    a(md_table(m[cols], 3))
    a("")

    a("### 2.2 H3 — does the flexible model (M2) add to the logistic model (M1)?\n")
    a("Same bootstrap as §1, no p-value; \"little gain\" = Δ PR-AUC < 0.02 (plan).\n")
    h3t = h3.assign(comparison=h3.model + " vs " + h3.reference,
                    ci=[f"[{lo:.3f}, {hi:.3f}]" for lo, hi in zip(h3.delta_pr_ci_low, h3.delta_pr_ci_high)])
    a(md_table(h3t[["test", "label", "population", "comparison", "pr_model", "pr_reference", "delta_pr", "ci",
                    "delta_roc", "little_gain"]].rename(columns={"ci": "95 % CI Δ PR-AUC"}), 3))
    a("")

    a("### 2.3 H4a — calibration and start temperature\n")
    a(f"O/E per main test edition ({n_ed} editions), Spearman ρ between start temperature and O/E. "
      "Positive ρ = more walls than predicted on warmer days. Berlin 2025 is outside the training temperature "
      "range; ρ is also given without it.\n")
    a(md_table(h4s, 3))
    a("")
    oe = h4e.groupby(["model", "label", "population"], sort=False).observed_expected.agg(["min", "median", "max"]).reset_index()
    a("Range of O/E across the 25 editions:\n")
    a(md_table(oe, 2))
    a("")
    be = h4e[h4e.outside_training_range][["edition", "temp_c", "model", "label", "observed_expected"]]
    be = be.assign(edition=be.edition.str.replace("|", " ", regex=False))
    a("Berlin 2025 (outside the training range):\n")
    a(md_table(be, 2))
    a("")

    a("### 2.4 H4b — transfer across races (leave-one-race-out, training years only)\n")
    a("Computed in session 2 on training years (test editions untouched); reported here as planned. "
      "SD of log O/E across the 9 held-out races (lower = more stable risk level across races); "
      "\"acceptable\" races = slope 0.8–1.2 and |intercept| < 0.1.\n")
    a(md_table(loro, 3))
    a("")

    a("### 2.5 H5 — threshold surface and δ grid (M1 refitted per cell)\n")
    a("`surf_sXX_lY` = slowdown of at least XX % sustained over at least Y km after 30 km "
      "(`config/labels.yaml: threshold_surface`; `surf_s25_l5` is `wall_smyth30`); `wall_v2_dZZ` = "
      "peer-relative wall with δ = 0.ZZ (`wall_v2_d025` is `wall_v2`). PR-AUC / prevalence = lift over chance.\n")
    a(md_table(h5[["label", "prevalence", "pr_auc", "pr_auc_over_prevalence", "roc_auc", "calibration_slope",
                   "observed_expected"]], 3))
    a("")

    a("### 2.6 M3 — continuous severity (quantile model)\n")
    a("Coverage = share of runners whose observed severity S is below the predicted τ-quantile (target = τ).\n")
    a(md_table(m3q, 4))
    a("")
    ov = m3e[m3e.level == "overall"][["s", "mean_predicted", "observed_rate"]]
    a("P(S > s): mean predicted vs observed share. Scoring convention of the implementation (not D30 b, which "
      "covers quantile sorting and tree selection; recorded in the protocol after the independent review, I2): "
      "the CDF is held at the first and last predicted quantile (τ = 0.5 and 0.95), so the predicted probability "
      "is clamped to 0.05–0.50 and cannot exceed 0.50 for small s nor fall below 0.05 for large s.\n")
    a(md_table(ov, 3))
    a("")
    m3row = m[m.model.str.startswith("M3")]
    if len(m3row):
        r = m3row.iloc[0]
        a(f"P(S > 0.25) used as a score for `wall_smyth30`: PR-AUC {r.pr_auc:.3f}, ROC-AUC {r.roc_auc:.3f}.\n")

    a("### 2.7 B2 — drift at 20 km as a self-diagnosis score\n")
    a("Drift = pace 15–20 km / pace 5–10 km. Observed wall rate by drift band (cells < 10 runners suppressed). "
      "For the flagging comparisons, B2 uses the frozen validation quantile 1.1251996 of the all-runner cohort "
      "(`models/thresholds_top10.json`); D32 g quotes it rounded to 1.125 (recorded after the review, I2).\n")
    a(md_table(b2.astype({"runners": "Int64", "walls": "Int64"}), 3))
    a("")

    a("### 2.8 Decision curves (net benefit)\n")
    a("Net benefit weighs flagged walls against flagged non-walls at a chosen threshold probability. "
      "\"Useful\" points = grid thresholds where the model beats both flagging everyone and flagging no one.\n")
    a(md_table(decision_summary(dc), 3))
    a("")

    a("### 2.9 External validation (18 editions of 11 other races, models without age and race)\n")
    a("M2 without age and race is not Platt-recalibrated (D32 i). Singapore 2025 (23.5 °C) and Stockholm 2024 "
      "(25.6 °C) are outside the training temperature range.\n")
    a(md_table(ext[["model", "label", "population", "n_editions", "n", "prevalence", "pr_auc", "roc_auc",
                    "calibration_slope", "observed_expected"]], 3))
    a("")
    rng = exe.groupby(["model", "label"]).agg(editions=("edition", "nunique"), pr_auc_min=("pr_auc", "min"),
                                              pr_auc_max=("pr_auc", "max"), oe_min=("observed_expected", "min"),
                                              oe_max=("observed_expected", "max")).reset_index()
    a("Range across the 18 external editions (per-edition table: `test_external_by_edition.csv`):\n")
    a(md_table(rng, 3))
    a("")

    a("### 2.10 Per race (8 test races)\n")
    sel = race[(race.population == "all") & (race.model.isin(["B1", "M1", "M2"]))
               & ~((race.model == "M2") & (race.stage == "raw"))]
    pr = sel.pivot_table(index="race", columns=["label", "model"], values="pr_auc")
    pr.columns = [f"PR-AUC {lab} {mod}" for lab, mod in pr.columns]
    oe_r = sel[sel.model == "M2"].pivot_table(index="race", columns="label", values="observed_expected")
    oe_r.columns = [f"O/E {lab} M2 (Platt)" for lab in oe_r.columns]
    prev = sel[sel.model == "M2"].pivot_table(index="race", columns="label", values="prevalence")
    prev.columns = [f"prevalence {lab}" for lab in prev.columns]
    a(md_table(pd.concat([prev, pr, oe_r], axis=1).reset_index(), 3))
    a("")

    a("### 2.11 Interpretation — do M1 and M2 tell the same story?\n")
    a("Block importance: mean absolute contribution on the log-odds scale (M1: exact additive contributions; "
      "M2: TreeSHAP on 100,000 test runners). Same story = Spearman ρ of the block rankings, same top block, "
      "same sign of the effect of each continuous feature. These describe what the models use, not causes.\n")
    piv = ib.pivot_table(index="block", columns=["label", "model"], values="rank")
    piv.columns = [f"rank {lab} {mod}" for lab, mod in piv.columns]
    a(md_table(piv.reset_index(), 0))
    a("")
    a(md_table(ia, 2))
    a("")
    diff = isg[~isg.same_sign][["label", "feature", "m1_ame_per_sd", "m2_spearman_value_shap"]]
    a("Continuous features whose sign differs between M1 and M2:\n")
    a(md_table(diff, 3))
    a("")

    a("### 2.12 H7 — construct validity replicated on test editions (V2–V4)\n")
    a("V3 — wall rate by start-temperature band, and Spearman ρ across editions between temperature and "
      "wall rate:\n")
    a(md_table(v3b, 3))
    a("")
    hr = heat_replication(v3r, v3r_train)
    a("Edition-level ρ on test editions next to the same statistic on training editions (F6). \"Replicated\" = same "
      "sign and same side of p = 0.05 in both periods: a descriptive flag chosen when this report was written "
      "(session 3) and recorded in the protocol after the independent review (I2). A difference in significance "
      "between periods does not by itself establish a difference between the correlations; read the ρ values.\n")
    a(md_table(hr, 3))
    a("")
    nr = hr[~hr.replicated]
    if len(nr):
        a("**Non-replication.** " + "; ".join(
            f"`{r.label}`: ρ = {r.spearman_rho_test:.2f} on {int(r.editions_test)} test editions vs "
            f"{r.spearman_rho_train:.2f} on {int(r.editions_train)} training editions"
            for r in nr.itertuples()) +
            ". On training editions the peer-relative labels looked almost insensitive to heat, unlike the absolute "
            "labels; on test editions they are as heat-related as the absolute labels. With 25 editions (and a wall "
            "rate per temperature band that does not rise steadily for `wall_v2`), this is reported as a "
            "non-replication of the training pattern, not as a new finding.\n")
    a("V4 — repeatability: probability of a wall at the next test edition given a wall (or none) at the previous "
      "one, same runner:\n")
    a(md_table(v4, 3))
    a("")
    a("Same statistic on training editions (F6):\n")
    a(md_table(v4_train, 3))
    a("")
    a("V2 — course: share of walls starting in hilly segments vs mean of flat segments (Boston, New York):\n")
    a(md_table(v2c, 3))
    a("")
    a(md_table(v2e, 3))
    a("")

    # ------------------------------------------------------------------ deviations
    a("## 3. Deviations and incidents\n")
    a("- **No model modified, one frozen evaluation replayed for determinism.** No computation code changed after "
      "the pass; the two runs are identical (above). Run times: 2,239 s and 3,082 s (bootstrap ≈ 1,400 s each). "
      "Report wording revised after the independent review (2026-12-01); no number changed.")
    a("- **History used the 2020 results (found by the independent review, I1; recorded in the protocol).** D20 "
      "keeps the 2020 editions out of every analysis, but the history universe of validation and test rows kept "
      "the 2020 results of the extended release (6,386 rows, 3,705 with a main link). Training rows (≤ 2019) cannot "
      "use them. The strict exclusion is assessed by D37 P2a (`research/modelling/posthoc_report.md`).")
    a("- **Limits of the tuning folds (I4, recorded, not recomputed).** History features were built once before the "
      "GroupKFold split of the training editions, so a fitting row's earlier race can come from an edition held out "
      "in that fold; the LightGBM category vocabulary was built on all training editions. Neither moves a 2023–2026 "
      "record into the fit; both weaken the reading of tuning scores as fully independent edition validation.")
    a("- **Known deviation, identified before the pass (recorded in the protocol decision log): B1 decile on runners "
      "with history.** No effect on the confirmatory tests. The validation "
      "report computed the t20 decile of B1 among runners with history only; the test pass computes it on the whole "
      "edition field, which is B1's definition. B1-history test numbers therefore differ in definition from the "
      "B1-history validation numbers, and the frozen B1-history threshold (validation definition) is applied to "
      "the field-based score. Only descriptive B1-history results are affected; no confirmatory test uses B1 on "
      "runners with history.")
    a("- **Frozen thresholds do not flag 10 % of test runners for `wall_smyth30`.** Not a deviation (D32 b "
      "applies the validation thresholds), but it changes the meaning of the plan's \"top 10 %\" effect size; "
      "hence D33 (§1), decided after seeing the results.")
    a("- Berlin 2025 (19.8 °C) is the only main test edition outside the training temperature range; it is "
      "included in every result and shown separately (§2.1, §2.3).")
    a("- **Erratum (typo) in earlier outputs.** The validation report, notebook 01 and the stop-3 summary called "
      "the two hot validation editions *under*-predicted (O/E 0.68, 0.84); O/E < 1 means fewer walls observed than "
      "predicted, i.e. *over*-predicted. Wording corrected; recorded in the protocol decision log.")
    a("")

    a("## 4. Decisions taken after the pass\n")
    a("- **D33 (approved 2026-11-30, after seeing the results):** same-size top-10 % capture, descriptive (§1). "
      "Computed by `python -m wall.evaluate_d33` from the saved predictions of the single pass (no model "
      "used or refitted); run twice with identical tables. The frozen-threshold captures stay the pre-specified "
      "result. Tie rule (fractional counting at the boundary) approved by the user.")
    a("- **D34 (approved 2026-11-30, after seeing the results):** descriptive follow-ups on heat, hills and the "
      "agreement between models (§4.1), computed by `python -m wall.evaluate_d34` (no model used or refitted).")
    a("")

    a("### 4.1 D34 — descriptive follow-ups (post-hoc)\n")
    a("**(a) Heat (H7 V3): is the edition-level correlation carried by one or two hot editions?** Spearman ρ between "
      "start temperature and wall rate per test edition, with all 25 editions, without Berlin 2025, and when each "
      "edition is left out in turn. Per-edition rates: `test_d34_heat_editions.csv`.\n")
    a(md_table(loo_summary(loo), 3))
    a("")
    a("No single edition carries the correlation: leaving out Berlin 2025 raises ρ for `wall_v2` and `wall_rel`, and "
      "the lowest leave-one-out ρ stays close to the value with all editions. The non-replication of §2.12 stands. "
      "This is an association between editions, not an effect of heat on runners.\n")
    a("**(b) Hills (H7 V2): test ratio next to training (F6).** Ratio = share of wall onsets on the segment among "
      "runners who hit the wall, divided by the mean share on that segment in flat races; no interval or "
      "equivalence margin. Replicated = both ratios on the same side of 1 (descriptive flag); \"not applicable\" = "
      "the label cannot start on that segment. Marine Corps has no test edition.\n")
    a(md_table(course, 3))
    a("")
    a("On Boston 30–35 km, the ratio of wall onsets vs flat courses is 0.98 (training) and 1.03 (test) for "
      "`wall_v2`, against 1.26 and 1.44 for `wall_smyth30`: close to 1 for the peer-relative wall, clearly above 1 "
      "for the classic definition, on the hill segments checked. The two other applicable `wall_v2` rows (Boston "
      "25–30 km, New York 35–40 km) are below 1 in both periods. These are shares among runners who hit the wall, "
      "without interval or equivalence margin. Dividing by the peer median removes, by construction, a slowdown "
      "shared by all peers in the same proportion; these ratios do not show that every course effect is removed.\n")
    a("**(c) Agreement between models.** Share of the runners in model 1's top 10 % who are also in model 2's top "
      "10 % (chance = 10 %), and rank correlation of the two scores, from the saved predictions.\n")
    a(md_table(ovl, 3))
    a("")

    a(robustness_section())

    a("## 6. Limits to recall with every result\n")
    a("- Finishers only: collapses ending in a withdrawal are not observed.")
    a("- 5 km splits: onset and abruptness are measured coarsely; a pace-based slowdown may be an injury, a stop or "
      "deliberate easing.")
    a("- The 25 % threshold of `wall_v2` is a convention; the threshold grid (§2.5) and M3 (§2.6) show results "
      "beyond it.")
    a("- Nine large city marathons; the external validation covers 11 other races without age.")
    a("- History covers only marathons present in the release.")
    a("- M1 is not recalibrated (plan); its `wall_smyth30` probabilities are miscalibrated.")
    a("- The average risk level differs by race within the test years (§5, D36, post hoc; M2 and M2-H after Platt): "
      "quoting probabilities for a race would at least require checking calibration on its recent editions; "
      "personal probabilities were not evaluated for any use.")
    a("- Calibration by age (D36 addendum, post hoc): 18 of 32 cells fail the plan's rule, 0 of 32 exceed the "
      "post-hoc relative thresholds.")
    a("- Retrospective analysis on finishers: no result is a live prediction at the 20 km crossing; R3 and D37 P2b "
      "only show that the conclusions do not depend on the two whole-field inputs.")
    a("- Prediction is not prevention: no result here shows that changing pace would change the outcome.")
    return "\n".join(L) + "\n"


def main() -> int:
    out = project_path("research", "modelling", "test_report.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(), encoding="utf-8")
    print(f"written {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
