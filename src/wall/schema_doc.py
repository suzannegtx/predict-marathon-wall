"""Builds research/public_outputs_schema.md: every published table, its columns, their meaning, the unit of
aggregation and the smallest count per cell (review M4). The test tests/test_public_schema.py checks that every
tracked table of outputs/tables/ and outputs/run_metadata/ is in the schema and has no undeclared column.

The smallest count is read from the table itself (count-like columns), so the document cannot drift from the data.

Usage:
    python -m wall.schema_doc
"""
from __future__ import annotations

import json
import re
import subprocess

import pandas as pd

from wall.config import project_path

SCHEMA_PATH = ("research", "public_outputs_schema.md")
COUNT_COLUMNS = {"n", "runners", "rows", "positives", "walls", "pairs", "n_rows", "kept_rows", "nonfinishers",
                 "total", "finish_equals_split", "pacing_rows", "rows_sex_missing", "pacing_sex_missing",
                 "with_history", "n_usable", "runners_changed", "positives_wall_smyth30", "positives_wall_v2",
                 "wall_smyth30_positives", "wall_v2_positives", "wall_smyth30_train_positives",
                 "wall_v2_train_positives", "wall_smyth30_all_positives", "wall_v2_all_positives"}
BOOT = r"re:^(wall_smyth30|wall_v2)\|(all|history)\|[A-Za-z0-9-]+\|(pr|roc|cap)$"

E, R, S, G, M = "edition", "race", "subgroup", "global", "model x label"
# file stem -> (content, unit of aggregation). Columns are read from the files; their meaning is in COLUMNS.
TABLES: dict[str, tuple[str, str]] = {
    "ext_editions": ("Non-core editions screened for the external validation (counts, usability, inclusion rule)", E),
    "ext_race_map": ("Map from release city keys to the external races", "race (lookup, no runner)"),
    "f10_editions_without_temperature": ("Editions without a start temperature", E),
    "f10_temperature_coverage": ("Start-temperature coverage and range per period", "period"),
    "f11_feature_coverage_train": ("Feature registry with availability and missing share, training editions", "feature (global)"),
    "f12_missing_sex_by_edition": ("Rows without published sex per edition", E),
    "f12_selection_by_period_pooled": ("F12 selection check: finish-time gap and KS distance, kept vs all finishers, pooled over editions", "period (pooled edition statistics)"),
    "f12_selection_external_pooled": ("F12 selection check on the external editions, pooled", "pooled edition statistics"),
    "f12_selection_train_pooled": ("F12 selection check on the training editions, pooled", "pooled edition statistics"),
    "f13_permuted_label_smoke_train": ("F13 smoke test: PR-AUC with permuted labels vs prevalence, training editions", M),
    "f14_compute_train": ("F14 compute check: fit time per model, training rows", M),
    "f1_core_by_period": ("Cleaned core rows and pacing sample per period", "period"),
    "f1_core_by_race": ("Cleaned core rows and pacing sample per race (years pooled)", R),
    "f1_d16_failing_core": ("Core editions failing the D16 pacing rule (rule only)", E),
    "f1_noncore_by_period": ("Non-core rows and pacing sample per period", "period"),
    "f1_noncore_by_race": ("Non-core rows and pacing sample per race", R),
    "f2_nonfinishers_core_by_edition": ("Non-finishers with a 20 km split per core edition", E),
    "f2_nonfinishers_summary": ("Non-finishers summary (D22)", G),
    "f3_h0_equal_race_weight_train": ("H0: wall_smyth20 by sex, races weighted equally, vs Smyth (2021)", "sex"),
    "f3_h0_race_sex_train": ("H0: prevalence by race and sex, training editions", "race x sex"),
    "f3_h0_returning_share_train": ("H0: share of returning runners", G),
    "f3_h0_returning_train": ("H0: prevalence of returning vs first-time runners by sex", "group x sex"),
    "f3_h0_train": ("H0: prevalence by sex vs Smyth (2021)", "sex"),
    "f3_parameters_used": ("Label parameters used by the feasibility tables", "parameter set"),
    "f3_prevalence_by_edition_train": ("Prevalence of each label per training edition", E),
    "f3_prevalence_by_race_train": ("Prevalence of each label per race, training editions", R),
    "f3_prevalence_by_sex_train": ("Prevalence of each label by sex, training editions", "sex"),
    "f3_prevalence_by_t20_decile_train": ("Prevalence of each label by within-edition t20 decile, training editions", "t20 decile"),
    "f3_prevalence_pooled_train": ("Prevalence of each label, training editions pooled", "label (global)"),
    "f3_severity_train": ("Distribution of the continuous severity quantities, training editions", "quantity (global)"),
    "f3_threshold_surface_train": ("Prevalence on the threshold surface (slowdown x duration), training editions", "label (global)"),
    "f3_typology_train": ("Typology of late pacing (provisional), training editions", "typology (global)"),
    "f4_peer_excluded_editions": ("Editions without valid peer groups (rule only)", E),
    "f4_peer_group_sizes_train": ("Distribution of peer-group sizes over training editions", "pooled edition statistics"),
    "f4_peer_median_stability_train": ("Stability of peer medians (half-sample differences)", "pooled peer-group statistics"),
    "f4_peer_q_by_period": ("Number of peer groups q per edition, counted by period", "period x q"),
    "f5_decomposition_by_t20_decile_train": ("wall_v2 criteria kept at each step, by t20 decile", "t20 decile"),
    "f5_delta_grid_train": ("wall_v2 prevalence on the delta grid, overall and in the extreme deciles", "delta (global)"),
    "f5_gamma_sensitivity_train": ("wall_v2 prevalence for each gamma factor", "gamma (global)"),
    "f5_mixture3_sensitivity_train": ("Three-component mixture fit of log(1 + M)", G),
    "f5_mixture_train": ("Two-component mixture fit of log(1 + M) and the D17 crossing point", G),
    "f5_typology_frozen_train": ("Typology shares with the frozen label parameters", "typology (global)"),
    "f6_prevalence_frozen_train": ("Prevalence of each label with the frozen parameters", "label (global)"),
    "f6_v1_onset_train": ("V1: share of walls by onset segment", "label (global)"),
    "f6_v2_course_train": ("V2: wall onsets on hilly segments vs flat races (ratio)", "race x segment"),
    "f6_v2_exceedance_train": ("V2: large slowdowns on hilly segments vs flat races (ratio)", "race x segment"),
    "f6_v3_heat_bands_train": ("V3: prevalence by start-temperature band", "temperature band"),
    "f6_v3_heat_edition_rho_train": ("V3: Spearman rho between start temperature and wall rate across editions", "label (editions)"),
    "f6_v4_repeatability_train": ("V4: wall at the next race given a wall (or none) at this one", "label (pairs of races)"),
    "f6_v5_time_cost_train": ("V5: minutes lost vs the expected finish, percentiles", "label x positive"),
    "f6_v6_ability_train": ("V6: prevalence by t20 decile", "t20 decile"),
    "f7_onset_by_race_train": ("Onset segment of walls per race", "label x race x onset segment"),
    "f7_segment_slowdown_by_race_train": ("Median slowdown per race and segment", "race x segment"),
    "f8_loro_viability": ("Positives per race for the leave-one-race-out analysis", R),
    "f8_split_counts": ("Editions, runners and walls per period and race", "period x race"),
    "f9_earlier_marathons_distribution": ("Number of earlier linked marathons, percentiles", "period"),
    "f9_history_coverage": ("History coverage per period and race", "period x race"),
    "history_ties_test": ("Diagnostic of same-date ties in the history features, test runners (second review)", "history feature (global)"),
    "loro_by_race": ("Leave-one-race-out metrics per held-out race (training years)", "model x label x race"),
    "loro_dispersion": ("Dispersion of log O/E across held-out races", M),
    "model_selection_lgb": ("Selected LightGBM configuration per model and label (tuning by GroupKFold)", M),
    "model_selection_m1": ("Penalty C per model and label (tuning by GroupKFold)", "model x label x C"),
    "plan_section9_counts": ("Counts frozen in the analysis plan §9", "sample"),
    "posthoc_determinism": ("D37: hashes of the two evaluation runs", "table"),
    "posthoc_test_comparisons": ("D37: pipeline comparisons with bootstrap CI (post hoc)", "check x label x comparison"),
    "posthoc_test_metrics": ("D37: metrics of each scored model (post hoc)", "check x label x model"),
    "posthoc_test_populations": ("D37: populations (post hoc)", "check x label"),
    "posthoc_training": ("D37: training records of the six models", M),
    "posthoc_validation": ("D37: validation metrics and leakage alarm", M),
    "rob_determinism": ("Robustness: hashes of the two evaluation runs", "table"),
    "rob_test_comparisons": ("Robustness R1-R9: comparisons with bootstrap CI (pre-specified)", "variant x label x comparison"),
    "rob_test_metrics": ("Robustness R1-R9: metrics of each scored model", "variant x label x model"),
    "rob_test_populations": ("Robustness R1-R9: populations", "variant x label"),
    "rob_training": ("Robustness: training records of the 39 models", M),
    "rob_validation": ("Robustness: validation metrics and leakage alarm", M),
    "test_b2_drift_bands": ("B2: wall rate by drift band, test years", "drift band"),
    "test_bootstrap_resamples": ("Per-resample PR-AUC, ROC-AUC and capture of the confirmatory models (2,000 edition resamples)", "bootstrap resample (25 editions)"),
    "test_calibration_bins": ("Calibration by tenth of predicted risk, test years", "model x label x tenth"),
    "test_confirmatory": ("The four pre-registered tests H1-a, H1-b, H2-a, H2-b", "test"),
    "test_curves": ("Precision-recall and ROC curve points, test years", "model x label x curve point"),
    "test_d33_comparisons": ("D33: same-size top-10 % capture comparisons (post hoc)", "comparison"),
    "test_d33_top10_capture": ("D33: share of walls in the top 10 % (post hoc)", M),
    "test_d34_course": ("D34: hill ratios, training vs test (post hoc)", "label x race x segment"),
    "test_d34_heat_editions": ("D34: wall rate and start temperature per test edition (post hoc)", E),
    "test_d34_heat_loo": ("D34: leave-one-edition-out Spearman rho (post hoc)", "label x left-out edition"),
    "test_d34_top10_overlap": ("D34: overlap of the top 10 % of two models (post hoc)", "label x model pair"),
    "test_d36_calibration": ("D36 addendum: calibration per subgroup cell vs the global calibration (post hoc)", S),
    "test_d36_calibration_summary": ("D36 addendum: counts of cells outside the rule per model and label (post hoc)", M),
    "test_d36_subgroups": ("D36: ranking and calibration per subgroup (post hoc)", S),
    "test_decision_curves": ("Net benefit per threshold, test years", "model x label x threshold"),
    "test_determinism": ("Main evaluation: hashes of the two runs", "table"),
    "test_external": ("External validation: metrics per model and label", "model x label x edition group"),
    "test_external_by_edition": ("External validation: metrics per edition", "model x label x edition"),
    "test_h3": ("H3: LightGBM vs logistic regression", "comparison"),
    "test_h4a_editions": ("H4a: O/E per test edition", "model x label x edition"),
    "test_h4a_spearman": ("H4a: Spearman rho between temperature and O/E", "model x label x edition set"),
    "test_h5": ("H5: metrics on the threshold surface and delta grid", "label (global)"),
    "test_h7_v2_course": ("H7 V2 on test editions: onsets on hilly segments", "race x segment"),
    "test_h7_v2_exceedance": ("H7 V2 on test editions: large slowdowns on hilly segments", "race x segment"),
    "test_h7_v3_heat_bands": ("H7 V3 on test editions: prevalence by temperature band", "temperature band"),
    "test_h7_v3_heat_edition_rho": ("H7 V3 on test editions: Spearman rho across editions", "label (editions)"),
    "test_h7_v4_repeatability": ("H7 V4 on test editions: repeatability", "label (pairs of races)"),
    "test_interpretation_agreement": ("M1 vs M2 interpretation agreement", "label"),
    "test_interpretation_blocks": ("Block importance per model", "model x label x block"),
    "test_interpretation_features": ("Mean absolute SHAP per feature (M2)", "model x label x feature"),
    "test_interpretation_signs": ("Direction of each continuous feature in M1 and M2", "label x feature"),
    "test_m1_marginal_effects": ("M1 average marginal effects per feature", "label x feature"),
    "test_m3_exceedance": ("M3: predicted vs observed P(S > s)", "level x s x bin"),
    "test_m3_quantiles": ("M3: pinball loss and coverage per quantile", "quantile (global)"),
    "test_metrics": ("Metrics of every model on the test years", "model x label x population x stage"),
    "test_metrics_by_race": ("Metrics per race, test years", "model x label x race"),
    "training_compute": ("Training tasks and compute time per group", "task group"),
    "training_wallclock": ("Training wall-clock and compute time", G),
    "validation_calibration_bins": ("Calibration by tenth of predicted risk, validation years", "model x label x tenth"),
    "validation_curves": ("Precision-recall and ROC curve points, validation years", "model x label x curve point"),
    "validation_h5_alarm": ("Leakage alarm on the threshold surface, validation", "model x label"),
    "validation_m3": ("M3 quantile checks on validation", "quantile (global)"),
    "validation_metrics": ("Metrics of every model on the validation years", "model x label x population x stage"),
    "validation_platt": ("Platt parameters fitted on validation", M),
    "validation_temperature_outside_range": ("Validation editions warmer than the training range", E),
    "validation_thresholds": ("Top-10 % thresholds fitted on validation", "model x label x population"),
    "main": ("Run metadata of the main models and their test evaluation (review I3)", "computation"),
    "robustness": ("Run metadata of the robustness models and their test evaluation", "computation"),
    "posthoc_d37": ("Run metadata of the D37 models and their test evaluation", "computation"),
}

COLUMNS: dict[str, str] = {
    # identifiers of the cell
    "label": "Wall definition (`wall_smyth30`, `wall_v2`, threshold-surface or grid variant)",
    "model": "Model or baseline (B0, B1, B2, M1, M1-H, M2, M2-H, M3, or a variant name)",
    "model_1": "First model of the pair", "model_2": "Second model of the pair",
    "reference": "Reference model of a comparison", "population": "Runners evaluated (all, history, or a named subset)",
    "stage": "Score stage: raw, platt (after Platt recalibration) or score", "race": "Race name", "year": "Edition year",
    "edition": "Edition (race and year)", "period": "Split period: train, validation, test, external or unassigned",
    "sex": "Published sex", "t20_decile": "Within-edition decile of the 20 km time (0 = fastest)",
    "segment": "5 km course segment (km)", "temp_band": "Start-temperature band (°C)", "drift_band": "Band of the 15-20 / 5-10 km pace ratio",
    "dimension": "Subgroup dimension (sex, age band, t20 decile, race)", "level": "Level of the dimension or of the M3 table",
    "family": "Family of a comparison (H1, H2, R8, D33 or descriptive)", "test": "Pre-registered test or comparison name",
    "check": "D37 check (P2a, P2b, P2c)", "r": "Robustness variant (R1-R9)", "p": "D37 check (P2a, P2b, P2c)",
    "base_label": "Main label a variant label derives from", "group": "Group of runners or of tasks",
    "definition": "Definition used for the count", "item": "Sample of the plan §9", "sample": "Sample name",
    "measure": "Measure compared (absolute or peer-relative slowdown)", "quantity": "Continuous quantity described",
    "typology": "Pacing typology", "block": "Feature block", "feature": "Model feature",
    "held_out_race": "Race left out (leave-one-race-out)", "left_out": "Edition left out (or none)",
    "comparison": "Comparison of samples (F12) or of models", "bin": "Tenth of predicted risk",
    "resample": "Bootstrap resample index", "tau": "Quantile level of M3", "s": "Severity threshold s of P(S > s)",
    "key": "Release city key", "race_id": "Race identifier of the external map", "rule": "Quality rule failed",
    "reason": "Reason for inclusion or exclusion", "timing_class": "Timing basis of the edition",
    "source": "Source of the parameters", "note": "Free note (no runner information)", "status": "Status of the analysis (pre-specified or post hoc)",
    "q": "Number of peer groups in the edition", "onset_km": "Onset segment of the wall (km)",
    "positive": "Whether the row describes runners who hit the wall",
    "flag": "Flag of the mixture fit", "provisional": "Whether the label parameters were provisional",
    "selected": "Whether this C was selected", "selected_config": "Selected configuration index",
    "included": "Whether the edition is included", "d16_pass": "Whether the edition passes the D16 pacing rule",
    "cold_start": "Whether the feature is in the cold-start model", "available_at_km": "Kilometre at which the feature is known",
    "outside_training_range": "Start temperature outside the training range (0-19.1 °C)",
    "replicated": "Same side in both periods (descriptive rule)", "supported": "Pre-registered test supported",
    "conclusion_holds": "Δ > 0 and CI excluding 0", "little_gain": "Δ PR-AUC < 0.02 (plan)", "passes": "Check passed",
    "leakage_alarm": "Validation PR-AUC > 0.90 or ROC-AUC > 0.95", "calibration_acceptable": "Slope 0.8-1.2 and |intercept| < 0.1",
    "same_sign": "Same direction in M1 and M2", "same_top_block": "Same most important block",
    "suppressed": "Cell suppressed (fewer than 10 runners with or without a wall)",
    "slope_outside": "Slope outside 0.8-1.2", "intercept_outside": "|intercept| ≥ 0.1", "outside_rule": "Outside the plan's calibration rule",
    "global_outside_rule": "The model's global calibration is outside the rule", "own_slope": "Slope ratio outside 0.8-1.2",
    "own_intercept": "|residual intercept| ≥ 0.1", "own_miscalibration": "Own miscalibration (D36 addendum)",
    "converged": "Solver converged", "converged_final": "Final fit converged", "monotone": "Monotone constraint used",
    "b1_fixed_deciles": "B1 uses fixed training deciles", "b1_keys": "Lookup keys of B1", "b1_cells": "Number of B1 lookup cells",
    "top_block_m1": "Most important block in M1", "top_block_m2": "Most important block in M2",
    # counts
    "n": "Number of runners (or rows) in the cell", "runners": "Number of runners", "rows": "Number of result rows",
    "positives": "Number of runners who hit the wall", "walls": "Number of runners who hit the wall",
    "pairs": "Number of pairs of consecutive races of the same runner", "n_rows": "Number of rows",
    "n_usable": "Rows usable for pacing", "kept_rows": "Rows kept", "nonfinishers": "Non-finishers with a 20 km split",
    "total": "Total rows", "finish_equals_split": "Rows whose finish equals a split (non-finisher marker)",
    "published_dnf_dq": "Published DNF / DQ rows", "editions_with_nonfinishers": "Editions with non-finishers",
    "pacing_rows": "Rows in the pacing sample", "rows_sex_missing": "Rows without published sex",
    "pacing_sex_missing": "Pacing rows without published sex", "with_history": "Runners with an earlier linked marathon",
    "with_temp": "Editions with a start temperature", "editions": "Number of editions", "n_editions": "Number of editions",
    "pacing_editions": "Editions in the pacing sample", "editions_reported": "Editions reported",
    "editions_abs_gap_gt_5min": "Editions with an absolute finish-time gap > 5 min", "races": "Number of races",
    "count": "Number of units summarised", "cells": "Number of subgroup cells", "tasks": "Number of tasks", "done": "Tasks done",
    "flagged": "Number of runners flagged at this curve point", "runners_changed": "Runners whose value changes",
    "runners_with_history": "Runners with history", "positives_wall_smyth30": "Walls (`wall_smyth30`)",
    "positives_wall_v2": "Walls (`wall_v2`)", "wall_smyth30_positives": "Walls (`wall_smyth30`)",
    "wall_v2_positives": "Walls (`wall_v2`)", "wall_smyth30_train_positives": "Training walls (`wall_smyth30`)",
    "wall_v2_train_positives": "Training walls (`wall_v2`)", "wall_smyth30_all_positives": "Walls, all periods (`wall_smyth30`)",
    "wall_v2_all_positives": "Walls, all periods (`wall_v2`)", "wall_smyth30_train_viable": "Enough training walls for LORO (`wall_smyth30`)",
    "wall_v2_train_viable": "Enough training walls for LORO (`wall_v2`)", "wall_smyth30_all_viable": "Enough walls, all periods (`wall_smyth30`)",
    "wall_v2_all_viable": "Enough walls, all periods (`wall_v2`)", "both": "Cells failing on slope and intercept",
    "slope_only": "Cells failing on the slope only", "intercept_only": "Cells failing on the intercept only",
    "n_features": "Number of features", "folds": "Number of folds", "cpu_count": "Logical CPUs",
    "continuous_features": "Number of continuous features compared", "continuous_same_sign": "Continuous features with the same direction",
    "kept_by_recovery": "Kept after the no-recovery criterion", "kept_by_abrupt": "Kept after the abruptness criterion",
    # shares and rates
    "prevalence": "Share of runners who hit the wall", "share": "Share of runners", "usable_share": "Share of usable rows",
    "missing_share": "Share of missing values", "main_linked_share": "Share with a main person link",
    "with_history_share": "Share with an earlier linked marathon", "wall_rate": "Share of runners who hit the wall",
    "flagged_share": "Share of runners flagged", "walls_captured": "Share of all walls among the flagged runners",
    "precision_flagged": "Share of flagged runners who hit the wall", "top10_capture": "Share of walls in the top 10 % (D33 rule)",
    "top_share": "Share flagged (10 %)", "common_share": "Share of model 1's top 10 % also in model 2's", "chance": "Value expected by chance",
    "captured_model": "Share of walls in the model's top 10 %", "captured_reference": "Share of walls in the reference's top 10 %",
    "cap_model": "Top-10 % capture of the model", "cap_reference": "Top-10 % capture of the reference",
    "wall_smyth30": "Share hitting `wall_smyth30`", "wall_smyth20": "Share hitting `wall_smyth20`", "wall_v2": "Share hitting `wall_v2`",
    "wall_rel": "Share hitting `wall_rel`", "wall_felt30": "Share hitting `wall_felt30`",
    "wall_smyth30_prevalence": "Prevalence of `wall_smyth30`", "wall_v2_prevalence": "Prevalence of `wall_v2`",
    "prevalence_equal_race_weight": "Prevalence with races weighted equally", "prevalence_pooled": "Pooled prevalence",
    "published_smyth2021": "Prevalence published by Smyth (2021)", "decile0": "Prevalence in the fastest decile", "decile9": "Prevalence in the slowest decile",
    "share_hilly": "Share of walls (or large slowdowns) starting on the hilly segment", "share_flat_mean": "Mean share on that segment in flat races",
    "share_onset_20": "Share of walls starting at 20-25 km", "share_onset_25": "Share at 25-30 km", "share_onset_30": "Share at 30-35 km",
    "share_onset_35": "Share at 35-40 km", "share_onset_ge_30": "Share starting after 30 km",
    "share_s_ge_025": "Share with slowdown ≥ 25 %", "share_D_ge_delta": "Share with excess slowdown ≥ delta",
    "step1_magnitude": "Share passing the magnitude criterion", "step2_no_recovery": "Share passing no-recovery", "step3_abrupt": "Share passing abruptness",
    "coverage": "Share of runners below the predicted quantile", "crossing_share": "Share of runners with crossing quantiles",
    "observed_rate": "Observed share hitting the wall", "mean_predicted": "Mean predicted risk", "expected": "Expected walls (sum of predicted risks)",
    "p_next_given_wall": "P(wall at the next race | wall now)", "p_next_given_no_wall": "P(wall at the next race | no wall now)",
    "recall": "Share of walls found", "precision": "Share of walls among the flagged", "fpr": "False-positive rate", "tpr": "True-positive rate",
    # metrics
    "pr_auc": "Average precision (PR-AUC)", "roc_auc": "ROC-AUC", "brier": "Brier score", "log_loss": "Log loss",
    "calibration_slope": "Calibration slope (logit scale)", "calibration_intercept": "Calibration-in-the-large (logit scale)",
    "observed_expected": "Observed / expected walls (O/E)", "pr_model": "PR-AUC of the model", "pr_reference": "PR-AUC of the reference",
    "roc_model": "ROC-AUC of the model", "roc_reference": "ROC-AUC of the reference",
    "delta_pr": "Δ PR-AUC (model minus reference)", "delta_roc": "Δ ROC-AUC", "delta_cap": "Δ top-10 % capture", "delta": "Difference, or the delta parameter of `wall_v2`",
    "pr_ci_low": "95 % CI low (PR-AUC)", "pr_ci_high": "95 % CI high (PR-AUC)", "capture_ci_low": "95 % CI low (capture)", "capture_ci_high": "95 % CI high (capture)",
    "delta_pr_ci_low": "95 % CI low", "delta_pr_ci_high": "95 % CI high", "delta_roc_ci_low": "95 % CI low", "delta_roc_ci_high": "95 % CI high",
    "delta_cap_ci_low": "95 % CI low", "delta_cap_ci_high": "95 % CI high", "ci_low": "95 % CI low", "ci_high": "95 % CI high",
    "p_raw": "Bootstrap p-value (0 = no resample on the wrong side)", "p_holm": "Holm-adjusted p-value", "p_value": "p-value of the correlation",
    "pr_auc_over_prevalence": "PR-AUC / prevalence", "pr_over_prevalence": "PR-AUC / prevalence", "pr_auc_permuted": "PR-AUC with permuted labels",
    "gap": "PR-AUC minus prevalence", "spearman_rho": "Spearman rank correlation", "spearman_scores": "Rank correlation of the two scores",
    "block_rank_spearman": "Spearman correlation of the block ranks", "rank": "Rank of the block (1 = most important)",
    "mean_abs_contribution": "Mean absolute contribution (log-odds)", "mean_abs_shap": "Mean absolute SHAP value",
    "m1_ame_per_sd": "M1: change in risk per +1 SD", "m2_spearman_value_shap": "M2: correlation of a value with its SHAP contribution",
    "ame": "Average marginal effect", "sd": "Standard deviation", "odds_ratio": "Odds ratio", "or_ci_low": "95 % CI low (odds ratio)", "or_ci_high": "95 % CI high (odds ratio)",
    "ratio": "Share on the hilly segment / mean share in flat races", "ratio_train": "Ratio, training editions", "ratio_test": "Ratio, test editions",
    "pinball": "Pinball loss", "net_benefit": "Net benefit", "treat_all": "Net benefit of flagging everyone", "threshold": "Threshold",
    "resamples_without_wall": "Bootstrap resamples without a wall in the cell", "resample_": "",
    "global_slope": "Calibration slope of the model on all its test runners", "global_intercept": "Calibration intercept on all its test runners",
    "global_observed_expected": "O/E on all its test runners", "delta_intercept": "Cell intercept minus global intercept", "slope_ratio": "Cell slope / global slope",
    "sd_log_oe": "SD of log O/E across held-out races", "min_log_oe": "Minimum log O/E", "max_log_oe": "Maximum log O/E", "acceptable_races": "Races with acceptable calibration",
    "cv_mean_log_loss": "Mean cross-validated log loss", "cv_log_loss_selected": "CV log loss of the selected configuration",
    "cv_log_loss_second": "CV log loss of the second best", "cv_log_loss_worst": "CV log loss of the worst",
    "fold_best_iterations": "Best number of trees per fold", "n_iter": "Solver iterations", "n_iter_final": "Iterations of the final fit",
    "n_trees": "Number of trees", "C": "L2 penalty C", "C_from": "Where C comes from", "params": "LightGBM parameters", "config_from": "Where the configuration comes from",
    "feature_fraction": "LightGBM feature fraction", "lambda_l2": "LightGBM L2 penalty", "min_child_samples": "LightGBM minimum leaf size", "num_leaves": "LightGBM number of leaves",
    "a": "Platt intercept", "b": "Platt slope", "gamma": "gamma parameter of `wall_v2`", "gamma_factor": "gamma / delta", "delta_set": "Delta used",
    "provisional_delta": "Delta used while provisional", "m_star": "Crossing point of the two components (log scale)",
    "m_star_top": "Upper crossing point (three components)", "delta_top": "Delta from the upper crossing", "bic_2": "BIC, two components", "bic_3": "BIC, three components",
    "mean_low": "Mean of the low component", "sd_low": "SD of the low component", "weight_low": "Weight of the low component",
    "mean_high": "Mean of the high component", "sd_high": "SD of the high component", "weight_high": "Weight of the high component",
    "mean_0": "Mean, component 0", "sd_0": "SD, component 0", "weight_0": "Weight, component 0", "mean_1": "Mean, component 1", "sd_1": "SD, component 1",
    "weight_1": "Weight, component 1", "mean_2": "Mean, component 2", "sd_2": "SD, component 2", "weight_2": "Weight, component 2",
    "median_s": "Median slowdown", "median_D": "Median excess slowdown", "earlier_median_if_any": "Median number of earlier marathons among runners with any",
    "temp_c": "Start temperature (°C)", "temp_min": "Minimum start temperature (°C)", "temp_median": "Median start temperature (°C)", "temp_max": "Maximum start temperature (°C)",
    "training_min": "Minimum training start temperature (°C)", "training_max": "Maximum training start temperature (°C)",
    "gap_min": "Minimum finish-time gap (min)", "gap_p10": "10th percentile gap (min)", "gap_median": "Median gap (min)", "gap_p90": "90th percentile gap (min)",
    "gap_max": "Maximum gap (min)", "ks_median": "Median KS distance", "ks_max": "Maximum KS distance",
    "min": "Minimum", "max": "Maximum", "median": "Median", "10%": "10th percentile", "25%": "25th percentile", "50%": "Median",
    "75%": "75th percentile", "90%": "90th percentile", "99%": "99th percentile", "p10": "10th percentile (min)", "p25": "25th percentile (min)",
    "p75": "75th percentile (min)", "p90": "90th percentile (min)",
    "fit_seconds": "Fit time (s)", "seconds": "Task time (s)", "compute_seconds": "Compute time (s)", "estimated_seconds": "Estimated time (s)",
    "wall_seconds": "Wall-clock time (s)", "started": "Start time", "finished": "End time", "platform": "Operating system",
    "features": "Feature set", "lgb_": "",
    # determinism and run metadata (JSON keys)
    "tables": "Number of tables compared", "identical_tables": "Tables with identical SHA-256", "files_only_in_rerun": "Tables only in the second run",
    "predictions_identical": "Prediction files equal as frames", "all_identical": "Everything identical", "files": "Table, SHA-256 and identity per file", "pre_d38": "Original-run fingerprints before the D38 masking, kept for the record (D40)",
    "computation": "Computation described", "git": "Tag, commit, date, manifest hash and code commits", "inputs": "Release files read and their SHA-256",
    "environment": "Python, platform, CPU, threads, RAM and package versions per run", "timeline": "Start and end times (Chicago)",
    "outputs": "Tables with their SHA-256", "notes": "Notes on the run",
    BOOT: "Per-resample metric of a confirmatory model: label | population | model | pr (PR-AUC), roc (ROC-AUC) or cap (top-10 % capture)",
}
COLUMNS = {k: v for k, v in COLUMNS.items() if v}


def published_files() -> list[str]:
    p = subprocess.run(["git", "ls-files", "outputs/tables", "outputs/run_metadata"], cwd=project_path(),
                       capture_output=True, text=True, encoding="utf-8")
    return [f for f in p.stdout.split() if f.endswith((".csv", ".json"))]


def tracked_tables() -> list[str]:
    """Every tabular file tracked by git, anywhere in the repository (D38 privacy checks)."""
    p = subprocess.run(["git", "ls-files", "*.csv", "*.tsv"], cwd=project_path(), capture_output=True, text=True,
                       encoding="utf-8")
    return [f for f in p.stdout.splitlines() if f.strip()]


def columns_of(rel: str) -> list[str]:
    p = project_path(*rel.split("/"))
    if rel.endswith(".csv"):
        return list(pd.read_csv(p, nrows=0).columns)
    return list(json.loads(p.read_text(encoding="utf-8")).keys())


def declared(cols: list[str]) -> list[str]:
    """Column list as declared: the bootstrap columns collapse into the pattern."""
    out = [c for c in cols if not re.match(BOOT[3:], c)]
    return out + ([BOOT] if len(out) < len(cols) else [])


def smallest_cell(rel: str) -> str:
    if not rel.endswith(".csv"):
        return "no runner count"
    d = pd.read_csv(project_path(*rel.split("/")))
    cs = [c for c in d.columns if c in COUNT_COLUMNS and pd.api.types.is_numeric_dtype(d[c])]
    if not cs:
        return "no runner count"
    vals = pd.concat([d[c] for c in cs]).dropna()
    pos = vals[vals > 0]
    return f"{int(pos.min()):,}" if len(pos) else "0"


def build() -> str:
    files = published_files()
    stems = {f.rsplit("/", 1)[1].rsplit(".", 1)[0]: f for f in files}
    missing = sorted(set(stems) - set(TABLES))
    if missing:
        raise KeyError(f"tables without a description: {missing}")
    used = set()
    L = ["# Public outputs: schema", "",
         "*Generated by `python -m wall.schema_doc` from the tracked tables; checked by `tests/test_public_schema.py` "
         "(every published table listed, no undeclared column). Do not edit by hand.*", "",
         "Every table of `outputs/tables/` and `outputs/run_metadata/` that the repository publishes. All tables are "
         "aggregates: no runner, name, bib, source URL or source identifier. **Rule (D12): any cell describing fewer "
         "than 10 runners is suppressed before writing.** \"Smallest count\" is the smallest non-zero runner or row "
         "count found in the table's count columns (0 = an empty cell, e.g. no non-finisher in an edition); "
         "\"no runner count\" = the table holds no count of runners (parameters, metrics of large populations, hashes). "
         "Edition-level tables describe whole editions (thousands of runners).", "",
         "Statuses: tables `f*`, `ext_*`, `plan_*` = feasibility (Phase 0, training editions unless the name says "
         "otherwise); `model_selection_*`, `training_*`, `validation_*`, `loro_*` = modelling phase (training and "
         "validation years); `test_*` = single test evaluation (pre-specified, except `test_d33_*`, `test_d34_*`, "
         "`test_d36_*` = post hoc, descriptive); `rob_*` = robustness (pre-specified, D35); `posthoc_*` = D37 (post "
         "hoc); `history_ties_test` = diagnostic after the second review; `outputs/run_metadata/` = run metadata.", "",
         "## Tables", ""]
    for stem in sorted(stems, key=lambda s: stems[s]):
        rel = stems[stem]
        cols = declared(columns_of(rel))
        used.update(cols)
        content, unit = TABLES[stem]
        L += [f"### `{rel}`", "", f"- **Content:** {content}.", f"- **Unit of aggregation:** {unit}.",
              f"- **Smallest count:** {smallest_cell(rel)}.",
              "- **Columns:** " + ", ".join(f"`{c}`" for c in cols), ""]
    undefined = sorted(c for c in used if c not in COLUMNS)
    if undefined:
        raise KeyError(f"columns without a meaning: {undefined}")
    L += ["## Column dictionary", "", "| Column | Meaning |", "|---|---|"]
    for c in sorted(used, key=str.lower):
        L.append(f"| `{c}` | {COLUMNS[c]} |")
    return "\n".join(L) + "\n"


def parse(text: str) -> dict[str, list[str]]:
    """Tables and their declared columns, read back from the schema document."""
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^### `(.+)`$", line)
        if m:
            cur = m.group(1)
        elif cur and line.startswith("- **Columns:** "):
            out[cur] = re.findall(r"`([^`]+)`", line[len("- **Columns:** "):])
    return out


def main() -> int:
    p = project_path(*SCHEMA_PATH)
    p.write_text(build(), encoding="utf-8")
    print(f"written {p.relative_to(project_path())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
