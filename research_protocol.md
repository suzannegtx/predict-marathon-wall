# Beyond the Numbers — Project 06
# Can we predict hitting the marathon wall? — Research Protocol v1.0

*Using information recorded up to 20 km, evaluated retrospectively on finishers, can we rank who will collapse late in the race?*

Status: v1.0 — feasibility study complete (F1–F15, GO); labels frozen (D25); analysis plan v1 adopted (D28), frozen by the git tag `p06-analysis-plan-v1`; D13 lifted (D21); non-finishers dropped (D22)
Last update: 2026-12-14
Language of publication: English

---

## 0. Decision log

| # | Decision | Date |
|---|----------|------|
| D1 | Scope: estimate at the 20 km mark the probability that a runner experiences a late-race pace collapse after 30 km. The study is predictive, not causal. "Halfway" = 20 km, because the data has no 21.1 km split | 2026-11-29 |
| D2 | Data: Pace Notes public release (same as Project 01), with Project 01 row-cleaning and pacing-usability rules reused unchanged (Project 01 D10–D29). Core sample = the 9 core races of Project 01; extension to every split edition of the release decided during the feasibility study | 2026-11-29 |
| D3 | Reference wall definition: Smyth (2021) — base pace 5–20 km, slowdown ≥ 25 %, sustained ≥ 5 km. Applied to post-30 km segments for the primary target (`wall_smyth30`); applied to all post-20 km segments (`wall_smyth20`) as a consistency check with published prevalences | 2026-11-29 |
| D4 | Complementary definitions, so conclusions do not rest on one fixed threshold: continuous severity, peer-relative wall, a field-normalised "wall v2" (sustained, without recovery, abrupt onset), a threshold derived from a mixture model, and a "felt wall" variant (§4) | 2026-11-29 |
| D5 | Non-finishers: sub-study A (finishers, conditional on finishing), sub-study B (finishers + runners who stopped after 20 km, three outcomes), B′ (composite "wall or stop"), with lower and upper bounds (§5). Feasibility depends on non-finisher rows being present in the release | 2026-11-29 |
| D6 | Leakage rule: a feature enters a model only if it was knowable at 20 km or before the start; all preprocessing is fitted inside training folds (§7) | 2026-11-29 |
| D7 | Two model families: *cold start* (race-day information only) and *with history* (returning runners, high-confidence person links, strictly earlier editions only) | 2026-11-29 |
| D8 | The unit of splitting is the edition, never the row. Main evaluation = temporal holdout; robustness = leave-one-race-out; tuning = GroupKFold by edition inside the training years (§8) | 2026-11-29 |
| D9 | Model ladder from naive baselines to gradient boosting; no over- or under-sampling; probabilities are evaluated for calibration (§9) | 2026-11-29 |
| D10 | A feasibility study (§10) precedes any modelling. Label parameters (δ, γ, peer groups) are fixed at its end using training years only; the analysis plan is then frozen by a git tag (`p06-analysis-plan-v1`) pushed to GitHub, before any modelling (amended 2026-11-29: no OSF pre-registration) | 2026-11-29 |
| D11 | Repository, code, documentation and outputs in English | 2026-11-29 |
| D12 | Ethics: same rules as Project 01 (aggregates only, cells < 10 runners suppressed, no named runners, no redistribution of raw records, individual predictions never leave the pipeline) | 2026-11-29 |
| D13 | Project 01 blinding, until the Project 01 analysis plan is frozen by a git tag (`p01-analysis-plan-v1`) pushed to GitHub (its confirmatory H4 and H5 concern pacing and bunching over time on the same races): no prevalence series and no pacing metric by year or by edition; training editions (≤ 2019) reported only as aggregates by race (all training years pooled), by sex and by t20 decile; validation and test editions reported only as numbers of editions and runners and a yes/no "positive threshold reached" status (no number of positives, no prevalence, no distribution, no validity check); per-edition quantities used internally (peer medians, peer-group sizes) reported only as distributions pooled across editions. Allowed: counts of non-finishers per edition (no pacing metric of non-finishers by edition or year), and naming editions that fail a quality rule with only the rule applied (never a pace value). Amended 2026-11-29: lifting condition was "until Project 01 is pre-registered" | 2026-11-29 |
| D14 | Reuse of Project 01 (option B): P01 cleaning and pacing-usability code (P01 D10–D29) vendored unchanged in `src/wall/p01/` from P01 commit `48226a2`, rules copied verbatim to `config/p01_rules.yaml`; only I/O adapted. Parity verified in F1: keys and all 83 columns identical to P01 `results_core.parquet` (3,425,343 rows, 131 editions, 118 D16 editions) | 2026-11-29 |
| D15 | Smyth accumulation: qualifying segments (s ≥ 0.25) are cumulated across the considered segments, not required to be contiguous, as in Smyth (2021); s = 0.25 exactly qualifies | 2026-11-29 |
| D16 | `wall_smyth20` must equal Project 01 `sustained_slowdown` row by row on the core sample (verified in F1: 3,285,448 rows, 0 mismatches) | 2026-11-29 |
| D17 | Mixture threshold (§4.5 step 4): one two-component Gaussian mixture on log(1 + M_i), pooled over all training editions; δ = exp(m*) − 1 where m* is the point between the two component means at which the collapse posterior equals 0.5; BIC of 2 vs 3 components reported; if no crossing exists between the means or the fit is degenerate, δ = 0.25 and the label is flagged | 2026-11-29 |
| D18 | Peer groups (§4.5 step 1): per edition, the largest q ∈ {10, 5, 4} quantiles of t20 such that every group has ≥ 200 runners; peer medians computed on `pace_ok_full` rows. If no q ∈ {10, 5, 4} gives ≥ 200 runners per group, the edition is excluded from peer-relative labels (`wall_v2`, `wall_rel`) and named | 2026-11-29 |
| D19 | `wall_felt` renamed `wall_felt30`: segment 30–35 or 35–40 ≥ 7.3 % slower than the mean of the other full 5 km segments (0–5 included; 40–finish excluded from both sides) | 2026-11-29 |
| D20 | Sample scope (F1). Main analyses (training, validation, test, leave-one-race-out) use the 9 core races only. Secondary external validation on non-core editions passing D16, with: (a) a race mapping table resolving duplicate city keys; (b) the 11 non-core D16 editions with an unverified timing basis (P01 D25 class `inconclusive` or `gun_suspected`) excluded; (c) a cold-start model without age features, compared with the same no-age model on the core test set; (d) only non-core editions of the test period (2023–2026) serve as external test, other non-core editions are not used. Spain: Madrid is included in the external validation (amended 2026-11-29, checkpoint 2): the reasons for P01 D18 (pre-2017 window too short for P01 H2, Spanish-language Trends keywords) do not apply to Project 06; Spanish races follow the same rules as every other non-core race (D16, verified timing basis, test period 2023–2026), so Valencia, with no test-period D16 edition, contributes nothing. Editions of 2020 belong to no period and stay out of every analysis | 2026-11-29 |
| D21 | D13 lifted as of 2026-11-29: the Project 01 analysis plan is frozen by the git tag `p01-analysis-plan-v1`, pushed to GitHub (repository `marathon-performance-paradox`, commit `2a39b43`). The D13 aggregation rules no longer apply from checkpoint 2 onwards; breakdowns by year or edition are allowed, subject to D12 (cells < 10 suppressed). Still in force (they never came from D13), as clarified at checkpoint 2: data-quality checks (coverage, F12 selection, counts) are allowed on every period; label-parameter estimation (δ, γ, peer-group rules) and label validity checks (V1–V6) use training editions (≤ 2019) only; no model performance outside training editions during the feasibility study | 2026-11-29 |
| D22 | Non-finishers (F2): sub-studies B, B′ and the bound-based fallback of §5 are dropped. The release has 22 core rows with a valid 20 km split and no finish (0 in 127 of 131 core editions) and no starter counts. All analyses are conditional on finishing (sub-study A), reported as a limitation (§5, §11). H6 is kept in §2, declared "not testable (no non-finisher data)" | 2026-11-29 |
| D23 | `wall_felt30` is a descriptive measure only: prevalence and validity checks V1–V6 are reported, but it is not a model target and not part of the threshold surface (§4.4). Reason (F3): 70.9 % of training runners qualify; it describes a common felt slowdown, not a collapse | 2026-11-29 |
| D24 | Missing published sex (validated at the plan freeze, analysis plan v1 §2): main analyses exclude rows without published M/F sex (missing or X) in every period (training, validation, test, external): 10,006 test rows (9,221 missing, 785 X), 85.0 % of them (8,502) in Berlin 2024, Chicago 2024 and Berlin 2025; sex is never inferred. Robustness: a cold-start model without the sex feature, fitted on the same training rows, evaluated on all rows. The concentration in the three editions is reported with the test results (corrected by D29: X rows included in the rule and in the count) | 2026-11-29 |
| D25 | The D17 mixture assumption (two populations) is not met on training editions: the distribution of log(1 + M) is unimodal with a long right tail, BIC prefers 3 components, and the 3-component model yields no δ. The mixture-derived δ = 0.1054 is therefore not interpreted as a boundary between normal fade and collapse. The D17 fallback is applied: δ = 0.25, γ = 0.125 (interpretation: 25 % slower than peers who reached 20 km at the same time, on the same day and segment). Decision based on distributional diagnostics only, never on predictive performance. The unimodality is reported as a finding (late excess slowdown is a continuum). Added robustness: `wall_v2` threshold grid δ ∈ {0.10, 0.1054, 0.15, 0.20, 0.25, 0.30} with γ = δ/2. The soft label π and its sensitivity analysis are dropped | 2026-11-29 |
| D26 | History features use only marathons strictly earlier than the current race: an earlier race date when both dates are known; when a date is missing, only races of a strictly earlier calendar year count | 2026-11-29 |
| D27 | The F8 prevalence shift of `wall_smyth30` between training/validation (31.4 % / 31.8 %) and test (24.9 %) was seen during feasibility. It does not change any design choice: recalibration stays fitted on validation editions only, no test-based adjustment; the expected miscalibration on test is reported as a result (H4). No further label statistic on test editions before the frozen models are evaluated | 2026-11-29 |
| D28 | Adoption of the frozen analysis plan v1 (`research/analysis_plan_v1.md`), which prevails where it is more specific than this protocol. Deviations from §6: (a) year and the COVID-era flag are not features (the flag is constant in training; a year term would force extrapolation to test years); (b) `age_band_common` replaces `age_band_race` in pooled models (race-specific grids); (c) the field-at-20-km features (percentile rank of t20 within edition × sex, edition median drift) are kept in the main models, labelled "field context", with a robustness analysis without them. Protocol version 1.0 | 2026-11-29 |
| D29 | Corrections of analysis plan v1 before the tag (consistency check `research/plan_consistency_check.md`). C1: year, COVID-era flag and `age_band_race` stay in the feature registry flagged "not a model feature (D28)" and are rejected as model inputs. C2: implicit goal = signed distance in minutes from t20 × 42.195 / 20 to the nearest target in {2:30, …, 6:00}, clipped to [−15, +15]. C3: complete cold-start cases: rows without `age_band_common` are excluded from models using the age band (154 training, 71 test rows; plan §2). C4: D24 covers missing and X sex (10,006 test rows, 85.0 % in Berlin 2024, Chicago 2024, Berlin 2025). C5: the robustness "Platt fitted on 2022 only" is removed (§8). A1: H2 population inside the main test set (without New York 2026). A2: final M2 refitted on all training editions with the rounded mean best iteration of the 5 folds. A3: natural splines (4 df) for the t20 percentile rank and the implicit goal; linear edition median drift. A4: external editions outside [0.0, 19.1] °C flagged (Singapore 2025, Stockholm 2024). A5: field-context features computed on the model's rows. A6: previous wall for primary labels only. A7: typology descriptive only. A8: no-sex robustness model fitted on the main training rows. A9: test-edition V2–V4 only after test evaluation. N1 (second consistency pass): C3 applies only to models using the age band; the external validation keeps 18 editions and 315,356 runners (D24 only), and the core no-age comparison model is scored on the main test set (after D24 and C3). The plan moves to `research/analysis_plan_v1.md` | 2026-11-29 |
| D30 | Modelling-phase clarifications of analysis plan v1 (session 2, step 0, before any model is fitted on the real labels; approved by the user with one modification, f). (a) M2-H: the same random search as M2 (20 configurations, seed 20261129, 5 GroupKFold folds by edition, early stopping) is rerun on training runners with history. (b) M3: hyperparameters of the M2 configuration selected for `wall_smyth30` (S is the continuous version of the Smyth slowdown, same base pace); number of trees per τ by the M2 rule (5 folds, early stopping on the quantile loss, rounded mean best iteration); crossing quantiles are rearranged (sorted) before interpolation. (c) M1 and M1-H: same C grid {0.01, 0.1, 1, 10}, chosen separately for each model and label. (d) M2 early stopping uses the held-out fold of each GroupKFold split; the fold log loss is taken at the best iteration (plan §5, literal reading). (e) Clarification of A5: field-context features are computed on the main model sample after D24 and D29, so a runner has the same values in M1 and M1-H. (f) M1-H: continuous history features (best earlier finish, previous finish, over-ambition, years since the previous marathon) get natural cubic splines with 4 df, like the continuous cold-start features, so history is not disadvantaged in H2; the number of earlier marathons stays linear, capped at the training 99th percentile (fitted inside folds; training p99 = 11, max = 32); previous walls and missing-value indicators enter as indicators. (g) H5: one fit per cell (12 threshold-surface cells, 6 δ-grid cells), with the C selected for M1 `wall_smyth30` (surface) and M1 `wall_v2` (δ grid). (h) Leave-one-race-out and external validation: no new tuning; C of M1 and configuration and number of trees of M2 of the same label. (i) External-validation models (no age, no race): fitted on training rows after D24 without the complete-case rule C3 (N1), i.e. 154 more rows than the main training set | 2026-11-30 |
| D31 | Top-10 % risk thresholds for the effect sizes (session 2, step 2, approved by the user after the validation run and before the models were frozen). Plan v1 §5-§6 fixes the thresholds on validation editions without naming the population for H2. H2 effect size (share of walls captured in the top 10 % predicted risk): M1 and M1-H both use the thresholds fixed on validation runners with history (the H2 population), so both models flag 10 % of the same runners. H1 effect size: thresholds fixed on all validation runners. Values: models/thresholds_top10.json (hashed in models/manifest.json) | 2026-11-30 |
| D32 | Test-evaluation clarifications of analysis plan v1 (session 3, approved by the user before any test metric was computed). (a) Confirmatory bootstrap: 2,000 resamples of the 25 main test editions (seed 20261129), the same resamples for both models compared (restricted to runners with history for H2); 95 % CI = 2.5 and 97.5 percentiles; raw p = 2 x share of resamples with delta <= 0, capped at 1; Holm over the 4 tests; supported = Holm p < 0.05 and observed delta > 0. (a-prime) Every PR-AUC of the test (confirmatory, exploratory, external, bootstrap) is the average precision of sklearn.metrics.average_precision_score (step sum, no interpolation), the function used at validation; bootstrap resamples enter as sample weights (number of draws of the edition). (b) Effect sizes: CI for delta PR-AUC (plan) and, descriptively, for delta ROC-AUC and delta share of walls captured; a runner is flagged if score >= the frozen validation threshold (M2, M2-H after Platt; H1 all-runner thresholds, H2 history thresholds, D31). (c) H3 with the same bootstrap, descriptive (no p-value), little gain = delta < 0.02; per-race metrics of every model for the 8 test races, M1-H and M2-H on runners with history. (d) H4a: O/E per main test edition (25) for B0, B1, M1, M2 raw and after Platt (all runners) and M1-H, M2-H after Platt (runners with history); Spearman rho with start temperature per model and label; Berlin 2025 (19.8 C, outside the training range) flagged and rho also given without it. (e) H5: each grid model on its own test cell: prevalence, PR-AUC / prevalence, calibration slope, plus ROC-AUC. (f) M3: coverage and pinball loss per tau; P(S > s) for s in {0, 0.05, ..., 0.50}: mean predicted vs observed share, overall and by predicted-risk decile; P(S > 0.25) vs wall_smyth30 (PR-AUC, ROC-AUC). (g) B2 self-diagnosis: PR-AUC, ROC-AUC, share of walls captured at the frozen threshold (drift >= 1.125), observed wall rate by drift band (< 0.98, 0.98-1.00, 1.00-1.02, 1.02-1.05, 1.05-1.10, >= 1.10), cells < 10 suppressed. (h) Decision curves (net benefit): B1, M1, M2 after Platt, treat all, treat none (M1-H, M2-H on runners with history); threshold probabilities 0.05-0.60 by 0.01 (wall_smyth30), 0.01-0.20 by 0.005 (wall_v2). (i) External validation: labels recomputed with the frozen labels.yaml on each external edition pacing sample; M2 without age and race reported without Platt (Platt parameters belong to the main M2); compared with the same models on the main core test set; pooled with and without Singapore 2025 and Stockholm 2024, and these two separately. (j) Interpretation: TreeSHAP on M2 (log-odds scale, before Platt) on 100,000 main test runners drawn with seed 20261129 (same sample for both labels); blocks pacing (4 paces, drift, CV), level (t20, rank of t20, implicit-goal gap), demographics (sex, age band), conditions and field (temperature, edition median drift), race; M1: exact additive contributions on the logit scale relative to the sample mean, by block, each interaction term split equally between the blocks of its two features; M1 average marginal effects on the probability scale (central finite difference of +/- 0.1 SD per SD for continuous features, discrete change vs the reference level for categorical); same story = Spearman correlation of the block rankings of M1 and M2 and same top block, and same sign of the M1 marginal effect and of the M2 correlation (feature value, SHAP value) for each continuous feature. (k) H7: V2-V4 recomputed with the F6 code on all labelled test editions with the F6 training rules (no D24 filter), same 5 labels; V2 climb segments of races absent from the test (Marine Corps) skipped; V3 without New York 2026 (no temperature); V4 on consecutive pairs within test editions. (l) Per-runner predictions in data/predictions/ (gitignored); determinism checked by running the pass twice and comparing the SHA-256 of every output table | 2026-11-30 |
| D33 | Same-size "top 10 %" capture (session 3, approved by the user on 2026-11-30 **after seeing the test results**; post-hoc, descriptive). At the frozen validation thresholds (D32 b, pre-specified result, kept and reported), the share of test runners flagged differs from 10 % (for `wall_smyth30`: M1 2.6 %, B1 12.2 %), because the prevalence of `wall_smyth30` is lower in test (24.7 %) than in validation (31.8 %). Added: for each model (B1, B2, M1, M2 after Platt on all runners; the same plus M1-H, M2-H on runners with history), share of walls captured by the 10 % of test runners with the highest score; ties at the boundary counted fractionally (expected value under random tie-breaking); 95 % CI from the same 2,000 edition resamples (seed 20261129), the top 10 % being recomputed within each resample; differences for the confirmatory and H3 pairs, without p-value. Code `wall.evaluate_d33`; tables `test_d33_top10_capture.csv`, `test_d33_comparisons.csv` | 2026-11-30 |
| D34 | Descriptive follow-ups of the test results (session 3, approved by the user on 2026-11-30 **after seeing the test results**; post-hoc, no model used or refitted, no p-value used for a claim). (a) H7 heat: for `wall_v2` and `wall_rel` (`wall_smyth30` alongside for reference), wall rate and start temperature per test edition from the same frame as the H7 pass (D32 k), Spearman rho without Berlin 2025 and the range of rho when each edition is left out in turn, plus a figure of wall rate vs temperature per edition: does one hot edition, or two, carry the correlation? (b) H7 course (V2): for each label and each climb segment present in the test (Boston 25-30 and 30-35, New York 20-25 and 35-40; Marine Corps has no test edition), test ratio next to the training ratio (F6); replicated = both ratios on the same side of 1, not applicable where no onset is possible for the label. (c) Agreement between models: share of the runners in the top 10 % of M1 who are also in the top 10 % of M2 (all runners), and of M1-H vs M2-H (runners with history), per label, from the saved predictions; chance = 10 %; M1 vs M2 on runners with history and the Spearman correlation of the two scores given alongside. The SHAP section of notebook 02 is reworded according to the result. Also approved: the D33 tie rule (ties at the boundary counted fractionally). Code `wall.evaluate_d34`; tables `test_d34_*.csv` | 2026-11-30 |
| D35 | Robustness analyses of plan v1 §8 (session 4, pre-specified; approved by the user on 2026-11-30 with modifications b-prime and c-prime). Robustness models are trained on training rows only, recalibrated (M2, M2-H: Platt on validation) and checked with the leakage alarm on validation, frozen in `models/robustness/manifest.json` and the tag `p06-robustness-frozen`, then evaluated once on the test editions (run twice, hashes compared). (a) No new hyperparameter search: M1 C = 10 (both labels), M1-H C = 0.1 (`wall_smyth30`) and 10 (`wall_v2`); M2 configuration 8 with 396 trees (`wall_smyth30`) and configuration 0 with 374 trees (`wall_v2`); M2-H configuration 5 with 294 trees and configuration 0 with 156 trees; R6 and R7 use the `wall_v2` settings; R4 keeps the same number of trees; BLAS threads of the logistic regression capped at 4. (b-prime) R1 (no sex): the sex feature is removed and the t20 percentile rank within edition x sex is replaced by the t20 percentile rank within edition (all sexes, computed on the frame's rows); the sex x t20 interaction of M1 goes with the sex feature; trained on the main training rows; compared with B1 without sex (age band x within-edition t20 decile, fallback decile); evaluated on the main test rows plus rows with missing or X sex (D29 kept). (c-prime) R3 (no field context): t20 percentile rank and edition median drift removed (M1 has no linear block left); compared with a B1 whose t20 deciles are fixed cut points computed once on all training rows. R2 (no temperature): the drift x temperature interaction of M1 goes with the temperature feature; evaluated on the main test set plus New York 2026. (d) A B1 is refitted when its data change: R1 (no sex), R3 (fixed deciles), R4 (no Boston), R6 and R7 (new labels). (e) R5: history from `link_robust` (high_elite, high, medium, medium_variant: the Project 01 robustness link set) for the rows and the universe; M1-H and M2-H refitted on the enlarged training history population; H2 = M1-H (R5) vs main M1 on the enlarged test H2 population. (f) R6: the D18 peer-group rule applied within edition x sex (M, F), rows without a valid group excluded from the label; peer medians, excess slowdown and wall_v2 recomputed with the frozen delta and gamma. R7: wall_v2 recomputed from the frozen excess slowdowns with gamma = delta/4 and gamma = delta. (g) R6 and R7 concern `wall_v2` only, R8 M2 only (monotone increasing constraint on the drift 15-20 / 5-10); R1-R5, R8 and R9 cover both labels. (h) Comparisons: H1 (M1 vs B1) wherever M1 is refitted; H2 (M1-H vs M1) for R4, R5 and R9; R8: constrained M2 vs main M2 and vs M1; each next to the main result on the same subset (R4, R9) or on the main test set. (i) Delta PR-AUC (sklearn average precision) with edition-bootstrap 95 % CI (2,000 resamples, seed 20261129, percentile), no p-value; "conclusion holds" = same sign and CI excluding 0; top-10 % capture as in D33 (fractional ties) with CI; calibration slope and O/E (M2 after Platt); delta ROC-AUC as a point estimate only. (j) R9: test runners whose person (main link) appears in a training row of the main sample are removed; runners without a link are kept. (k) `wall.evaluate_robustness` requires, besides the main guard, the tag `p06-robustness-frozen` and an intact `models/robustness/manifest.json`. Night chain approved by the user: the tag is created only if no training task failed, the main manifest is intact and no leakage alarm fired | 2026-11-30 |
| D36 | Subgroup analyses (session 4, step 3; defined in the session-4 instructions, not published, **added after seeing the test results**, purely descriptive, no verdict). From the saved predictions of the main models (no refit): M1, M2 (after Platt) on all main test runners, M1-H, M2-H (after Platt) on runners with history; subgroups by sex (M, F), `age_band_common`, within-edition t20 decile (B1 definition, 0 = fastest) and race. Per subgroup, model and label: runners, walls, prevalence, PR-AUC, PR-AUC / prevalence, share of walls captured by the subgroup's own top 10 % (D33 rule), calibration slope and O/E; edition-bootstrap 95 % CI (2,000 resamples, seed 20261129) for PR-AUC and the capture. A cell is suppressed when it has fewer than 10 runners with or without a wall. Code `wall.subgroups`; table `test_d36_subgroups.csv` | 2026-11-30 |
| D36 addendum | Reading convention for subgroup calibration (**chosen after seeing the D36 results**, descriptive, approved by the user). Each reported cell is set against the whole-population test calibration of the same model x label (M1, M1-H raw; M2, M2-H after Platt): residual intercept = cell intercept - global intercept, slope ratio = cell slope / global slope. A cell has an *own miscalibration* when \|residual intercept\| >= 0.1 or the slope ratio is outside 0.8-1.2 (the plan's thresholds applied to the residual). First-order reading on the logit scale (calibration-in-the-large is not exactly additive across groups), not a test. The cells still miscalibrated once M1 (not recalibrated) and the global offset are set aside are the M2 / M2-H cells with an own miscalibration. Code `wall.calibration_d36`; tables `test_d36_calibration.csv`, `test_d36_calibration_summary.csv` | 2026-12-01 |
| D37 | Complementary checks **decided after the independent review** (`research/review/independent_review.md`, 2026-12-01), declared as post hoc, approved by the user before any of them was computed. New small models, same discipline as session 4: C of the main models (no search), training rows for fitting, validation for the leakage alarm only, frozen in `models/posthoc/manifest.json` and the tag `p06-posthoc-frozen` (created automatically only if no task failed, the main and robustness manifests are intact and no leakage alarm is raised), then one test evaluation run twice with hash comparison. (a) **P2a, H2 without 2020 in the history** (review I1): history rebuilt with the 2020 results removed from the universe of earlier races; M1-H retrained (same C); H2-a and H2-b = P2a M1-H vs main M1 on the runners whose 2020-free history is non-empty. (b) **P2b, H2 compatible with real time** (review B1): M1-H without the field-context features (t20 rank within edition × sex, edition median drift) vs the frozen R3 M1 (no field context), on runners with history. (c) **P2c, attribution ablation** (review I5): M1 on the four 0–20 km paces, drift, CV, t20, sex and age band only (no rank, field drift, goal gap, temperature or race; the sex × t20 interaction kept, drift × temperature dropped with temperature) vs main B1, H1-a and H1-b. Reported: Δ PR-AUC with the edition-bootstrap 95 % CI (2,000 resamples, seed 20261129), no p-value, with the main result alongside. Code `wall.posthoc`, `wall.run_posthoc`, `wall.evaluate_posthoc`; tables `posthoc_*.csv` | 2026-12-01 |
| D38 | Publication cleanup, approved by the user on 2026-12-14 (after all results; it changes no result, only what is published). (a) **Secondary suppression**: beyond D12, no count of 1 to 9 runners may be derivable from published cells, by the gap between two nested counts, by a published total minus published cells, by sums published as margins, or by a text naming the suppressed cells with their total. **Scope of D12 and of this rule**: counts of people or of race results defined by an attribute or an outcome (sex, non-finish, wall label, history, etc.); not data-quality control counts (rows, rows usable for pacing, parsing failures), which are exempt through a closed list in the code (`wall.privacy.QA_COLUMNS`), so `ext_editions` is published unmasked. Applied by `wall.privacy` (also called by the table writers) and checked on every tracked table by `tests/test_public_schema.py`: `f12_missing_sex_by_edition` (rows without sex among all finishers masked in 4 editions), `f2_nonfinishers_core_by_edition` (one more edition masked), `posthoc_test_populations` and `posthoc_test_metrics` (positives and prevalence of P2a `wall_v2`); F2 and F12 notes reworded. `posthoc_determinism.json` keeps the hashes of the tables written by the original runs, before this masking. (b) **Race results, not runners**: a count pooled over several editions counts race results, since one person can finish several editions; plan v1 §9 and the frozen tables say "runners" for these counts and are not changed, the Data Card states the convention. | 2026-12-14 |
| D39 | History rewritten before publication, approved by the user on 2026-12-14 (no result changed). Reason: the history held personal information and working files, and older versions of the files masked by D38 still showed the derivable small counts. With `git filter-repo` on a mirror clone: (a) the instructions file for the AI assistant and the session prompts removed from every commit; (b) author, committer and tagger identity rewritten to the author's GitHub no-reply address; (c) replacement rules for user paths and an organisation name (nothing left to replace once (a) was applied); (d) the D38 masking applied to every historical version of the files concerned (F12 and F2 tables and notes, post-hoc tables and report, public outputs schema: 11 file versions). Kept identical: every commit (79, none dropped), commit and tag messages (including the commit identifiers they quote), commit dates, the names, messages and dates of the four freeze tags, and the model manifests, run metadata, reports and reviews, which keep the commit identifiers of the original history (the guard requires each manifest to equal its version at the tag); the table below maps them. `outputs/tables/posthoc_determinism.json` is at no freeze tag; from the commit that records the D37 results onwards, its hashes are those of the post-hoc tables written by the original runs, before the D38 masking, so they do not match the masked tables of the rewritten history. The original repository, with its tags pushed at their original dates, is kept private as an archive and is available on request. | 2026-12-14 |
| D40 | Post-hoc determinism record after the D38 masking (session 8, approved by the user on 2026-12-14; no result changed). `outputs/tables/posthoc_determinism.json` now lists under `files` the SHA-256 of the published, masked post-hoc tables, which is what a replay writes (`wall.evaluate_posthoc` applies `wall.privacy` before writing); the fingerprints of the original runs of 2026-12-01 are kept under `pre_d38` for the record. `wall.verify` leaves out only that key of that file (`HISTORICAL_KEYS`), so a faithful replay is reported as identical instead of differing. Tests in `tests/test_verify.py`. The file exists at no freeze tag. | 2026-12-14 |
| D41 | Publication of the guided tour (session 8, approved by the user on 2026-12-14; no result changed). The guide written for non-specialists (Word, version 4) is published in `docs/guide/` as Word and PDF under CC BY 4.0, after an external review checked against the code and tables: interpretations narrowed (capture measured with these models and this flagging budget; H1 and H2 compare complete pipelines; D37 exploratory; hill ratios close to 1 without interval; heat association stronger on test; time-cost figures are median gaps to a constructed reference; Holm-adjusted p-value as the decision rule; tuning-fold dependence not measured; calibration conventions stated), method descriptions corrected (edition criteria, pacing usability, boosted-tree leaves, leave-one-race-out settings, history ties), figures 5 and 6 corrected and figure 8 updated from Notebook 00, references updated (Pace Notes DOI, tag v1.0.0, decisions D38 to D41, CI matrix, race results, AI review sessions). The figures marked as illustrations are invented by design. The working record of every change stays local. | 2026-12-14 |

### D39 — Commit identifiers before and after the history rewrite

Every commit identifier quoted in the repository (documents, manifests, run metadata, reviews) and the four freeze tags. Identifiers of the original history, on the left, are those written in the files.

| Original | Rewritten | Tag | Date | Commit |
|---|---|---|---|---|
| `3a1cefc72ea9f1e3060d49f63b6bcc4ca9e66578` | `3351d832dcb398edba8219b7417531cdcae8cb7d` |  | 2026-11-29 | Add F8 split counts, F9 history coverage and F10 weather coverage |
| `fe4557de8c8402a2023f2b3989e4b2be51102b84` | `b2f10e09b2be9ec4a90c950f1ecc38db5d319c82` | `p06-analysis-plan-v1` | 2026-11-29 | Resolve N1, rerun F13/F14 with final features, close consistency check |
| `d38b8df1834af55b89903f8b18b0e880f1ad47a1` | `167d9d1536b47f214cef2ca81cd5ebc81d9ce08c` |  | 2026-11-30 | Add step 2 validation: Platt, top-10 % thresholds, leakage alarm, report, notebook 01 |
| `e11fb50f817efefcbe75089cb8d2ca016600edf4` | `650e576d7c7ee77deeafc1f9b6eaefb6f152b276` | `p06-models-frozen` | 2026-11-30 | Record D31 and mark cross-edition Platt as an extra diagnostic |
| `83e688e25fd916210570fea5a24ff23226bb0a39` | `b395ec9abd23dc7fc2ffb39fb2c42e806dc80708` |  | 2026-11-30 | Add the single test evaluation (wall.evaluate_test) and its helpers (D32) |
| `cfed9a92ab269ed645d60a553fdf391d8c002d6e` | `8e761039adb62946ef18124959daeb5b13f164dd` |  | 2026-11-30 | Record the single test evaluation results (session 3, stop 1) |
| `4c340cc4e331fce88dcaa76f7d6ba1a283bdc5d9` | `02705e09a5a0414f3d6f412fa0864ba2e6491d97` |  | 2026-11-30 | Add the session 4 robustness chain (D35) and the D36 subgroups |
| `dde635966fdc2d3f650851bad663089a7e697eeb` | `6a7ef3c8fd8c83fd5a253691d844c82a8854dcc9` | `p06-robustness-frozen` | 2026-11-30 | Freeze the robustness models (session 4, D35) |
| `8023f953559f40bd0c664fe72882625977553b47` | `3b458db0f88baa3150e83c8436bc7635a6f181ab` |  | 2026-12-01 | Fix the YAML syntax of the test workflow |
| `82f7025beb5a8a4c3c6559f31f099cea80989f87` | `37ef0935c54a6827543bbe524e9f243f89b80d63` |  | 2026-12-01 | Add the independent review report and the wording rules it led to |
| `1d52a093e4bb693ce4786dae4bba53f9f39f191c` | `8301efa21ba15dc66f081ba7243e2017ba6b302e` |  | 2026-12-01 | Add the D37 post-hoc chain and bind each manifest to its freeze tag |
| `0106b262b6a96593942845ac2113ad8e031d1423` | `7fcc3e4dab3f2e0aae87050489f26ed16c24baeb` |  | 2026-12-01 | Record D37 (post-hoc checks after the independent review) before computing them |
| `b84f9a404e061d85fbf9db2498e884cee1f5851d` | `e9478f325526443b64ed992d0d3cfd08f6dfa8f0` | `p06-posthoc-frozen` | 2026-12-01 | Freeze the D37 post-hoc models |
| `98b9938d0d5aa62a3b9629b7eb5394d92345d8ff` | `be2c3d4e9be16760264f201ea6394f68e1a82b72` |  | 2026-12-01 | Record the D37 results and apply the wording rules of the independent review |
| `6ca1070ab3c77fa9327ffd4cfad9b435872e2727` | `be9aa5e7b6618c104d45411a400faf8cbcbc5a0f` |  | 2026-12-01 | Apply the review wording to notebook 00 and the feasibility passages |
| `ed05249f5444cf942cbe4f63ceec6214f5865f2b` | `d57010be8e5d057792a1deca79dd75da33d6f041` |  | 2026-12-01 | Align the feasibility notes and address the minor review findings M1-M4 |
| `7ba54c7935f001200d65e7636333f03b39706976` | `0b75a2089c6455eaa21300054d06b10f18b44cc0` |  | 2026-12-01 | Publish the run metadata of the frozen computations and fix the tuning period |
| `9c494451a1f31f91ae4ec6501dba6c5725c41a40` | `bfc2b46cbefa21e6b5f6962996363f58aa968067` |  | 2026-12-01 | Update the response to the review: I3 and I4 |
| `341ba210f514b4abc0e0a3228d40533f845c55e5` | `2f1e9b10c9cfbaff014855fdfee6a08928975ea1` |  | 2026-12-01 | Address the second independent review |
| `64fa7f543ea7a3e1ec2ab09a507eaff32fc68607` | `6c433d999dd9241e7e9447cd30f27daea158c214` |  | 2026-12-01 | Add the schema of the public outputs and the figure export for review (M4) |
| `76b77de77e9644db80c9e2c08515cbd272800906` | `3289e6ede9f83539144b637c99f27836e9c5e48e` |  | 2026-12-01 | Correct the figure labels after the visual review |
| `dcb55aa2ab3037744304e2d0ca166c58029b414e` | `f66321da96f4ec45a749bd13564ee1228c02e07a` |  | 2026-12-14 | Suppress counts derivable by difference (D38, block A) |
| `c8cd39f8a38b38082e83cfde85200c85856b3901` | `8616c0db1060aec30ba3f0c9271616428c8cb4a2` |  | 2026-12-14 | Remove local working files and user paths from the repository (block B) |
| `be0e78aa2acd0b8ebb78a28fc3feb5533de2a6dc` | `8e4504eae6e5a25902e3950b89c9b3a176796afc` |  | 2026-12-14 | Make model-hash differences informative and ignore run times in wall.verify (block C) |
| `07503bac1241340c0b60d3efbdd48fabb461f42e` | `ef887eea0c9fda4377f45df512f99058b880ab8f` |  | 2026-12-14 | Push only on request and read boolean environment variables in one way (block D) |
| `fb871523d7d87c56a17ee0588f05981060895d3e` | `487a64b1ddc66f2366e0d662c66dc2c2211397c4` |  | 2026-12-14 | Add licences, citation file and package metadata; test Python 3.12 and Windows (block E) |
| `8a7badd9bcc48a53be637306cb211da47a9091ba` | `3d7995091b214506f6ef315fe7a85d906723c6a5` |  | 2026-12-14 | Bring documents in line with decisions already taken and count race results (block F) |

Done: single evaluation of the frozen models on the test editions (2026-11-30, `research/modelling/test_report.md`), under analysis plan v1 with the clarifications D30-D32, plus the post-hoc D33 and D34.

**Deviations and conventions recorded after the independent review (2026-12-01).** Found by the review (`research/review/independent_review.md`) or while answering it; recorded as facts, no model or existing result changed. Response: `research/review/response_to_review.md`.
- **History used the 2020 results (deviation, review I1).** D20 keeps the 2020 editions out of every analysis, but the history universe of validation and test rows (`wall.matrices.build_frames`, `wall.robustness.robust_history`) kept the 2020 results of the extended release: 6,386 rows, 3,705 with a main link (4 races: Dubai, Warsaw, Austin, The Woodlands). Training rows (≤ 2019) cannot use them as earlier races. Without 2020, 445 validation rows and 771 main test rows change their count of earlier races (405 and 710 in the review's count; the difference comes from the same-date ties below) and 109 validation and 82 test rows lose their history (D37 P2a, which measures the strictly 2020-free H2). The exclusion was meant for 2020 as an *analysis* period; its extension to the history universe was never decided, so the implemented scope is a deviation, in place since session 2 (2026-11-29).
- **Same-date ties in the history counts (found while answering I1).** When a person has two earlier results on the same date, the count of earlier races depends on the unstable sort order: removing unrelated rows changes it by ±1 for 207 training rows (0.04 %). Not corrected (frozen models); D37 P2a is affected in the same way.
- **B2 threshold (review I2).** D32 g quotes the drift threshold of B2 as 1.125; the code applies the exact frozen validation quantile of the all-runner cohort, 1.1251996278762817 (`models/thresholds_top10.json`). With it B2 flags 52,226 test runners (13.38 % and 8.77 % of the walls captured); the rounded 1.125 would flag 52,395 (13.42 %, 8.80 %). The reported numbers use the exact quantile.
- **M3 tails (review I2).** Scoring convention, not part of D30 b: P(S > s) is obtained by monotone interpolation between the fitted quantiles τ = 0.50–0.95 and clamped to 0.05–0.50 outside them (`wall.test_eval`), so it cannot exceed 0.50 (at S = 0 the mean score is 0.500 against 0.891 observed).
- **H7 replication rule (review I2).** "Replicated" = same sign and same side of p = 0.05 in training and test (V3) or same side of 1 (V2): a descriptive flag chosen when the test report was written (session 3, 2026-11-30), not pre-specified. A difference in significance between periods does not establish a difference between correlations; reports give the correlations themselves.
- **Limits of the tuning folds (review I4, no recalculation).** History features were built once before the GroupKFold split of the training editions: per fold, 53,390–72,936 fitting rows (`wall_v2`, review count) use an earlier labelled race from an edition held out in that fold. These are strictly earlier results, but the held-out edition's outcomes enter the fold fit through them, which weakens the reading of the tuning scores as independent edition validation. The LightGBM integer category vocabulary was built on all training editions (no target information). Neither moves a 2023–2026 record into any fit. Future designs: forward-by-edition tuning, previous-wall labels from held-out editions masked, category levels derived within each fold.

- **Tie rule of the D34 top-list overlap (review M1, documented, no recalculation).** D34 c takes the top k = round(10 % × n) runners of each model by score, ties at the boundary broken by the stable row order (`wall.test_eval.top_overlap`), whereas D33 counts the boundary score block fractionally. In the four headline comparisons (M1/M2 and M1-H/M2-H, both labels), the boundary score block held a single runner in each model, so the rule does not affect the reported overlaps. ROC-AUC counts a tie as half a pair (glossaries of notebooks 01 and 02).
- **Code edited during the first D37 evaluation run (2026-12-01).** While `wall.evaluate_posthoc` was running its first pass (15:49–16:10, Chicago time), `src/wall/run_posthoc.py` and `src/wall/run_robustness.py` were edited to route the git pushes through a new `push()` helper (skipped when `WALL_NO_PUSH` is set). Only the push calls changed; no scoring, metric or data code was touched, and the evaluation subprocess only imports the scoring function of `run_posthoc`, which did not change. The second pass, started after the edit, gave identical SHA-256 for the 3 tables and the score file (`outputs/tables/posthoc_determinism.json`).
- **Wording of the feasibility passages updated (2026-12-01, after the review; no number changed).** §1 (context-aware definitions), §4.5 step 1 and outcome, and the V3 row now state what the peer normalisation removes by construction, the population-level scope of the "continuum" (finishers, 5 km splits; also how D25's "late excess slowdown is a continuum" is to be read), and the non-replication of the training heat pattern on the test editions. Notebook 00 updated in the same way (dated note at its top), regenerated by the new `scripts/build_notebook_00.py`.

**Recorded after the second independent review (2026-12-01; `research/review/second_review.md`).** No model and no existing result changed. Response: `research/review/response_to_review.md`.
- **Scope of "at 20 km".** In D1, D6, RQ1 and every summary, "at 20 km" means *using information recorded up to 20 km, evaluated retrospectively on finishers*: every model is evaluated on runners who finished with a complete pacing record, a population known only after the race, and the main models (and the B1 decile) use the whole field's 20 km splits. No result is a live prediction at the 20 km crossing. R3 and D37 P2b only show that the conclusions do not depend on the two whole-field inputs. The approved decision texts are kept; public documents use this wording.
- **Same-date ties in the history features, measured on the test runners (second review I-5).** Rebuilding the history of the 784,267 main test runners with the frozen code reproduces the frozen test frame exactly; with a stable, outcome-independent tie rule (results of a person on the same date ordered by their keys; `features.history_features(stable=True)`, never used by the frozen models), 95 runners (0.012 %; 0.036 % of the 261,100 with history) have at least one different history feature: number of earlier marathons 67, previous finish 65, best finish 28, over-ambition 28, years since last 0, previous walls fewer than 10 (suppressed), eligibility 0 (`outputs/tables/history_ties_test.csv`, `python -m wall.history_ties`). Below 0.1 % of the test runners: documented only, no rescoring of the frozen models (user decision of 2026-12-01).
- **Verification mode (second review B-3).** `WALL_VERIFY=1` (set by the chains' `--verify` flag) lets a disposable clone that holds the published tags replay the pipeline: the guard still requires the published tag and the local hashes, but reports instead of refusing a retrained manifest that differs from the one at its tag; the chains create no tag and make no commit or push. `python -m wall.verify` compares the local model hashes with the manifests at the tags and every public output with the committed version. In normal mode the guard is unchanged (tested).
- **Main determinism check (second review, step 3c).** `python -m wall.determinism` now compares only the tables written by both evaluation runs (those of the rerun folder), not the downstream post-hoc tables (D33, D34, D36) that share the `test_*.csv` prefix. The published `test_determinism.json` (26 tables, all identical) is unchanged.

**Erratum (typo, 2026-11-30).** The validation report (§5), notebook 01 and the stop-3 summary described the two validation editions warmer than any training edition (Chicago 2021, New York 2022) as *under*-predicted with O/E 0.68 (M1) and 0.84 (M2). Since O/E = observed / expected, O/E < 1 means fewer walls observed than predicted: these editions were *over*-predicted. Wording corrected in the validation report and notebook 01; no number, model or decision changes.

**Known deviation, identified before the test pass (2026-11-30).** For baseline B1 on runners with history, the validation step computed the t20 decile among runners with history only; the test pass computes it on the whole edition field, which is B1's definition. The frozen B1-history threshold (validation definition) is therefore applied to the field-based test score. Only descriptive B1-history results are affected; no confirmatory test uses B1 on runners with history (H2 compares M1-H with M1).

---

## 1. Motivation

"Hitting the wall" — a sudden, severe slowdown late in a marathon — is one of the most feared events in recreational running. Large-scale descriptive work has characterised who hits the wall, when, and at what cost (Smyth, 2021: more than 4 million race records). A predictive question remains open for the full marathon distance: **with only what is observable at 20 km, how well can we anticipate a collapse after 30 km, and how reliable are those probabilities on races and years the model has never seen?**

This study takes an approach complementary to the descriptive literature:

- **Predictive and out-of-sample:** calibrated probabilities evaluated on held-out editions and races, not associations in the full sample.
- **Context-aware definitions:** besides the established definition, a wall measured relative to runners in the same race, at the same level, on the same course segment — which removes, by construction, a slowdown shared by all peers in the same proportion (how far this covers course profile and weather is checked empirically: V2, V3).
- **Shape of the slowdown:** separating a progressive fade from an abrupt collapse.
- **Non-finishers:** planned as an explicit treatment of runners who stop after 20 km; not possible with this release (D22), so results are conditional on finishing.
- **The value of history:** how much a runner's past races add to race-day splits.

The closest predictive precedent is on the half marathon (Johansson, Atterfors & Lamm, 2023, Gothenburg Half Marathon, prediction at 10 km). This study extends the question to the marathon, with calibration and edition-level validation.

---

## 2. Research questions and hypotheses

Hypotheses marked **C** are confirmatory (fixed specification in the frozen analysis plan). Those marked **E** are exploratory and reported as such.

**RQ1.** From information recorded up to 20 km (evaluated retrospectively on finishers), how well can a late-race collapse be predicted, and are the predicted probabilities calibrated on unseen editions and races?
**RQ2.** How much does a runner's history add to race-day information?
**RQ3.** How do the answers depend on how the wall is defined (threshold, peer reference, shape of the slowdown; non-finishers not testable, D22)?

| ID | Type | Hypothesis |
|----|------|------------|
| H0 | descriptive | Consistency check: in our sample, `wall_smyth20` prevalence is higher for men than for women, of the same order as published figures (28 % vs 17 %, Smyth 2021). Not a test; a discrepancy is investigated and explained before modelling |
| H1 | C | A cold-start logistic regression (M1) achieves a higher PR-AUC than the demographic-prevalence baseline (B1) on the temporal holdout, for each primary label (`wall_smyth30`, `wall_v2`) |
| H2 | C | Among returning runners, the model with history achieves a higher PR-AUC than the cold-start model evaluated on the same runners, for each primary label |
| H3 | E | Gradient boosting (M2) adds little over the logistic regression (M1): ΔPR-AUC < 0.02 (threshold to be confirmed at the analysis-plan freeze) |
| H4 | E | Calibration of models trained on absolute definitions degrades on warm editions; peer-relative labels transfer more stably across races (leave-one-race-out) |
| H5 | E | Predictability varies with the severity of the slowdown (threshold surface, §4.4); no direction specified a priori |
| H6 | E | Including runners who stopped after 20 km changes estimated risk and model performance (sub-study B vs A, at both bounds). **Not testable (no non-finisher data)** — D22 |
| H7 | E | `wall_v2` shows better construct validity than `wall_smyth30` on the pre-specified checks (§4.6) |

Every hypothesis is falsifiable; null results are reportable findings.

---

## 3. Data

### 3.1 Source

Pace Notes public release `pace-notes-marathon-half-20261113-1113` (A. Kam), GitHub `koolkam00/pace-notes`, Figshare DOI 10.6084/m9.figshare.34858428.v3, **licence CC BY 4.0**. Schema audit and cleaning rules: Project 01 (`research/data_audit/`, Project 01 protocol §3–§4).

- Splits at 5, 10, 15, 20, 25, 30, 35, 40 km + finish; no 21.1 km split; `00:00:00` = missing split.
- Weather: `race_conditions` (Open-Meteo, modelled), start-hour temperature.
- Person links v5.1 (`high` / `high_elite` for main analyses, `medium` for robustness).

### 3.2 Samples

| Sample | Definition | Use |
|--------|------------|-----|
| Core finisher sample | Project 01 core: 9 races, 131 editions, after row cleaning | Reference for selection checks |
| Pacing sample (main) | Core editions passing the all-8-splits rule (Project 01 D16 + D20): 118 editions | Labels and models, sub-study A |
| External validation sample | Non-core editions passing the same rules and D16, timing basis verified, test period only (D20) | Secondary external validation, cold-start model without age |
| Non-finisher sample | Runners with a valid 20 km split and no finish time | Not used: 22 core rows (F2, D22) |
| Returning-runner sample | Pacing-sample runners with ≥ 1 earlier linked marathon in the release (high-confidence links) | Model with history |

---

## 4. Definitions of the wall

### 4.1 Notation

For runner *i*, split time *t_k* at km *k*; segment *k* runs from *k* to the next split (length *L_k* = 5 km, 2.195 km for 40 km → finish).

- Segment pace: p_{i,k} = (t_{k+L_k} − t_k) / L_k (s/km).
- Base pace: b_i = (t_20 − t_5) / 15 — the first 5 km are excluded (start congestion).
- Relative slowdown on segment *k*: s_{i,k} = p_{i,k} / b_i − 1.

### 4.2 Reference definition (Smyth 2021)

A runner hits the wall if the cumulated length of qualifying segments where s_{i,k} ≥ 0.25 is ≥ 5 km.

| Label | Segments considered | Role |
|-------|---------------------|------|
| `wall_smyth30` | 30–35, 35–40, 40–finish | **Primary target** — matches the question (after 30 km) |
| `wall_smyth20` | 20–25 through 40–finish | Consistency with published prevalences (H0) |

### 4.3 Continuous severity

S_i = pace from 30 km to finish / b_i − 1. Target of the distributional model (M3), which yields P(S > s) for any threshold *s*.

### 4.4 Threshold surface

The reference definition is recomputed on a grid: slowdown threshold s ∈ {0.10, 0.15, 0.20, 0.25, 0.30, 0.40} × sustained length ℓ ∈ {5, 10} km. For each cell: prevalence, PR-AUC, calibration (H5). `wall_felt30` is not part of the surface (D23).

Field-normalised robustness grid (D25): `wall_v2` recomputed for δ ∈ {0.10, 0.1054, 0.15, 0.20, 0.25, 0.30} with γ = δ/2 (0.1054 = the mixture value of F5, kept as a grid point, not as a boundary). Same metrics per cell.

### 4.5 Field-normalised wall ("wall v2")

**Step 1 — field-normalised pace.** Peers of runner *i* = runners of the same edition *e* in the same quantile group *g* of 20 km time (pre-wall information): deciles, or coarser groups when needed (D18). For every segment:

r_{i,k} = p_{i,k} / median_{j ∈ (e, g)} p_{j,k}

r = 1 means "as fast as runners who reached 20 km at the same time, on the same day, on the same stretch of course". Mathematically, a change of pace common to all peers in the same proportion (for instance a hill between 30 and 35 km, wind, or the rise in temperature during the race, to the extent that they slow every peer by the same factor) cancels out in r. Whether course and weather effects actually act that way is an empirical question: on Boston 30–35 km the onset ratio vs flat courses is 0.98 (training) and 1.03 (test) for `wall_v2`, against 1.26 and 1.44 for `wall_smyth30` — close to 1 for the peer-relative wall, clearly above 1 for the classic definition, on the hill segments checked (V2) — but the low heat association of `wall_v2` on training editions did not replicate on the test editions (ρ = 0.58, test report §2.12).

**Step 2 — excess slowdown.** Own baseline β_i = mean of r_{i,k} over segments 5–10, 10–15, 15–20; excess slowdown D_{i,k} = r_{i,k} / β_i − 1.

**Step 3 — collapse criteria.** `wall_v2` = 1 if there is an onset segment k* ∈ {25–30, 30–35, 35–40} such that:

1. **Magnitude and duration:** D_{i,k} ≥ δ for every segment from k* to 35–40 (contiguous, ≥ 5 km).
2. **No recovery:** D on 40–finish ≥ δ/2 (lenient, final-kilometre surges are common).
3. **Abrupt onset:** D_{i,k*} − D_{i,k*−1} ≥ γ.

**Step 4 — data-driven threshold.** δ is not set by convention. A two-component Gaussian mixture model (D17) is fitted to the late excess slowdown M_i (distance-weighted mean of D over 30–35 and 35–40, on a log(1 + ·) scale) using **training editions only**: one component for normal fade, one for collapse. δ = the value where the posterior probability of the collapse component equals 0.5. γ = δ/2 by default. Both are frozen at the end of the feasibility study (D10).

**Outcome (F5, D25).** On training editions the distribution of log(1 + M) is unimodal with a long right tail; BIC prefers 3 components and the 3-component model yields no δ. The mixture value (δ = 0.1054) is not a boundary between two populations, so the D17 fallback applies: **δ = 0.25, γ = 0.125** (25 % slower than peers who reached 20 km at the same time, on the same day and segment). Late excess slowdown is reported as a continuum **at the population level, among finishers, with split times every 5 km** (one bump in the pooled distribution); this does not show that the wall is gradual for an individual runner. No soft label is used (π dropped, D25).

Sensitivity: peers additionally stratified by sex; γ ∈ {δ/4, δ/2, δ}; δ grid of §4.4 (D25). The three-component mixture was examined in F5 (no δ).

**Pacing typology (secondary, multinomial):** *steady* (max D after 25 km < δ/2), *progressive fade* (D ≥ δ on 35–40 without an abrupt onset), *collapse* (`wall_v2` = 1), *intermediate* (other).

### 4.6 Other variants

| Label | Definition | Role |
|-------|------------|------|
| `wall_rel` | (1 + S_i) / (1 + median S of peers) − 1 ≥ 0.25, peers as in §4.5 | Simple peer-relative version of the reference definition |
| `wall_felt30` | Segment 30–35 or 35–40 ≥ 7.3 % slower than the mean of the other full 5 km segments (D19) | Threshold associated with self-reported walls (J Athl Train, 2020); a "felt" wall rather than a collapse. Descriptive only, not modelled (D23) |

### 4.7 Construct validity checks (training editions only)

Every label is checked before modelling; the checks are descriptive and never use model performance:

| Check | Expected for a valid wall definition |
|-------|-------------------------------------|
| V1 Onset location | Onsets concentrate after ~28 km rather than spreading uniformly |
| V2 Course artefacts | Onsets are not over-represented on known hilly segments relative to flat courses |
| V3 Heat gradient | Absolute definitions: prevalence rises with temperature. Field-normalised definitions: reported, not expected to rise as much (a slowdown shared by peers in the same proportion cancels out); on test editions this did not replicate (ρ = 0.58 for `wall_v2`) |
| V4 Within-runner repeatability | A wall in one edition raises the odds of a wall in the runner's next edition |
| V5 Time cost | Minutes lost vs the peer counterfactual (finish expected from 20 km time and peers' fade); distribution reported |
| V6 Ability gradient | How prevalence varies with 20 km time decile under each definition (a fixed relative threshold may partly reflect normal ability-related fade) |

`wall_smyth30` remains the primary label for comparability with the literature; `wall_v2` is co-primary. The labels are never chosen by predictive performance.

---

## 5. Non-finishers

Feasibility check F2 found 22 core rows (in 4 of 131 editions) with a valid 20 km split and no finish time, and the release has no starter counts. Sub-studies B and B′ (finishers + runners who stopped after 20 km) and the planned fallback (edition-level bounds from starter and finisher counts) are therefore not possible (D22).

All analyses are conditional on finishing (former sub-study A). Limitation, stated with every result: **predicted risk is the risk of a late collapse among runners who finish; collapses that end in a withdrawal are not observed.** H6 is not testable.

---

## 6. Features

All features carry an `available_at_km` attribute (0 = before the start). The pipeline rejects any feature with `available_at_km > 20`.

| Block | Features | Cold start | With history |
|-------|----------|:---:|:---:|
| Pacing 0–20 km | Paces of segments 0–5, 5–10, 10–15, 15–20; drift (pace 15–20 / pace 5–10); CV of the four segments | ✓ | ✓ |
| Level at 20 km | t20; percentile rank at 20 km within edition × sex | ✓ | ✓ |
| Profile | Sex; age band (`age_band_race`, `age_band_common`) | ✓ | ✓ |
| Conditions | Start-hour temperature; race; year; COVID-era flag | ✓ | ✓ |
| Field (whole-field 20 km splits; computed after the race) | Edition median drift between 5–10 and 15–20 km | ✓ | ✓ |
| Implicit goal | Projected finish at 20 km vs nearest round target (3:00, 3:30, 4:00, …) | ✓ | ✓ |
| History | Best earlier finish time, previous finish time, previous wall (each label), number of earlier marathons observed, years since the last | | ✓ |
| Over-ambition | Pace 5–20 km / average pace of the best earlier marathon | | ✓ |

Forbidden features (non-exhaustive): finish time, place, finish-time band, Project 01 interpolated half time (uses t25), r20 and any metric using post-20 km splits, age-graded finish time, race-window mean temperature (sensitivity only, labelled "forecastable"), edition aggregates of outcomes, any history from the current or a later edition.

The history available is limited to marathons present in the release; over-ambition is therefore an imperfect proxy.

---

## 7. Leakage prevention

1. Feature registry with `available_at_km`; automated test fails on any feature beyond 20 km.
2. Scaling, encoding, imputation, feature selection and calibration fitted inside each training fold only (single scikit-learn-style pipeline).
3. Calibration fitted on validation editions, never on test editions.
4. Hyperparameters chosen without access to the test set; each frozen model is evaluated on the test set once.
5. Decision thresholds (e.g. top 10 % risk) set on validation editions.
6. Label parameters (δ, γ) estimated on training editions only, then applied to all editions. Labels of an edition use only that edition's data (peer medians), which is legitimate for an outcome but never allowed in a feature.
7. Sanity check: an implausibly high PR-AUC triggers a leakage audit before any interpretation. A deliberate leak (finish time injected) is used once in the feasibility study to confirm the harness catches it.

---

## 8. Split design

| Level | Split | Question | Use |
|-------|-------|----------|-----|
| 1 | GroupKFold by edition within training years | Which hyperparameters? | Tuning |
| 2 (main) | Train ≤ 2019; validation 2021–2022; test 2023–2026 (confirmed after F8) | Do predictions hold for the next editions? | Main results |
| 3 | Leave-one-race-out | Do predictions transfer to an unseen course? | Robustness, calibration by race |

- COVID-era editions (2021–2022) are in validation, not test; sensitivity excludes them.
- Same runner in train and test: low risk (no identifier among features); sensitivity with grouping by person.
- Boston is included in leave-one-race-out (its course profile is informative); a without-Boston sensitivity is reported, as in Project 01.

---

## 9. Models and evaluation

### 9.1 Model ladder

| Model | Content | Role |
|-------|---------|------|
| B0 | Training prevalence | Floor for PR-AUC |
| B1 | Prevalence by sex × 20 km time decile × age band (training lookup table) | Demographic baseline, built on the factors documented in the descriptive literature |
| B2 | Single threshold on 0–20 km drift | Can a runner self-diagnose with one number? |
| M1 | Logistic regression, splines on paces, a-priori interactions (drift × temperature, sex × pace) | Interpretable reference model |
| M2 | LightGBM, same features; monotone constraints where justified | Gain from non-linearity and interactions |
| M3 | Quantile / distributional gradient boosting on S | Full curve P(S > s) |

No over- or under-sampling. Class weights only if needed, followed by recalibration.

### 9.2 Metrics (test set, overall and by race)

- PR-AUC (always shown with prevalence as floor), ROC-AUC.
- Brier score (with calibration / refinement decomposition), log loss.
- Calibration: reliability curve, calibration slope and intercept, by race and by edition; recalibration (Platt or isotonic) fitted on validation editions. Acceptable on the temporal test set: slope 0.8–1.2, intercept near 0 (to confirm at the analysis-plan freeze).
- Utility: share of walls captured in the top 10 % predicted risk; decision curve (net benefit); precision at fixed recall.
- Uncertainty: cluster bootstrap by edition (2,000 resamples of whole editions) for every metric and for differences (M1 − B1, history − cold start, M2 − M1).

### 9.3 Inference

- Confirmatory tests: H1 and H2 × two primary labels = 4 tests, α = 0.05, Holm correction.
- Effect sizes in interpretable units (PR-AUC points, percentage of walls captured, minutes).

### 9.4 Interpretation

- TreeSHAP on M2 (beeswarm, dependence plots for drift, t20, temperature; main interactions), coefficients and marginal effects on M1; consistency between the two is checked.
- Correlated features (segment paces) summarised by feature block.
- Attributions describe the model, not physiological causes.

---

## 10. Feasibility study (go / no-go before modelling)

Goal: validate data, labels, splits and pipeline — **not** answer the research questions. No model is evaluated on test editions during this phase. Output: `research/feasibility/feasibility_report.md` + one note per check.

| # | Check | Pass criterion | Status |
|---|-------|----------------|--------|
| F1 | Data and cleaning | Project 01 cleaning reproduced (row counts, 118 all-8-splits core editions); extended-sample size reported | ✅ |
| F2 | Non-finishers | Presence of rows with a valid 20 km split and no finish; counts per edition; decides sub-study B design | ❌ → D22 (conditional on finishing) |
| F3 | Labels computed | Every label of §4 computed; prevalence by edition, race, sex, t20 decile; H0 consistency check | ✅ (H0 gap documented, descriptive) |
| F4 | Peer groups | Runners per edition × t20 decile ≥ 200 (else coarser groups); stability of peer medians | ✅ |
| F5 | Mixture threshold | Mixture fitted on training editions; δ, γ, diagnostics; values frozen in `config/labels.yaml` | ⚠️ → D25: unimodal; D17 fallback δ = 0.25, γ = 0.125; frozen |
| F6 | Construct validity | V1–V6 for every label, training editions only | ✅ |
| F7 | Onset and course | Onset distribution by race; hilly-segment artefacts before and after field normalisation | ✅ |
| F8 | Splits | Editions, runners and positives per split and per race; leave-one-race-out viable (≥ 100 positives per held-out race); holdout years confirmed | ✅ LORO viable for 9 races; holdout years confirmed |
| F9 | History coverage | Share of runners with ≥ 1 earlier high-confidence link, by split and race | ✅ 24.4 / 32.7 / 32.8 % (train / val / test) |
| F10 | Weather | Start-hour temperature for every pacing edition (New York 2026 known missing) | ✅ 117 / 118 |
| F11 | Leakage harness | Feature registry + automated test; deliberate-leak test caught | ✅ |
| F12 | Selection | Pacing sample vs finisher sample per edition (Project 01 check reused); non-finishers if present | ✅ |
| F13 | Pipeline smoke test | End-to-end run on training years only, with a permuted label (PR-AUC ≈ prevalence expected) | ✅ final run with the plan v1 features (14 cold start, 7 history): PR-AUC − prevalence within ±0.0006 (`f13_permuted_label_smoke_train.csv`); first run (17 features): within ±0.0004. Corrected on 2026-12-01 after the independent review (M3): this row had kept the first-run value. A smoke test, completed by the feature provenance audit (F11) |
| F14 | Compute | LightGBM training time on the full training set on the local machine | ✅ 23–28 s |
| F15 | Zero cost | No paid service required | ✅ |

**Go criteria:** F1, F3, F8, F11, F13 pass; F2 decided D22 (no sub-study B, no fallback); any other failure is documented with an adapted design before the analysis-plan freeze.

---

## 11. Threats to validity

| Threat | Consequence | Mitigation |
|--------|-------------|------------|
| Pace-based proxy | A slowdown is not necessarily a physiological wall (injury, stops, deliberate easing) | Several definitions; construct validity checks; "late-race collapse" wording |
| 5 km resolution | Onset and abruptness measured coarsely | Contiguity rules; onset reported by segment; limitation stated |
| Conditioning on finishing | Predicted risk is the risk of a late collapse among runners who finish; collapses that end in a withdrawal are not observed, so risk is underestimated for the most aggressive starters | No non-finisher data (F2: 22 core rows, no starter counts; D22): limitation stated with every result, H6 not testable |
| Course and weather | Slowdowns caused by the day or the course rather than the runner | Field-normalised labels; race in features; leave-one-race-out |
| Ability vs over-ambition | Splits alone cannot separate a fit runner from an over-ambitious one | History model; over-ambition feature |
| Incomplete history | Earlier races outside the release are invisible | Limitation; feature defined as "best observed" |
| Linkage errors | Wrong history | High-confidence links only; `medium` as robustness |
| Distribution shift over years | Miscalibration on recent editions (F8: `wall_smyth30` 31.4 % train vs 24.9 % test) | Temporal holdout; calibration by edition; recalibration on validation only, shift reported as a result (D27) |
| Temperature outside the training range | Validation reaches 20.7 °C start temperature, above the training maximum (19.1 °C); tree models (M2) extrapolate flat beyond the last split, so heat effects above 19.1 °C are not learned | Report the temperature range per split; flag predictions for editions outside the training range; compare with M1 (spline, extrapolates) |
| Label tuned on outcomes | Optimistic definitions | Label parameters fitted on training editions only; never chosen by predictive performance |
| Pacing-usable selection | Pacing sample differs from finishers (slowest runners have more missing splits) | Project 01 selection check; reported per edition |
| Multiple testing | False positives across labels and models | C / E labels; Holm on confirmatory tests; analysis plan frozen by git tag |

---

## 12. Publication plan

1. Feasibility report (internal), then the analysis plan frozen by a git tag (`p06-analysis-plan-v1`) pushed to GitHub; modelling starts only after the tag.
2. Public GitHub repository: code, label definitions, aggregated results, data card; no raw personal records. Cite the Pace Notes release (CC BY 4.0).
3. LinkedIn post with the main figures (PR curve vs baselines, calibration by race, SHAP, threshold surface).
4. Optional preprint.

---

## 13. References and literature to review

- Smyth, B. (2021). How recreational marathon runners hit the wall: A large-scale data analysis of late-race pacing collapse in the marathon. *PLOS ONE*, 16(5), e0251513. https://doi.org/10.1371/journal.pone.0251513
- Johansson, M., Atterfors, J., & Lamm, J. (2023). Pacing patterns of half-marathon runners: An analysis of ten years of results from Gothenburg Half Marathon. *International Journal of Computer Science in Sport*, 22(1), 124–138. https://doi.org/10.2478/ijcss-2023-0014
- Devising a pace-based definition for "The Wall": An observational analysis of marathoners' subjective experiences of fatigue (2020). *Journal of Athletic Training*, 55(5), 494–500. https://doi.org/10.4085/1062-6050-243-19 — authors to complete; to read in full
- Exploring the wall in marathon running (2020). *Journal of Sports Analytics*. https://doi.org/10.3233/JSA-200354 — authors to complete; to read in full
- Pace Notes release, A. Kam, CC BY 4.0. https://doi.org/10.6084/m9.figshare.34858428.v3
- Methods (to verify): Ke et al. (2017), LightGBM; Lundberg & Lee (2017), SHAP; Saito & Rehmsmeier (2015), precision-recall plots on imbalanced data; Van Calster et al. (2019), calibration in predictive analytics; Vickers & Elkin (2006), decision curve analysis.
- To search: other predictive work on late-race slowdown in the marathon.
