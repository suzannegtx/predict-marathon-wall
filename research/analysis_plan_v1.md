# Can we predict hitting the marathon wall? — Frozen Analysis Plan v1

Beyond the Numbers — Project 06
Companion to `research_protocol.md` (decisions D1–D27) and `research/feasibility/feasibility_report.md` (GO). Frozen by git tag `p06-analysis-plan-v1`.
Date: 2026-11-29

This plan fixes, before any model is evaluated outside the training editions, the exact specification of the models, the confirmatory tests (H1, H2), the exploratory analyses and the reporting rules. Where it is more specific than the protocol, this plan prevails. It resolves the 17 open points listed in the feasibility report.

---

## 1. Prior knowledge at freeze

- All label statistics, validity checks (V1–V6), peer-group checks and the mixture diagnostics were computed on **training editions (≤ 2019) only**.
- On validation and test editions, only data-quality checks (coverage, F12 selection, counts) and the F8 counts of positives were computed. The F8 prevalence shift of `wall_smyth30` (training 31.4 %, validation 31.8 %, test 24.9 %; `wall_v2` 3.9 % / 3.9 % / 4.0 %) is known (D27).
- **No model performance on the real labels has been computed on any period.** F13 used permuted labels on training editions; F14 measured fitting time only.

---

## 2. Data rules

| Item | Rule |
|------|------|
| Main sample | 9 core races, pacing sample (`pace_ok_full`), editions passing D16 (118) |
| Periods | Training ≤ 2019 (78 editions), validation 2021–2022 (14), test 2023–2026 (26); `config/splits.yaml` frozen with this tag |
| Missing sex (D24) | Main: rows without published M/F sex (missing or X) excluded in every period: 10,006 test rows (9,221 missing, 785 X), 85.0 % of them (8,502) in Berlin 2024, Chicago 2024 and Berlin 2025; 161 validation rows; 28 training rows. Robustness: a cold-start model without the sex feature, fitted on the same training rows as the main model, evaluated on all rows |
| Complete cold-start cases (D29) | Rows without `age_band_common` are excluded from every model that uses the age band: 154 training rows, 0 validation, 71 test rows (after D24). The rule applies only to models using the age band: the external validation models have no age feature (D20c), so the external sample keeps all its rows after D24; the core no-age comparison model is scored on the main test set (after D24 and this rule), to stay comparable with the main results. With this rule and the temperature rule below, cold-start features have no missing values |
| Missing temperature | New York 2026 has no start temperature and is **excluded from the main test set** for every model, so all models are compared on the same rows. Robustness: models without temperature evaluated with New York 2026 included |
| Temperature outside the training range | Validation, test and external editions with start temperature outside [0.0, 19.1] °C are flagged and their metrics also reported separately (external: Singapore 2025, 23.5 °C; Stockholm 2024, 25.6 °C) |
| External validation (D20) | Non-core editions of 2023–2026 passing D16 with a verified timing basis, after the race mapping table (duplicate city keys resolved) and F12 on these editions; Madrid included. The list of editions is fixed in §9 before the tag |
| Marine Corps | No validation or test edition: per-race test results cover 8 races; Marine Corps contributes to training and to leave-one-race-out only |

---

## 3. Targets

| Label | Role | Parameters (frozen in `config/labels.yaml`) |
|-------|------|---------------------------------------------|
| `wall_smyth30` | Primary | s = 0.25, ℓ = 5 km, segments after 30 km, cumulated (D15) |
| `wall_v2` | Co-primary | δ = 0.25, γ = 0.125 (D25), peers D18 |
| `wall_smyth20` | Descriptive (H0) | — |
| `wall_rel` | Exploratory | 0.25, peers D18 |
| `wall_felt30` | Descriptive only (D23) | — |
| Threshold surface, δ grid | Exploratory (H5) | s ∈ {0.10, 0.15, 0.20, 0.25, 0.30, 0.40} × ℓ ∈ {5, 10}; δ ∈ {0.10, 0.1054, 0.15, 0.20, 0.25, 0.30}, γ = δ/2 |
| S (continuous severity) | Exploratory (M3) | — |

---

## 4. Features

Feature registry with `available_at_km ≤ 20` (F11). Changes from protocol §6 are listed at the end of this section.

**Cold start (all runners).**
- Paces of segments 0–5, 5–10, 10–15, 15–20 (s/km); drift = pace 15–20 / pace 5–10; CV of the four segment paces.
- t20 (s); percentile rank of t20 within edition × sex.
- Sex (M/F); age band `age_band_common` (common grid, comparable across races).
- Start-hour temperature (°C); race (one-hot; dropped in leave-one-race-out and in the external validation).
- Edition median drift at 20 km (median of drift over the edition's pacing-usable runners).
- Implicit goal: projected finish = t20 × 42.195 / 20; signed distance (min) to the nearest target in {2:30, 3:00, …, 6:00}, clipped to [−15, +15] (`goal_gap_min`).

**History (returning runners only, D26: strictly earlier marathons, high-confidence links).**
- Best earlier finish time; previous finish time; number of earlier marathons observed; years since the previous one.
- Previous wall (each primary label: `wall_smyth30`, `wall_v2`), missing when the previous race has no usable splits.
- Over-ambition = ((t20 − t5) / 15) / (best earlier finish / 42.195).

**Field-at-20-km features.** The percentile rank of t20 and the edition median drift use the whole field's first 20 km. They contain no information after 20 km for any runner, but in real time slower runners pass 20 km after the runner concerned. They are kept in the main models and labelled "field context"; robustness: models without both features.

**Missing values.** Logistic regression: median imputation fitted on training rows plus a missing indicator, only for history features. LightGBM: native handling of missing values. Cold-start features have no missing values after the data rules of §2 (D24, complete cold-start cases, New York 2026 excluded from the main test set).

**Field-context features** are computed on the rows of the model's sample (after D24 and the complete-case rule).

**Changes from protocol §6 (recorded as D28 at the tag).**
- Year and the COVID-era flag are **not features**: the COVID flag is constant in training, and a year feature would force extrapolation to test years (trees cannot extrapolate; a linear term would carry the training trend into the test period).
- `age_band_race` is not used in pooled models (race-specific grids); `age_band_common` is used instead.
- Year, the COVID-era flag and `age_band_race` stay in the feature registry, flagged "not a model feature (D28)"; the harness rejects them as model inputs.
- Previous wall is built for the primary labels only (protocol §6: each label) (D29).

---

## 5. Models

| Model | Specification | Fitted on |
|-------|---------------|-----------|
| B0 | Training prevalence | Training |
| B1 | Demographic baseline: training prevalence by sex × within-edition t20 decile × `age_band_common`; cells < 100 runners fall back to sex × decile | Training |
| B2 | Drift (pace 15–20 / pace 5–10) used directly as the risk score (no threshold needed for PR-AUC) | — |
| M1 | L2-penalised logistic regression. Natural cubic splines (4 df, knots at training quantiles) on the four segment paces, drift, CV, t20, the percentile rank of t20, the implicit goal distance and temperature; linear term for the edition median drift (one value per edition: a spline could learn editions); one-hot sex, age band, race; a-priori interactions drift × temperature and sex × t20. Penalty C chosen by GroupKFold (5 folds by edition) on log loss, from {0.01, 0.1, 1, 10} | Training |
| M1-H | M1 + history features (H2) | Training runners with history |
| M2 | LightGBM, same features as M1 (no splines needed). Random search of 20 configurations (seed 20261129): num_leaves {31, 63, 127}, min_child_samples {100, 500, 2000}, feature_fraction {0.7, 0.85, 1.0}, lambda_l2 {0, 1, 10}, learning_rate 0.05, up to 2,000 trees with early stopping (50 rounds) inside each fold; selection on mean GroupKFold log loss. The final model is refitted on all training editions with the selected configuration and a number of trees equal to the rounded mean of the best iterations of the 5 folds. No monotone constraints in the main model | Training |
| M2-H | M2 + history features | Training runners with history |
| M3 | LightGBM quantile regression of S at τ ∈ {0.50, 0.75, 0.90, 0.95}, hyperparameters of the selected M2; P(S > s) by monotone interpolation between quantiles | Training |

- No over- or under-sampling; no class weights.
- Recalibration: M2 and M2-H recalibrated by Platt scaling fitted on validation editions; M1, M1-H and B1 are not recalibrated. Calibration metrics are reported before and after recalibration for M2.
- Final models are fitted on training editions only; validation editions are used only for recalibration and for decision thresholds (top 10 % risk).
- Leakage audit trigger: validation PR-AUC > 0.90 or ROC-AUC > 0.95 for any model stops the analysis until an audit is done.
- The test set is evaluated **once**, after every model above is frozen.

---

## 6. Confirmatory tests

Family of four tests, Holm correction, α = 0.05, two-sided, supported only in the predicted direction.

**Uncertainty.** Cluster bootstrap over test editions (2,000 resamples of whole editions, seed 20261129), recomputing both models' metrics on the same resample. p-value = 2 × share of resamples on the wrong side of 0 (capped at 1).

| Test | Comparison | Population | Prediction |
|------|------------|------------|------------|
| H1-a | PR-AUC(M1) − PR-AUC(B1), `wall_smyth30` | Main test set (§2) | > 0 |
| H1-b | Same, `wall_v2` | Main test set | > 0 |
| H2-a | PR-AUC(M1-H) − PR-AUC(M1), `wall_smyth30` | Main test set (§2, without New York 2026) runners with ≥ 1 earlier high-confidence linked marathon (D26); both models scored on the same runners | > 0 |
| H2-b | Same, `wall_v2` | Same | > 0 |

Effect sizes reported alongside: ΔPR-AUC with 95 % CI, ΔROC-AUC, Δ share of walls captured in the top 10 % predicted risk.

---

## 7. Exploratory analyses (no correction)

| ID | Analysis |
|----|----------|
| H0 | Descriptive: `wall_smyth20` by sex vs Smyth (2021). Wording fixed: same direction, higher level; partly explained by experience (returning runners) and race mix (F3) |
| H3 | PR-AUC(M2) − PR-AUC(M1) for both primary labels; "little gain" = Δ < 0.02. Same for M2-H vs M1-H |
| H4 | (a) Heat: on test editions, Spearman correlation between start temperature and the calibration-in-the-large ratio O/E (observed / expected positives), per primary label and model. (b) Transfer: leave-one-race-out **within training years** (9 races, test editions untouched), dispersion (SD) of log O/E across held-out races, `wall_smyth30` vs `wall_v2`. Calibration slope and intercept reported for every model and race; "acceptable" = slope 0.8–1.2 and |intercept| < 0.1 on the logit scale |
| H5 | Threshold surface and δ grid: M1 refitted for each cell; prevalence, PR-AUC / prevalence ratio, calibration slope on the test set |
| H6 | Not testable (D22) |
| H7 | Construct validity: V1–V6 on training editions (already computed) reported as descriptive evidence; V2–V4 recomputed on test editions as out-of-sample replication, only after the frozen models have been evaluated on the test set (D27) |
| Typology | Pacing typology (protocol §4.5): descriptive only (training shares already reported), no model |
| Other | M3 distributional curves; B2 as self-diagnosis score; SHAP (TreeSHAP on M2, by feature block) and M1 marginal effects; decision curves; external validation (cold-start M1 and M2 without age and race features, compared with the same models on the core test set) |

---

## 8. Robustness (all reported, run after the primary results)

Without the sex feature on all rows (D24); with New York 2026 and models without temperature; without field-at-20-km features; without Boston; `medium` links added to the history population; peers stratified by sex for `wall_v2` (protocol §4.5); γ ∈ {δ/4, δ}; M2 with a monotone increasing constraint on drift; grouping by person (runners in both training and test removed from test).

---

## 9. Counts at freeze (to be filled before the tag — counts only)

Positives are counted for training and validation only; for test and external editions only editions and runners are counted (D27: no further label statistic on test editions before evaluation).

| Item | Editions | Runners | Positives `wall_smyth30` | Positives `wall_v2` |
|------|---------:|--------:|---------:|---------:|
| Training (after D24, D29) | 78 | 1,997,862 | 627,483 | 78,528 |
| Training runners with history (M1-H, M2-H) | 78 | 488,091 | 141,312 | 16,495 |
| Validation (after D24, D29) | 14 | 279,117 | 88,725 | 10,979 |
| Main test (after D24, D29, without New York 2026) | 25 | 784,267 | — | — |
| H2 test population (with history) | 25 | 261,100 | — | — |
| External validation (models without age, D20c; D24 applied) | 18 | 315,356 | — | — |

Counting rules: pacing sample (`pace_ok_full`, D16 editions); D24 applied as rows with sex M or F; D29 complete
cold-start cases (`age_band_common` present) for models using the age band (not the external models); history =
≥ 1 strictly earlier main-linked (`high` / `high_elite`) marathon in the release (D26); the H2 test population is
counted inside the main test set (without New York 2026). Source: `python -m wall.external`,
`outputs/tables/plan_section9_counts.csv`.

External validation editions (18 editions, 11 races; non-core, 2023–2026, D16, timing basis `published` or
`chip_verified`; race keys resolved by `config/race_map.yaml`; `outputs/tables/ext_editions.csv`):
Barcelona 2025, 2026 · Copenhagen 2023, 2024, 2025 · Dubai 2023 · Gold Coast 2023 · London 2025, 2026 ·
Madrid 2023, 2024, 2025 · Oslo 2024, 2025, 2026 · Paris 2024 · Singapore 2025 · Stockholm 2024.
Excluded test-period non-core D16 editions with an unverified timing basis (D20b): Austin Marathon 2023, 2024
(inconclusive), Oklahoma City Memorial Marathon 2025 (inconclusive), Warsaw 2023, 2024 (gun suspected).
F12 on the 18 editions: pacing sample vs all finishers, absolute median gap ≤ 4.8 min (median 0.3), KS ≤ 0.043,
no edition flagged (`outputs/tables/f12_selection_external_pooled.csv`).

---

## 10. Deviations

Any change after the tag is recorded in the protocol's decision log as a dated deviation with its reason, stating whether it was made before or after seeing the result concerned. When a deviation is made after seeing results, both the planned and the modified analyses are reported.
