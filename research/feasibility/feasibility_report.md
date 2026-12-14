# Project 06 — Feasibility report (Phase 0)

*Can we predict hitting the marathon wall? Using information recorded up to 20 km, evaluated retrospectively on finishers, can we rank who will collapse late in the race?*

Date: 2026-11-29. Data: Pace Notes release `pace-notes-marathon-half-20261113-1113` (A. Kam), licence CC BY 4.0,
Figshare DOI 10.6084/m9.figshare.34858428.v3. Protocol: `research_protocol.md` (decisions D1–D27).

*Wording updated on 2026-12-01 after the independent review; no number changed.*

**Recommendation: GO for the analysis-plan freeze** (tag `p06-analysis-plan-v1`), after the open points
below are settled. All go criteria pass (F1, F3, F8, F11, F13); F2 is decided by D22. No model performance was
computed on validation or test editions, and no label parameter was fitted outside training editions (D21).

## Scope of the feasibility phase

- Core sample: the 9 Project 01 core races, 131 editions, 3,425,343 rows after the vendored P01 cleaning;
  pacing sample = 118 editions passing D16 (≥ 90 % of rows with all 8 splits), 3,131,735 runners.
- Periods (§8, confirmed): training ≤ 2019 (78 editions, 1,998,044 runners), validation 2021–2022
  (14; 279,278), test 2023–2026 (26; 854,413). No 2020 edition passes D16.
- Labels frozen in `config/labels.yaml` (D15–D19, D23, D25). Primary `wall_smyth30`, co-primary `wall_v2`
  (δ = 0.25, γ = 0.125).
- Aggregates only; cells < 10 suppressed (D12). D13 (Project 01 blinding) applied until checkpoint 2, then
  lifted by D21 when the P01 plan was tagged.

## Checks

| # | Check | Status | Key numbers | Decisions | Note |
|---|-------|:------:|-------------|-----------|------|
| F1 | Data and cleaning | ✅ | Parity with P01: 3,425,343 rows, 131 editions, 83 columns identical; 118 D16 editions; extended sample 361 editions, 5,306,470 rows | D14, D16, D20 | `F1_data_cleaning.md` |
| F2 | Non-finishers | ❌ → decided | 22 core rows with valid t20 and no finish (4 of 131 editions), no starter counts | D22: conditional on finishing, H6 not testable | `F2_nonfinishers.md` |
| F3 | Labels computed | ✅ | Training prevalence: `wall_smyth30` 31.4 %, `wall_smyth20` 32.4 %, `wall_v2` 3.9 %, `wall_rel` 5.1 %, `wall_felt30` 70.9 %. H0: `wall_smyth20` men 36.5 % / women 24.7 % vs 28 / 17 % (Smyth 2021); returners 34.2 / 23.1 %; equal race weight 35.4 / 20.9 %; direction holds in every race; gap attributed to sample composition (descriptive) | D15, D19, D23 | `F3_F4_F7_labels.md` |
| F4 | Peer groups | ✅ | q = 10 in 114 / 118 editions, q = 5 in 4 Eindhoven editions, none excluded; smallest group 201; split-half peer-median difference median 0.19 %, P99 2.1 % | D18 | `F3_F4_F7_labels.md` |
| F5 | Mixture threshold | ⚠️ → decided | log(1 + M) unimodal with long right tail; 2-component crossing δ = 0.1054; BIC prefers 3 components (Δ = 12,355), which give no δ | D17, **D25**: fallback δ = 0.25, γ = 0.125; grid δ ∈ {0.10, 0.1054, 0.15, 0.20, 0.25, 0.30}; no soft label | `F5_F6_mixture_validity.md` |
| F6 | Construct validity V1–V6 | ✅ | `wall_v2`: course onset ratios 0.74–0.98 (V2), no heat gradient ρ = 0.12 (V3), repeatability OR 5.76 (V4), 31.8 min lost (V5), decile 9 / 0 = 0.21, driven by the magnitude criterion (V6). Absolute labels: New York 20–25 onset ratio 2.90, heat ρ = 0.45 | V2 course list with sources (checkpoint 4) | `F5_F6_mixture_validity.md` |
| F7 | Onset and course | ✅ | After field normalisation, absolute median D ≤ 0.005 on every race × segment; D ≥ δ on 30–35 in 3.6–6.6 % of runners across races vs 9.1–27.1 % for s ≥ 0.25 | — | `F3_F4_F7_labels.md` |
| F8 | Splits | ✅ | Positives train / val / test: `wall_smyth30` 627,534 / 88,787 / 212,881; `wall_v2` 78,538 / 10,986 / 33,935. LORO viable for all 9 races (min Eindhoven 367 `wall_v2` positives in training). Marine Corps has no validation / test edition, Hamburg no validation edition | Holdout years confirmed; **D27** (`wall_smyth30` 31.4 → 24.9 % shift seen) | `F8_F9_F10_splits_history_weather.md` |
| F9 | History coverage | ✅ | ≥ 1 strictly earlier main-linked marathon: 24.4 / 32.7 / 32.8 % (train / val / test); Dutch races 7–13 % | **D26** (strictly earlier, missing-date rule) | `F8_F9_F10_splits_history_weather.md` |
| F10 | Weather | ✅ | Start temperature for 117 / 118 pacing editions (New York 2026 missing); training 0.0–19.1 °C, validation up to 20.7 °C | §11 extrapolation threat | `F8_F9_F10_splits_history_weather.md` |
| F11 | Leakage harness | ✅ | 24 registered features, all ≤ 20 km; injected `finish_s` raises `LeakageError` before any fit; cold-start features invariant to every post-20 km value | D6, D26 | `F11_F13_F14_pipeline.md` |
| F12 | Selection | ✅ | Pacing sample vs finishers, 118 editions: absolute median gap ≤ 1.7 min, KS ≤ 0.023, no edition flagged. Missing sex: 9,221 test rows, 92.2 % in Berlin 2024, Chicago 2024, Berlin 2025 | D24 proposed | `F12_selection.md` |
| F13 | Pipeline smoke test | ✅ | Permuted label, 5 edition folds, training only: PR-AUC − prevalence within ±0.0004 for 6 runs (2 labels × logistic cold start / history, LightGBM); rerun with the final plan v1 features (14 + 7) after D29: within ±0.0006 | — | `F11_F13_F14_pipeline.md` |
| F14 | Compute | ✅ | LightGBM 500 trees on 1,998,044 rows: 23–28 s; logistic 17 s; 16 logical CPUs; rerun with the final 14 features: 37–41 s / 27–31 s | — | `F11_F13_F14_pipeline.md` |
| F15 | Zero cost | ✅ | Open-source stack, local data, no paid service | — | `F11_F13_F14_pipeline.md` |

## Findings worth reporting (descriptive, training editions)

1. **At the population level, among finishers and with split times every 5 km**, late excess slowdown relative to
   peers is a **continuum** (one bump), not two populations (F5, D25). This does not show that the wall is gradual
   for an individual runner.
2. Field normalisation removes, by construction, a slowdown shared by all peers in the same proportion. On Boston
   30–35 km, the onset ratio vs flat courses is 0.98 for `wall_v2` against 1.26 for `wall_smyth30` on training
   editions (1.03 and 1.44 on test): close to 1 for the peer-relative wall, clearly above 1 for the classic
   definition, on the hill segments checked (F6 V2; F7). On training editions
   the peer-relative label showed no heat gradient (V3), a pattern that **did not replicate on the test editions**
   (ρ = 0.58 for `wall_v2`, test report §2.12). `wall_smyth30` prevalence varies 13.6–57.0 % across training
   editions, `wall_v2` 2.6–5.1 %.
3. The two families disagree on ability: absolute walls rise with slower t20 (×1.25), peer-relative walls fall
   (×0.21), mostly because slow runners' peer groups fade more (F5 decomposition).
4. Walls repeat within runners (V4 odds ratios 3.2–6.1).

## Decisions taken during the feasibility study

D14–D20 (checkpoint 1), D21 (D13 lifted; guard clarified), D22 (non-finishers), D23 (`wall_felt30`
descriptive), D24 (missing sex; adopted at the plan freeze, extended to sex X by D29), D25 (δ = 0.25), D26 (strictly earlier history),
D27 (test prevalence shift). Label parameters frozen 2026-11-29 (commit "Freeze labels").

## Open points for the frozen analysis plan (`p06-analysis-plan-v1`)

*All 17 points are resolved by `research/analysis_plan_v1.md` (D28) and its pre-tag corrections (D29); see
`research/plan_consistency_check.md`. The list below is kept as written at checkpoint 5.*

Data and samples
1. **D24 — missing sex**: validate (exclusion in every period + no-sex robustness model).
2. **External validation (D20)**: build the race mapping table (duplicate city keys), list the non-core D16
   editions of 2023–2026 with verified timing (Madrid included), run F12 on them; counts only before modelling.
3. Freeze `config/splits.yaml` (`frozen: true`) with the confirmed holdout years.

Features
4. Missing-value rules, fitted in folds: history features structurally missing for 75.6 % of training rows
   (indicator + constant vs model-only-on-returners), New York 2026 temperature, age bands.
5. Confirm the real-time status of `edition_median_drift` and `t20_pct_rank_edition_sex` (they use the whole
   field at 20 km) or replace them with a version computed from earlier runners only.
6. Implicit-goal grid (2:30 to 6:30 every 30 min) and over-ambition definition (best observed marathon in the
   release).

Models and evaluation
7. M1 specification: spline basis and knots, the a-priori interactions (drift × temperature, sex × pace),
   class weights or not.
8. M2 / M3 tuning: search space and budget (F14: ~25 s per LightGBM fit, ~2 h for 50 configurations × 5 folds).
9. Confirm the thresholds left open in the protocol: H3 ΔPR-AUC < 0.02; calibration acceptance (slope 0.8–1.2,
   intercept near 0); the leakage-audit trigger ("implausibly high PR-AUC", §7.7) as a number.
10. H2 population: returning runners = ≥ 1 strictly earlier main-linked marathon (D26); minimum coverage per
    race for per-race H2 results (Dutch races 7–13 %).
11. Threshold surface (§4.4) and δ grid (D25): which metrics per cell, and whether they enter H5 or stay
    descriptive (number of models to fit).
12. Per-race test results cover 8 races (no Marine Corps test edition); Marine Corps only in training and
    leave-one-race-out; keep the without-Boston LORO sensitivity.
13. Temperature beyond the training range (validation 20.7 °C): flagging rule for out-of-range editions.

Hypotheses and reporting
14. H7 (construct validity of `wall_v2` vs `wall_smyth30`): the V1–V6 checks are already done descriptively;
    decide whether H7 is reported from the feasibility results or needs pre-specified criteria.
15. H0 gap: wording of the descriptive explanation (sample composition, returners, race weights).
16. Remaining sensitivity analyses to schedule: peers stratified by sex (§4.5), COVID-era exclusion (§8),
    grouping by person (§8), `medium` links (D2).
17. Protocol version bump (v0.1 → v1.0) and the data card / citation text for the public repository.
