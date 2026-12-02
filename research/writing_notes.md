# Project 06 — Notes for the write-up (limitations and nuances)

Living note, started 2026-11-29, last updated 2026-12-01 (after the second independent review; aligned with the public documents). Points to carry into the LinkedIn posts and any preprint. Not part of the frozen analysis plan.

**Scope sentence to use everywhere:** "using information recorded up to 20 km, evaluated retrospectively on finishers". No result in this study is a live prediction.

## Nuances to state carefully

1. **"No clear boundary between fading and collapsing" is a population-level finding.** Among finishers, with 5 km splits and the slowdown averaged over 30–40 km, the pooled distribution of late slowdown relative to peers is unimodal at the available resolution (F5, D25). The mixture fits neither establish nor rule out latent populations, and this says nothing about whether the wall is gradual or sudden for an individual runner: switch-like collapses at different kilometres, partial depletions, fuelling, the 5 km resolution and missing withdrawals can all blur two groups into one curve.
2. **What `wall_v2` is.** A runner whose pace relative to peers (same edition, same 20 km time group) becomes at least 25 % slower than their own early relative pace (5–20 km), from an onset between 25 and 40 km, sustained to the end, with an abrupt onset. The 25 % is a convention: the mixture found no natural boundary, so the pre-specified fallback of D17 was applied. Results are also shown across a threshold grid and with a continuous severity model.
3. **Prediction is not prevention.** The data are observational. A high predicted risk for fast starters does not show that slowing down avoids the wall. Never phrase results as training, pacing or medical advice.
4. **Complementary to Smyth (2021), not a challenge.** Same reference definition; our prevalence is higher (training: men 36.5 %, women 24.7 % for `wall_smyth20` vs 28 % / 17 %), partly explained by experience (his main analysis uses returning runners) and by race mix (9 large city races vs 270 races). Berlin and Amsterdam are close to his figures.
5. **Two label families behave differently with ability:** slower runners hit the classic wall more often (`wall_smyth30`, ×1.25 slowest vs fastest decile) but the peer-relative wall less often (`wall_v2`, ×0.21).
6. **Ranking vs level.** A model can rank runners well (who is more at risk than whom) while getting the level of risk wrong (how many walls to expect). PR-AUC and ROC-AUC measure the first, calibration the second. Prevalence is the chance benchmark of PR-AUC. Real example: Eindhoven, M2 on `wall_v2`: 2.6× better than chance at ranking, but 448 walls predicted for 589 observed.
7. **"Better than chance" in plain words.** "When the 10 % of finishers with the highest scores are flagged, they contain X % of the walls" (chance = 10 %; post hoc, D33).

## Confirmatory results (one frozen evaluation, replayed for determinism; tag `p06-models-frozen`)

Holm over 4 tests, 2,000 edition resamples; for each test, 0 of 2,000 resamples gave a non-positive difference. All four supported.

| Test | Label | Comparison | PR-AUC model / reference | Δ PR-AUC [95 % CI] |
|---|---|---|---|---|
| H1-a | `wall_smyth30` (prevalence 24.7 %) | M1 vs B1 | 0.470 / 0.351 | +0.119 [0.076; 0.175] |
| H1-b | `wall_v2` (4.0 %) | M1 vs B1 | 0.110 / 0.065 | +0.045 [0.037; 0.053] |
| H2-a | `wall_smyth30` (23.1 %, with history) | M1-H vs M1 | 0.477 / 0.449 | +0.028 [0.018; 0.043] |
| H2-b | `wall_v2` (3.5 %, with history) | M1-H vs M1 | 0.117 / 0.093 | +0.024 [0.020; 0.029] |

How to say it: "the information recorded up to 20 km ranks finishers clearly better than a table based on sex, age and 20 km time group; adding history features improves ranking by +0.028 / +0.024 PR-AUC". M1's PR-AUC is 1.9× prevalence for `wall_smyth30` and 2.75× for `wall_v2`.

**Pre-specified captures at the thresholds frozen on validation.** For `wall_v2`, M1 flags 9.3 % of finishers, who contain 30.0 % of the walls (B1: 12.2 % flagged, 21.0 % of walls); with history, 8.7 % flagged contain 32.1 % (29.1 % without). For `wall_smyth30`, the frozen thresholds flag only 2.6 % of test finishers (validation prevalence 31.8 % vs test 24.7 %), so these captures compare groups of very different sizes: always show them next to D33.

**D33 (post hoc): share of walls among the 10 % of test finishers with the highest score** (chance 10 %; ties counted pro rata).

| Model | `wall_smyth30` | `wall_v2` |
|---|---|---|
| B1 (profile table) | 16.3 % | 17.0 % |
| M1 | 23.0 % [19.9; 26.7] | 31.7 % [29.8; 33.2] |
| M2 | 24.1 % | 32.2 % |
| M1-H (with history) | 24.7 % | 35.1 % |
| M2-H (with history) | 26.6 % | 36.2 % |

Gaps: H1-a +6.7 pts [3.7; 10.3], H1-b +14.7 pts [12.4; 16.8], H2-a +1.3 pts [0.8; 2.1], H2-b +4.8 pts [3.9; 5.9]. Plain message: "when 10 % of finishers are flagged by score, they contain about a third of the peer-relative walls: three times chance, nearly twice the profile table (post-hoc measure)". At this flagging budget, most walls remain outside the flagged group.

## Exploratory results (no correction)

- **H3:** LightGBM vs logistic regression: +0.021 PR-AUC [0.007; 0.029] for `wall_smyth30` (both Smyth gains above the 0.02 line), +0.005 for `wall_v2`.
- **Calibration on the test years (global):** `wall_v2` well calibrated (M2 after Platt: slope 1.02, O/E 1.04). `wall_smyth30` over-predicted (O/E ≈ 0.91–0.92), consistent with its lower test prevalence.
- **Heat:** within the training temperature range, the correlation between start temperature and O/E is small for M2 after Platt (0.29 / 0.24 on 24 editions), smaller than for B0, which ignores conditions (0.49), but not shown to be zero. Editions hotter than any training edition: for `wall_smyth30`, clearly over-predicted (Berlin 2025, 19.8 °C, O/E 0.45–0.53; external hot editions 0.46–0.62); for `wall_v2`, mixed (O/E 0.67–1.12).
- **External validation** (18 editions, 11 other races, models without age or race features): ranking holds (PR-AUC 0.52 for M2 on `wall_smyth30`).
- **Drift at 20 km alone (B2):** wall rate rises from 13 % (drift 0.98–1.00) to 49 % (drift ≥ 1.10).
- **Decision curves:** M1 and M2 above "flag everyone / no one" and B1 across the whole threshold grid.
- **Interpretation:** M1 and M2 have close PR-AUC and flag mostly the same finishers (82–84 % overlap of their top 10 %, rank correlation 0.95–0.96; D34, post hoc), but rely on different inputs (block rankings ρ = 0.70 for `wall_v2`, 0.20 for `wall_smyth30`; six continuous features change sign across the two labels). Feature importance describes the fitted functions, not the causes of the wall.

## Label validity on the test editions (H7, and D34 post hoc)

- **Heat — not replicated for the peer-relative labels.** Correlation between start temperature and wall rate by edition, training vs test: `wall_smyth30` 0.45 / 0.49, `wall_smyth20` 0.44 / 0.48, `wall_felt30` 0.43 / 0.41; **`wall_v2` 0.12 (n.s.) / 0.58**, **`wall_rel` 0.16 / 0.50**. Leave-one-edition-out ρ for `wall_v2` stays between 0.55 and 0.62 (D34): no single edition drives it. Between-edition association, not an effect of heat on runners. Possible reading, not tested: peer normalisation removes a slowdown shared by all peers in the same proportion; a hot day may widen differences between peers. The "replicated" flag is a descriptive rule; a difference in significance does not establish a difference between correlations.
- **Hills — give the numbers.** Ratio of wall onsets on a hill segment vs flat courses (1 = no hill effect), training → test, Boston 30–35: `wall_v2` 0.98 → 1.03; `wall_smyth30` 1.26 → 1.44. New York 20–25: `wall_smyth20` 2.90 → 3.11. Write "close to 1 for the peer-relative wall, clearly above 1 for the classic definition, on the hill segments checked".
- **Repeatability:** a wall in one edition goes with a wall in the next (odds ratio 3.7 for `wall_smyth30`, 6.0 for `wall_v2`, test editions).

## Robustness (plan §8, pre-specified) and subgroups (D36, post hoc)

Separate freeze (tag `p06-robustness-frozen`), one frozen evaluation replayed for determinism.

- **All 19 robustness comparisons hold** (same sign, 95 % CI excluding 0): H1-a 0.116–0.129 (main 0.119), H1-b 0.036–0.048 (main 0.045), without sex, without temperature (New York 2026 included), without field-context features, without Boston (Boston-only scope), and without finishers already seen in training.
- **H2** stays positive: 0.019–0.026 (main 0.024–0.028); lowest without finishers seen in training (R9). R5 history includes `medium` and `medium_variant` links.
- Without sex, the `wall_v2` gain drops most (0.045 → 0.036).
- Label variants: peers stratified by sex Δ = 0.036; stricter abruptness (γ = δ) 0.014; looser (γ = δ/4) 0.063 — gains vs B1 on the same label; levels not comparable with `wall_v2`.
- A monotone constraint on drift costs almost nothing (−0.006 / −0.001 PR-AUC).
- **Subgroups (192 cells):** PR-AUC / prevalence ≥ 1.4 everywhere. Weakest: runners 60+, Eindhoven, men, t20 decile 8 (`wall_smyth30`), fastest decile (`wall_v2`).
- **Calibration by subgroup:** 130 of 192 cells fall outside the plan's rule, 120 of them on the intercept (level), 10 on the slope alone; much of it is inherited from the global over-prediction of `wall_smyth30` and from M1 not being recalibrated. Under a post-hoc convention (each cell read relative to its model's global calibration, approximate on the logit scale, no interval):
  - **Age: always give both numbers** — 18 of 32 cells fail the plan's rule; 0 of 32 exceed the relative thresholds. Wording: "limited evidence of an additional age-specific miscalibration under this convention". Never "percentages are reliable across ages".
  - Women slightly over-predicted for `wall_smyth30` (residual −0.12); fastest and slowest t20 deciles slightly under-predicted (0.11–0.21).
  - **Races:** differences between races within the test years (each race against the overall test level; M2 and M2-H after Platt; 25 test editions). Higher observed than predicted in Eindhoven, Hamburg, Chicago and New York; lower in Berlin and Boston; Amsterdam and Rotterdam mixed. Not shown to be a change against each race's training years; the data do not show why. Wording: "a real tool would at least need its calibration checked race by race"; no claim that recalibration would fix it.
- Plain message: "the result does not depend on one race, one variable or on finishers the model had already seen".
- Run incident: the first robustness evaluation pass took 8 h 48 (Windows sleep on battery, hibernation 00:42–07:29); identical hashes on the replay.

## Post-hoc checks after the first review (D37, tag `p06-posthoc-frozen`)

- H2 without 2020 results in the history: +0.028 [0.018; 0.043] and +0.025 [0.021; 0.030] (main 0.028 / 0.024); 82 test finishers lose their history. H2 holds under the strict exclusion.
- H2 without field-context features: +0.048 [0.036; 0.053] and +0.027 [0.023; 0.031]. Shows only that the H2 conclusion does not depend on those two inputs; not a live result. Without them, both models rank the Smyth wall better than the main ones on these finishers, so the larger gap is not a gain of history alone; the difference between the two H2 gains was not tested.
- **Ablation (whole-pipeline comparison):** a model using only the runner's own splits up to 20 km (paces, drift, CV, t20), sex and age beats B1 by +0.139 [0.117; 0.162] (`wall_smyth30`) and +0.039 [0.032; 0.048] (`wall_v2`); the other inputs change PR-AUC by −0.020 [−0.046; 0.020] and +0.006 [0.002; 0.008]. Wording: "a model using only the runner's own splits up to 20 km, sex and age performs about as well as the full model (post-hoc ablation)"; never "the splits alone explain X %".

## Validation-period observations (2021–2022)

- No leakage alarm (validation PR-AUC `wall_smyth30` 0.55–0.58, prevalence 0.32; `wall_v2` ≈ 0.105, prevalence 0.039).
- Hotter validation editions than any training edition (Chicago 2021, 20.7 °C; New York 2022, 19.9 °C) were over-predicted (O/E 0.68 for M1, 0.84 for M2).
- Leave-one-race-out (training years): ranking transfers across races (ROC-AUC 0.66–0.77), risk level does not (0/9 races within the rule for `wall_smyth30`). `wall_v2` is less dispersed than `wall_smyth30` with M1 (SD log O/E 0.27 vs 0.38), by less with M2 (0.28 vs 0.30).

## Limitations (to list with every result)

- Retrospective and conditional on finishing: 22 core non-finishers with a 20 km split, no starter counts (D22). Collapses ending in a withdrawal are not observed; a live use would need an evaluation among starters, on data available at the scoring time.
- Field-context features use the whole field's first 20 km.
- 5 km resolution: onset and abruptness measured coarsely. Pace-based proxy: a slowdown may be an injury, a stop or deliberate easing.
- History covers only marathons in the release (24–33 % of finishers have one; Dutch races 7–12 % in test). History built before the cross-validation folds (affects the choice of settings at most, not the test). Same-date ties change a history feature for 95 test finishers (0.012 %).
- `wall_smyth30` prevalence lower in test (24.9 % vs 31.4 % in training, D27). Feasibility read test rows for data checks, labels and counts; model scores on test were computed only after the freeze.
- Missing sex concentrated in three test editions (D24); New York 2026 excluded from the main test (no temperature); Marine Corps has no test edition.
- Nine large city marathons; external validation covers 18 editions of 11 other races (2023–2026), without age.
- M1 is not recalibrated (plan); M2 is Platt-recalibrated on validation.

## Lessons for future projects

- Search hyperparameters on a subsample (or with successive halving); 3 folds when data are abundant; cap BLAS threads for logistic regression (≈ 4).
- Tune forward by edition, mask previous-wall labels of held-out editions, set categorical levels per fold.
- Plan an early leakage check on the first finished model; express the alarm relative to prevalence.
- Express calibration rules in percentage points; check calibration by race if probabilities are meant to be used.
- Record input data hashes at run time; long runs on mains power only.
- Actual training time: 4.4 h for 573 tasks (≈ 60 % of the estimate) on an i7-1360P laptop.

## Possible angles (to choose when writing, all within the scope sentence)

- "Can you see the wall coming by 20 km?" — among finishers, the flagged 10 % contain about a third of the peer-relative walls (D33, post hoc); a model using only the runner's own splits, sex and age does about as well as the full model (D37, post hoc).
- "No clear line between fading and collapsing" — population-level, finishers, 5 km splits.
- "Part of the classic wall is the hill" — Boston 30–35 ratios 1.26 → 1.44 for the classic definition vs 0.98 → 1.03 for the peer-relative one.
- "Ranking is not the same as knowing the level" — Eindhoven example; race-by-race calibration differences.
- "Hotter than anything seen in training" — classic wall clearly over-predicted on those editions; mixed for the peer-relative one.
- Behind the scenes: frozen plan, leakage guard, test opened once, two independent reviews with recomputed results.

## Courtesy and citation

- Cite Smyth (2021) and the Pace Notes release (A. Kam, CC BY 4.0) in every post.
- Inform Andrew Kam before publishing.
