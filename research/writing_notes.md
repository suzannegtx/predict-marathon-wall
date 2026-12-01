# Project 06 — Notes for the write-up (limitations and nuances)

Living note, started 2026-11-29, updated 2026-11-30 (stop 3, before the test evaluation). Points to carry into the LinkedIn posts and any preprint. Not part of the frozen analysis plan.

## Nuances to state carefully

1. **"The wall is a continuum" is a population-level finding.** With 5 km splits, finishers only and the slowdown averaged over 30–40 km, the distribution of late slowdown relative to peers is unimodal (F5, D25). This does **not** show that the wall is gradual for an individual runner: switch-like collapses occurring at different kilometres, partial depletions, fuelling, the 5 km resolution and missing withdrawals can all blur a two-group mechanism into one curve. Settling the individual mechanism would need km-level splits or physiological data.
2. **The 25 % threshold of `wall_v2` is a convention**, applied because the mixture found no natural boundary (pre-specified fallback of D17). It mirrors Smyth's 25 %, measured against peers instead of the runner's own start. Results are shown across a threshold grid and with the continuous severity model, so conclusions do not hinge on 25 %.
3. **Prediction is not prevention.** The data are observational. A high predicted risk for fast starters does not show that slowing down at 20 km avoids the wall. Never phrase results as training or racing advice.
4. **Complementary to Smyth (2021), not a challenge.** Same reference definition; our prevalence is higher (training: men 36.5 %, women 24.7 % for `wall_smyth20` vs 28 % / 17 %), partly explained by experience (his main analysis uses returning runners) and by race mix (9 large city races vs 270 races). Berlin and Amsterdam are close to his figures.
5. **Two label families behave differently with ability:** slower runners hit the absolute wall more often (`wall_smyth30`, ×1.25 slowest vs fastest decile) but the peer-relative wall less often (`wall_v2`, ×0.21). Explain why both can be true.
6. **Ranking vs level.** A model can rank runners well (who is more at risk than whom) while getting the level of risk wrong (how many walls to expect). PR-AUC and ROC-AUC measure the first, calibration the second. Explain the difference before showing results.
7. **"Better than chance" in plain words.** Translate PR-AUC into "the 10 % of runners flagged as most at risk contain X % of the walls" (chance = 10 %).

## Preliminary observations (validation 2021–2022 and training-period checks — not test results)

To be confirmed or contradicted by the single test evaluation; never quote them as results.

- No leakage alarm. Validation PR-AUC: `wall_smyth30` 0.55–0.58 (prevalence 0.32); `wall_v2` ≈ 0.105 (prevalence 0.039). Top 10 % predicted risk captures ≈ 21–22 % of `wall_smyth30` walls and ≈ 30 % of `wall_v2` walls.
- History adds little on validation (≈ +0.02 PR-AUC).
- Calibration: good for `wall_v2` (slopes ≈ 1); poor for M1 on `wall_smyth30` (slope 0.68, intercept −0.26). Hotter validation editions than any training edition (Chicago 2021, 20.7 °C; New York 2022, 19.9 °C) have 43 % walls and are under-predicted (O/E 0.68 for M1, 0.84 for M2).
- Leave-one-race-out (training years): ranking transfers across races (ROC-AUC 0.66–0.77), risk level does not (0/9 races "acceptable" for `wall_smyth30`). `wall_v2` is less dispersed than `wall_smyth30` with M1 (SD log O/E 0.27 vs 0.38), barely with M2 (0.28 vs 0.30).
- The leakage alarm rule (PR-AUC > 0.90) is ill-suited to very common events: a threshold-grid cell with 69 % prevalence reached 0.874 without any leak. Lesson for future plans: express the alarm relative to prevalence.

## Limitations (to list with every result)

- Conditional on finishing: 22 core non-finishers with a 20 km split, no starter counts (D22). Collapses ending in a withdrawal are not observed.
- 5 km resolution: onset and abruptness measured coarsely.
- Pace-based proxy: a slowdown may be an injury, a stop or deliberate easing.
- History covers only marathons present in the release (24–33 % of runners have one; Dutch races 7–12 % in test).
- Field-context features (t20 rank, edition drift) use the whole field's first 20 km; in real time, slower runners pass 20 km later.
- Prevalence shift of `wall_smyth30` in test (24.9 % vs 31.4 % in training, D27); validation temperatures up to 20.7 °C vs 19.1 °C in training (trees cannot extrapolate).
- Missing sex concentrated in three test editions (D24); New York 2026 excluded (no temperature); Marine Corps has no test edition.
- Nine large city marathons: results may not transfer to small or trail races. External validation covers 18 editions of 11 other races (2023–2026), without age.
- M1 is not recalibrated (plan): its probabilities for `wall_smyth30` are poorly calibrated; M2 is Platt-recalibrated on validation.

## Lessons for future projects (compute and design)

- Search hyperparameters on a subsample of training editions (or with successive halving), fit the final model on all data.
- 3 folds instead of 5 when data are abundant.
- Cap BLAS threads for logistic regression (≈ 4): L-BFGS on large dense matrices is memory-bound.
- Plan an early leakage check on the first finished model.
- Actual training time: 4.4 h for 573 tasks (≈ 60 % of the estimate) on an i7-1360P laptop.

## Possible angles (to choose after the results, not before)

- "The wall doesn't exist — at least not the way you think" (continuum).
- "Half of what we call the wall is the hill" (Heartbreak Hill: 19 % → 4 % after peer normalisation).
- "Can you see it coming at 20 km?" (H1, H2).
- "On hot days, the model gets it wrong" (H4, calibration).
- Behind the scenes: frozen plan, leakage guard, permuted-label test.

## Courtesy and citation

- Cite Smyth (2021) and the Pace Notes release (A. Kam, CC BY 4.0) in every post.
- Inform Andrew Kam before publishing.
