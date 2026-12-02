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

## Test results (single evaluation, 2026-11-30, tag `p06-models-frozen`)

Deterministic: two runs, 26/26 output tables with identical SHA-256.

**Confirmatory (Holm over 4 tests, 2,000 edition resamples) — all four supported.**

| Test | Label | Comparison | PR-AUC model / reference | Δ PR-AUC [95 % CI] |
|---|---|---|---|---|
| H1-a | `wall_smyth30` (prevalence 24.7 %) | M1 vs B1 | 0.470 / 0.351 | +0.119 [0.076; 0.175] |
| H1-b | `wall_v2` (4.0 %) | M1 vs B1 | 0.110 / 0.065 | +0.045 [0.037; 0.053] |
| H2-a | `wall_smyth30` (23.1 %, with history) | M1-H vs M1 | 0.477 / 0.449 | +0.028 [0.018; 0.043] |
| H2-b | `wall_v2` (3.5 %, with history) | M1-H vs M1 | 0.117 / 0.093 | +0.024 [0.020; 0.029] |

How to say it: race-day splits clearly beat a runner's profile; history adds a small but real gain. M1's PR-AUC is 1.9× prevalence for `wall_smyth30` and 2.75× for `wall_v2`. For `wall_v2`, the 9.3 % of runners flagged by M1 contain 30.0 % of the walls (B1: 12.2 % flagged, 21.0 % of walls); with history, 8.7 % flagged contain 32.1 % (29.1 % without).

**Caveat on the pre-specified "top 10 %" effect sizes for `wall_smyth30`.** Thresholds frozen on validation (prevalence 31.8 %) flag only 2.6 % of test runners (prevalence 24.7 %), so the "capture" comparison with B1 compares groups of very different sizes. A same-size comparison (top 10 % of test scores) is added as a post-hoc descriptive analysis (D33); both are reported.

**D33 (post hoc, descriptive): share of walls among the 10 % of test runners with the highest score** (chance = 10 %).

| Model | `wall_smyth30` | `wall_v2` |
|---|---|---|
| B1 (profile table) | 16.3 % | 17.0 % |
| M1 | 23.0 % [19.9; 26.7] | 31.7 % [29.8; 33.2] |
| M2 | 24.1 % | 32.2 % |
| M1-H (with history) | 24.7 % | 35.1 % |
| M2-H (with history) | 26.6 % | 36.2 % |

Gaps: H1-a +6.7 pts [3.7; 10.3], H1-b +14.7 pts [12.4; 16.8], H2-a +1.3 pts [0.8; 2.1], H2-b +4.8 pts [3.9; 5.9]. Plain message: "the 10 % of runners the model flags at 20 km contain about a third of the peer-relative walls — three times chance, nearly twice what the runner's profile alone gives".

**H7 heat check — non-replication for peer-relative labels.** Correlation between start temperature and wall rate by edition: training vs test — `wall_smyth30` 0.45 / 0.49, `wall_smyth20` 0.44 / 0.48, `wall_felt30` 0.43 / 0.41 (replicated); **`wall_v2` 0.12 (n.s.) / 0.58 (p = 0.003)** and **`wall_rel` 0.16 / 0.50** (not replicated). So the claim "peer normalisation absorbs heat" does **not** hold on the test editions. Peer normalisation removes what affects all peers alike (course profile); a hot day may instead widen the spread of responses within peers, which a peer-relative label would still capture (hypothesis, not tested). D34 (post hoc) rules out a single-edition artefact: leave-one-edition-out ρ for `wall_v2` stays between 0.55 and 0.62 (0.61 without Berlin 2025). The non-replication stands. Between-edition association, not an effect of heat on runners. Wording: "on the hill segments checked, peer-relative onsets are not over-represented; for heat, the training-period result did not replicate".

**Hills (V2) replicated on test (D34).** Ratio of wall onsets on a hill vs flat courses (1 = no hill effect), training → test: Boston 30–35, `wall_smyth30` 1.26 → 1.44, `wall_v2` 0.98 → 1.03 (no effect in both periods); New York 20–25, `wall_smyth20` 2.90 → 3.11. The absolute definitions are pulled by hills, the peer-relative one is not.

**Model agreement measured (D34).** M1 and M2 share 82–84 % of their top-10 % flagged runners (chance 10 %); rank correlation of scores 0.95–0.96. Message: "the models largely agree on who is at risk, but not on why".

**Exploratory (no correction).**
- H3: LightGBM gains +0.021 PR-AUC over logistic regression for `wall_smyth30` (just above the 0.02 "little gain" line), +0.005 for `wall_v2`.
- Calibration: `wall_v2` well calibrated over time (M2 after Platt: slope 1.02, O/E 1.04). `wall_smyth30` over-predicted on test (O/E ≈ 0.91–0.92), consistent with its lower test prevalence: the peer-relative label is the more stable one.
- Heat (H4a): within the training temperature range, model calibration does not drift with temperature (ρ ≈ 0 for M1 and M2; B0, which ignores conditions, ρ = 0.49). Beyond the range, models fail: Berlin 2025 (19.8 °C) gets about twice too many predicted walls (O/E 0.45–0.53); same for hot external editions (Singapore 2025, Stockholm 2024: O/E 0.46–0.62). Message: the models learned heat inside the range they saw, not beyond it.
- External validation (18 editions, 11 other races, no age or race features): ranking holds (PR-AUC 0.52 for M2, `wall_smyth30`).
- Drift at 20 km alone (B2): wall rate rises from 13 % (drift 0.98–1.00) to 49 % (drift ≥ 1.10).
- Decision curves: M1 and M2 beat "flag everyone / no one" and B1 across the whole threshold grid.
- Interpretation: for `wall_v2`, logistic regression and LightGBM broadly agree on which feature blocks matter (ρ = 0.70); for `wall_smyth30` they do not (ρ = 0.20; demographics on top for M1, pacing for M2), and six continuous features change sign between models. **The models agree on who is at risk (82–84 % overlap of their top 10 %, D34) but not on why**: do not present feature importance as an explanation of the wall.

## Robustness (plan §8, pre-specified) and subgroups (D36, post hoc) — session 4, 2026-12-01

Separate freeze (tag `p06-robustness-frozen`), single evaluation run twice with identical hashes.

- **All 19 robustness comparisons hold** (same sign, 95 % CI excluding 0). H1-a stays between 0.116 and 0.129 (main 0.119), H1-b between 0.036 and 0.048 (main 0.045) without sex, without temperature (New York 2026 included), without field-context features, without Boston, and without runners already seen in training.
- History gain (H2) stays positive: 0.019–0.026 (main 0.024–0.028); lowest when runners seen in training are removed (R9). R5 history includes `medium` and `medium_variant` links.
- Without sex, the `wall_v2` gain drops most (0.045 → 0.036): sex carries real information for the peer-relative wall.
- Label variants: peers stratified by sex Δ = 0.036; stricter abruptness (γ = δ) Δ = 0.014, looser (γ = δ/4) Δ = 0.063 — gains vs B1 on the same label, levels not comparable with `wall_v2`.
- A monotone constraint on drift costs almost nothing (−0.006 / −0.001 PR-AUC) and stays above M1.
- Subgroups (192 cells): PR-AUC / prevalence ≥ 1.4 everywhere. Weakest groups: runners 60+, Eindhoven, men, t20 decile 8 (`wall_smyth30`) and the fastest decile (`wall_v2`).
- **Calibration by subgroup (post-hoc reading, D36).** 130 of 192 cells fall outside the plan's rule, but 120 of them on the intercept (level of risk), only 10 on the slope alone. Most of it is inherited: `wall_smyth30` is over-predicted on the whole test set (O/E 0.91–0.94) and M1 is not recalibrated. Reading each cell relative to its model's global calibration (a convention chosen after the results, approximate on the logit scale), what remains is:
  - **no age-specific miscalibration**;
  - women slightly over-predicted for `wall_smyth30` (residual −0.12, just beyond the 0.1 line);
  - the fastest and slowest t20 deciles slightly under-predicted (residual 0.11–0.21);
  - **mainly race-level shifts**, in the same direction whatever the label and model: under-predicted risk in Eindhoven, Hamburg, Amsterdam, Chicago and New York; over-predicted in Berlin, Boston and Rotterdam. Ranking holds within every race.
  - Message (corrected after the independent review): "the model ranks runners well everywhere; no age group is worse calibrated than the model as a whole (post-hoc reading), but the average risk level of a given race drifts from year to year, so a real tool would need recalibration on each race's recent editions". Do **not** write "percentages are reliable across ages": under the plan's rule, 18 of 32 model × label × age cells fail, mostly because the model as a whole is miscalibrated for `wall_smyth30`. The data do not show why races drift.
- Even M2 after Platt on `wall_v2`, the best-calibrated model overall (7 of 24 cells outside the rule), is off mainly by race (Amsterdam, Boston, Chicago, Eindhoven, Hamburg).
- Plain message: "the result does not depend on one race, one variable or on runners the model has already seen".
- Incident: the first evaluation pass took 8 h 48 instead of about 1 h 15. Windows log: sleep at 23:56 **on battery**, hibernation 00:42–07:29; the sleep block does not hold on battery. Results unaffected (deterministic, identical hashes). Lesson: long runs only on mains power.

## Preliminary observations (validation 2021–2022 and training-period checks)

- No leakage alarm. Validation PR-AUC: `wall_smyth30` 0.55–0.58 (prevalence 0.32); `wall_v2` ≈ 0.105 (prevalence 0.039).
- Calibration on validation: good for `wall_v2` (slopes ≈ 1); poor for M1 on `wall_smyth30` (slope 0.68, intercept −0.26). Hotter validation editions than any training edition (Chicago 2021, 20.7 °C; New York 2022, 19.9 °C) have 43 % walls and are **over-predicted** (O/E 0.68 for M1, 0.84 for M2; O/E < 1 means fewer walls observed than predicted). *Correction 2026-11-30: an earlier version of this note said "under-predicted", which contradicts the O/E definition.*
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
- Express calibration rules in percentage points rather than logit units, and plan recalibration by race on recent editions if probabilities are meant to be used as such.
- Express the leakage alarm relative to prevalence.
- Long runs on mains power only (Windows forces sleep on battery).
- Actual training time: 4.4 h for 573 tasks (≈ 60 % of the estimate) on an i7-1360P laptop.

## Independent review (2026-12-01) — wording rules adopted

A fresh Claude Code session reproduced the four confirmatory comparisons, their bootstrap intervals and the D33 captures from the saved predictions. The main conclusion holds. Wording rules that follow:

- **Retrospective, not live (tightened after the second review).** Every model is evaluated on runners who finished, a population known only after the race, so no variant is a live prediction. The main models also use field-context features computed on the whole field's 20 km splits. Write "using information recorded up to 20 km, evaluated retrospectively on finishers". R3 and D37b only show that the conclusions do not depend on the field-context features; never present them as "real-time" or "live" results.
- **Attribution.** H1 and H2 compare full models. The post-hoc ablation D37c shows that most of the H1 gain comes from the runner's own splits used with sex and age: a reduced M1 (paces 0–20 km, drift, CV, t20, sex, age) beats B1 by +0.139 [0.117; 0.162] for `wall_smyth30` and +0.039 [0.032; 0.048] for `wall_v2`; the other features (field rank, field drift, goal gap, temperature, race) add −0.020 [−0.046; 0.020] and +0.006 [0.002; 0.008]. Wording (tightened after the second review, which notes that D37 compares whole pipelines): "a model using only the runner's own splits up to 20 km, sex and age performs about as well as the full model (post-hoc ablation)"; never "the splits alone explain X %". Same for history: "adding history features improves ranking by …", not "history accounts for …".
- **Hills (tightened after the second review).** Give the numbers, not a claim of absence: on Boston 30–35, the ratio of wall onsets vs flat courses is 0.98 (training) and 1.03 (test) for `wall_v2`, against 1.26 and 1.44 for `wall_smyth30`. Write "close to 1 for the peer-relative wall, clearly above 1 for the classic definition, on the hill segments checked".
- **Heat.** The training-period neutralisation does not replicate on test (ρ = 0.58 for `wall_v2`).
- **p-values.** Report "0 of 2,000 resamples gave a non-positive difference" rather than "p < 0.001".
- **D33.** "Share of walls detected when 10 % of runners are flagged", always labelled post hoc; same for D34 and D36 wherever they appear.
- **Prior use of test rows.** Feasibility built test labels and computed test prevalences (as planned, D27); model scores on test were computed only after the freeze. Disclose it plainly.
- **Calibration claims** name the model, label and editions concerned. For age, always give the two numbers together: 18 of 32 cells fail the plan's rule; 0 of 32 exceed the post-hoc relative thresholds.

**Post-hoc checks after the review (D37, tag `p06-posthoc-frozen`, single evaluation run twice).**
- H2 without 2020 results in the history: +0.028 [0.018; 0.043] and +0.025 [0.021; 0.030] (main 0.028 / 0.024). 82 test runners lose their history. H2 holds.
- H2 without field-context features (real-time compatible): +0.048 [0.036; 0.053] and +0.027 [0.023; 0.031]. History still helps without them.
- On the test years, models without field-context features rank at least as well as the main models (history population: PR-AUC 0.513 vs 0.477 and 0.464 vs 0.449 for `wall_smyth30`). Together with R3 and the ablation: the extra context learned on the training years does not help on later years, possibly because race-level baselines drift (see calibration). Post hoc, exploratory; do not overstate.

## Possible angles (to choose after the results, not before)

- "The wall doesn't exist — at least not the way you think" (continuum).
- "Half of what we call the wall is the hill" (Heartbreak Hill: 19 % → 4 % after peer normalisation on training editions; the hill check V2 is replicated on test, D34).
- "Can you see it coming at 20 km?" (H1, H2): the flagged 10 % contain about a third of the peer-relative walls (D33, post hoc); a model using only the runner's own splits, sex and age does about as well as the full model (D37c, post hoc).
- "Models learn the heat they have seen, not beyond" (H4a: calibration stable within the training range, about 2× too many predicted walls on hotter editions).
- "Two definitions, two behaviours over time": the peer-relative wall stays calibrated on later years, the classic one does not.
- Behind the scenes: frozen plan, leakage guard, permuted-label test.

## Courtesy and citation

- Cite Smyth (2021) and the Pace Notes release (A. Kam, CC BY 4.0) in every post.
- Inform Andrew Kam before publishing.
