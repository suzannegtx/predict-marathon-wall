# Model card — Project 06, *Can we predict hitting the marathon wall?*

Format: *Model Cards for Model Reporting* (Mitchell et al., 2019). Written for a non-specialist reader; technical
details are in the reports linked at the end. Data: see [`DATA_CARD.md`](DATA_CARD.md).

**In one paragraph.** At the 20 km mark of a marathon, these models give each finisher a risk score for a severe
slowdown after 30 km ("hitting the wall"). On races and years they never saw, they rank runners clearly better
than a runner's profile alone: the 10 % of runners they flag as most at risk contain about a quarter of the
classic walls and about a third of the sudden collapses, against 10 % by chance. Most walls remain unforeseeable
at 20 km from these data. The models were built to **measure how predictable the wall is**, not to advise anyone.

## 1. Model details

| Model | What it is | Information used |
|---|---|---|
| **B1** (baseline) | A lookup table: the wall rate of runners with the same sex, age band and speed tenth at 20 km within the race, in the training years | Runner profile only |
| **M1** | Logistic regression (adds up the effects of the variables on the log-odds of the wall), with smooth curves for continuous variables | Race-day information known at 20 km: the four 5 km paces, pace drift, speed and rank at 20 km, sex, age band, race, start temperature, how the whole field is drifting |
| **M1-H** | M1 plus the runner's earlier marathons | As M1, plus history (runners with an earlier linked marathon) |
| **M2** | LightGBM (many small decision trees, each correcting the previous ones), recalibrated by Platt scaling on the validation years | As M1 |
| **M2-H** | M2 plus history, recalibrated by Platt scaling | As M1-H |
| **M3** | LightGBM quantile regression of a continuous severity score (exploratory) | As M1 |

- **Two targets ("labels"), fixed before any model was trained:**
  - `wall_smyth30`: at least one 5 km segment after 30 km run at least 25 % slower than the runner's own 5–20 km
    pace (Smyth, 2021). About one finisher in four.
  - `wall_v2`: a sudden, sustained slowdown starting between 25 and 40 km, at least 25 % worse than runners of
    similar speed in the same race. About one finisher in 25.
- **Rule for every feature:** knowable at 20 km or before the start (each feature declares `available_at_km`; a
  test fails on any value above 20).
- **Versions and freezes.**
  - Analysis plan frozen by the git tag `p06-analysis-plan-v1` (commit `fe4557d`) before any model existed.
  - Main models frozen by the annotated tag **`p06-models-frozen`** (commit `e11fb50`, 2026-11-30): 44 files
    fingerprinted (SHA-256) in `models/manifest.json`, before any test row was read.
  - Robustness models (39) frozen by the annotated tag **`p06-robustness-frozen`** (commit `dde6359`,
    2026-12-01), fingerprints in `models/robustness/manifest.json`.
  - Model files themselves are not published (see §2); only the manifests are versioned.
- **Developed by:** *Beyond the Numbers* — Project 06 (research and outreach), 2026. Fixed seed 20261129.
- **Code licence:** to be decided. Data licence: CC BY 4.0 (Pace Notes release, A. Kam).

## 2. Intended use

- **Intended:** research and science communication on **how predictable the marathon wall is at 20 km**, from
  public race results: which information helps, how much, for whom, and how stable this is across races and years.
- **Intended users:** researchers, data-curious runners and coaches, readers of the project's write-ups, who read
  **aggregated results**.
- **Out of scope — explicitly excluded:**
  - **No pacing, training or medical advice to any runner.** The data are observational: a high risk for some
    runners does not show that running differently would change the outcome.
  - **No individual decision** about a runner (race entry, selection, insurance, medical triage, coaching
    choices, in-race intervention).
  - **The models are not released as a tool**: no app, API or downloadable model; individual predictions never
    leave the analysis pipeline.
  - Not for half marathons, trail or small races, or runners who did not finish (see §4).

## 3. Factors

- **Groups examined (D36, after seeing the results, descriptive):** sex as published (never inferred), age band,
  speed tenth at 20 km within the race, race.
- **Conditions:** start temperature (the training races started between 0 and 19.1 °C), race, year.
- **Not available:** physiology, training, nutrition, km-level splits, weather beyond the start hour.

## 4. Training and evaluation data

Pace Notes public release (A. Kam, CC BY 4.0, DOI 10.6084/m9.figshare.34858428.v3); details, samples and
cleaning rules in [`DATA_CARD.md`](DATA_CARD.md).

| Period | Use | Size |
|---|---|---|
| ≤ 2019 | Training | Editions of 9 large city marathons (Amsterdam, Berlin, Boston, Chicago, Eindhoven, Hamburg, Marine Corps, New York, Rotterdam) |
| 2021–2022 | Validation: Platt recalibration, flag thresholds, leakage alarm | — |
| 2023–2026 | **Test, used once** | 25 editions of 8 races, **784,267 finishers** (New York 2026 left out of the main test: no start temperature) |
| 2023–2026 | External validation | 18 editions of 11 other races, 315,356 finishers (models without age and race) |

- **Population: finishers only.** The release has almost no non-finishers, so a collapse that ended in a
  withdrawal is never observed. Every risk here is the risk of a late collapse *among runners who finish*.
- Splits are by edition and by year, never by row. Rows without published sex M/F are excluded from the main
  analyses (sex is never inferred from names).

## 5. Metrics

- **PR-AUC** (area under the precision–recall curve, as *average precision*): how well the model puts the runners
  who hit the wall at the top of its list. A random ranking scores the **prevalence** (0.247 for `wall_smyth30`,
  0.040 for `wall_v2` on the test years).
- **Top-10 % capture** (D33): share of all walls found among the 10 % of runners with the highest score
  (chance = 10 %).
- **Calibration:** whether a "30 % risk" means about 30 % in reality. **O/E** = observed walls ÷ expected walls
  (1 = right level; < 1 = risk over-estimated). Plan rule: calibration slope 0.8–1.2 and |intercept| < 0.1.
- **Uncertainty:** 95 % confidence intervals from 2,000 bootstrap resamples of whole test editions.

## 6. Quantitative results (test years 2023–2026, single evaluation)

**Pre-registered tests (all four supported, Holm correction over the four).**

| Test | Question | Label | PR-AUC model / reference | Gain [95 % CI] |
|---|---|---|---|---|
| H1-a | Do race-day splits beat the runner's profile? (M1 vs B1) | `wall_smyth30` | 0.470 / 0.351 | **+0.119** [0.076; 0.175] |
| H1-b | same | `wall_v2` | 0.110 / 0.065 | **+0.045** [0.037; 0.053] |
| H2-a | Does an earlier marathon add something? (M1-H vs M1) | `wall_smyth30` | 0.477 / 0.449 | **+0.028** [0.018; 0.043] |
| H2-b | same | `wall_v2` | 0.117 / 0.093 | **+0.024** [0.020; 0.029] |

In plain words: race-day splits clearly beat a runner's profile; history adds a small but real gain. M1 ranks
runners 1.9 times better than chance for `wall_smyth30` and 2.75 times for `wall_v2`.

**Top 10 % flagged (D33, decided after seeing the results, descriptive).** Share of all walls among the 10 % of
runners with the highest score (chance = 10 %):

| Model | `wall_smyth30` | `wall_v2` |
|---|---|---|
| B1 (profile) | 16.3 % | 17.0 % |
| M1 | 23.0 % [19.9; 26.7] | 31.7 % [29.8; 33.2] |
| M2 | 24.1 % | 32.2 % |
| M1-H (with history) | 24.7 % | 35.1 % |
| M2-H (with history) | 26.6 % | 36.2 % |

Gain of M1 over B1: +6.7 points [3.7; 10.3] for `wall_smyth30`, +14.7 points [12.4; 16.8] for `wall_v2`. Even
the best model leaves about two thirds or more of the walls outside its top 10 %.

**Other results (exploratory).** LightGBM adds little over logistic regression (+0.021 and +0.005 PR-AUC). On 11
other races (external validation) the ranking holds (PR-AUC 0.52 for M2, `wall_smyth30`). Two equally good
models flag mostly the same runners (82–84 % of their top 10 % in common) but rely on different variables:
feature importance is not an explanation of the wall.

## 7. Calibration (level of risk)

- **`wall_v2`: right level overall.** M2 after Platt: O/E 1.04, calibration slope 1.02.
- **`wall_smyth30`: risk over-estimated on the test years.** O/E 0.91–0.94 (about 6–9 % fewer walls than
  predicted), in line with a lower Smyth wall rate in 2023–2026 (24.7 %) than in training (31.4 %). M1 is not
  recalibrated (by design) and shares this offset.
- **Level shifts by race.** Within every race the ranking holds, but each race's average risk level in the test
  years differs from what the training years implied: more walls than predicted in Eindhoven, Hamburg, Amsterdam,
  Chicago and New York, fewer in Berlin, Boston and Rotterdam (D36 addendum, descriptive). A real tool would need
  recalibration on recent editions of each race before quoting percentages.
- **No age-related miscalibration** once the global offset is set aside (0 of 32 age cells); a slight
  over-estimation for women on `wall_smyth30` and small shifts for the fastest and slowest tenth.
- **Outside the training temperature range, the level fails.** Berlin 2025 (19.8 °C) gets about twice too many
  predicted walls (O/E 0.45–0.53); hot external editions likewise (Singapore 2025, Stockholm 2024: O/E
  0.46–0.62). Within the training range, calibration does not drift with temperature.

## 8. Subgroups and robustness (summary)

- **Robustness (analysis plan §8, pre-specified; 39 separate models, frozen before their single test pass).**
  All 19 comparisons keep the conclusion (gain > 0, interval excluding 0): without the sex variable, without
  temperature, without field-context variables, trained without Boston, with history from weaker person links
  (`medium` and `medium_variant`), with two variants of the `wall_v2` definition, and **without the test runners
  who also ran a training race**. A monotone constraint on pace drift costs almost nothing. In plain words: the
  result does not depend on one race, one variable or on runners the model has already seen.
- **Subgroups (D36, added after the results, descriptive).** In every sex, age band, speed tenth and race, the
  models rank runners 1.5 to 5.4 times better than chance; the weakest groups are runners aged 60+, men,
  Eindhoven, the second-slowest speed tenth for `wall_smyth30` and the fastest tenth for `wall_v2`. No verdict and no multiplicity correction.

## 9. Ethical considerations

- **Data:** public results released under CC BY 4.0. No names, bib numbers, source URLs or runner identifiers in
  any output; no raw or row-level data in the repository; groups of fewer than 10 runners are suppressed.
- **Individual predictions never leave the pipeline**: only aggregates are published.
- **Sex** is the published category, never inferred from names; runners without published M/F are excluded from
  the main analyses and kept in a robustness check.
- **Risk of misuse:** a risk score could be misread as a verdict on a runner or as advice ("slow down at 20 km").
  Nothing here supports that: the study is predictive, not causal.
- **Fairness:** performance and calibration were examined by sex, age band, speed and race (§7–8); the largest
  differences are between races, not between groups of runners.

## 10. Caveats and recommendations

- **Finishers only**: collapses ending in a withdrawal are not observed.
- **5 km splits**: onset and abruptness are measured coarsely; a slow segment may be an injury, a stop or a
  deliberate easing, not a wall.
- **The 25 % threshold is a convention**; results hold across a grid of thresholds and with the continuous
  severity model (M3).
- **Nine large city marathons**; results may not transfer to small or trail races. History covers only marathons
  present in the release (one test runner in three).
- **Field-context features** use the whole field's first 20 km; in real time, slower runners pass 20 km later.
- **Ranking is not level**: use the scores to compare runners, not as percentages, unless recalibrated on recent
  editions of the same race; never beyond the training temperature range.
- **Prediction is not prevention.**

## References and further reading

- Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I. D., &
  Gebru, T. (2019). Model Cards for Model Reporting. *FAT\* '19*, 220–229. https://doi.org/10.1145/3287560.3287596
- Smyth, B. (2021). How recreational marathon runners hit the wall. *PLOS ONE* 16(5): e0251513.
- Kam, A. *Pace Notes: marathon and half-marathon results* (release pace-notes-marathon-half-20261113-1113).
  Figshare, doi:10.6084/m9.figshare.34858428.v3. CC BY 4.0.
- Project documents: [`research_protocol.md`](research_protocol.md) (decision log),
  [`research/analysis_plan_v1.md`](research/analysis_plan_v1.md),
  [`research/modelling/test_report.md`](research/modelling/test_report.md),
  [`research/modelling/robustness_report.md`](research/modelling/robustness_report.md),
  [`notebooks/02_results.ipynb`](notebooks/02_results.ipynb).
