# Model card — Project 06, *Can we predict hitting the marathon wall?*

Format: *Model Cards for Model Reporting* (Mitchell et al., 2019). Written for a non-specialist reader; technical
details are in the reports linked at the end. Data: see [`DATA_CARD.md`](DATA_CARD.md).

**In one paragraph.** Using information recorded up to 20 km, evaluated retrospectively on finishers, these
models give each finisher a risk score for a severe late slowdown ("hitting the wall"). Every model is evaluated
on runners who finished with a complete record of 5 km splits, a population known only after the race, so no
result is a live prediction at the 20 km crossing; two inputs of the main models also summarise the whole
field's 20 km splits (the robustness model R3 and the check D37b, without them, only show that the conclusions
do not depend on them). On races and years they never saw, the models rank runners clearly better than a lookup
of their profile. Ranking the evaluated finishers by score and flagging the top 10 % (D33, post hoc), the flagged
group contains about a quarter of the classic walls and about a third of the abrupt late slowdowns relative to peers, against 10 % by
chance; with the thresholds fixed in advance (pre-specified, D32), the flagged shares differ from 10 % (§6). At
that budget, most walls are outside the flagged group. The models were built to **measure how predictable the
wall is**, not to advise anyone.

## 1. Model details

| Model | What it is | Information used |
|---|---|---|
| **B1** (baseline) | A lookup table: the wall rate of runners with the same sex, age band and speed tenth at 20 km, in the training years (the tenth is computed within the edition; race and year are not lookup keys) | Runner profile and speed tenth |
| **M1** | Logistic regression (adds up the effects of the variables on the log-odds of the wall), with smooth curves for continuous variables | Information recorded up to 20 km: the four 5 km paces, pace drift, time at 20 km, sex, age band, race, start temperature; and two whole-field summaries (rank at 20 km within the edition, median drift of the field), computed after the race |
| **M1-H** | M1 plus the runner's earlier marathons | As M1, plus history (runners with an earlier linked marathon) |
| **M2** | LightGBM (many small decision trees, each correcting the previous ones), recalibrated by Platt scaling on the validation years | As M1 |
| **M2-H** | M2 plus history, recalibrated by Platt scaling | As M1-H |
| **M3** | LightGBM quantile regression of a continuous severity score (exploratory) | As M1 |

- **Two targets ("labels"), fixed before any model was trained:**
  - `wall_smyth30`: at least one 5 km segment after 30 km run at least 25 % slower than the runner's own 5–20 km
    mean pace (Smyth, 2021). About one finisher in four.
  - `wall_v2`: each pace is divided by the median pace of peers of similar speed in the same edition; the wall is
    a rise of this relative pace, against the runner's own early relative pace, of at least δ = 0.25 sustained to
    the finish, starting with a jump of at least 0.125 between 25 and 40 km. About one finisher in 25.
- **Rule for every feature:** refers to the runner's race up to 20 km or to information known before the start
  (each feature declares `available_at_km`; a test fails on any value above 20). The two whole-field summaries
  use other runners' 20 km splits, some recorded later, and the B1 decile is computed on the final field: hence
  a retrospective evaluation.
- **Versions and freezes.** Commits are those of this repository. The history was rewritten before publication
  (D39), so reports and run metadata may cite the earlier identifiers: the protocol (D39) gives the mapping.
  - Analysis plan frozen by the git tag `p06-analysis-plan-v1` (commit `b2f10e0`) before any predictive
    performance was measured on the real labels. The feasibility phase had only run technical checks on training
    years: models scored on shuffled labels (F13), and fitting times measured without any scoring (F14).
  - Main models frozen by the annotated tag **`p06-models-frozen`** (commit `650e576`, 2026-11-30 18:41 Chicago
    time): 44 files fingerprinted (SHA-256) in `models/manifest.json`, before any model was scored on test rows.
    The feasibility phase had read test rows, as planned (D27), to check data quality, build the labels and count
    walls per race; no model was fitted or scored on them.
  - Robustness models (39) frozen by the annotated tag **`p06-robustness-frozen`** (commit `6a7ef3c`,
    2026-11-30 22:41 Chicago time, 2026-12-01 UTC), fingerprints in `models/robustness/manifest.json`.
  - Post-hoc check models (6, D37, decided after the first AI-assisted review, by a
    separate session) frozen by the tag
    **`p06-posthoc-frozen`** (commit `e9478f3`, 2026-12-01), fingerprints in `models/posthoc/manifest.json`.
  - The test guard requires each tag and each manifest identical to its version at the tag, with every file hash
    matching. Model files themselves are not published (see §2); only the manifests are versioned.
  - Each test evaluation is one frozen evaluation, replayed once for determinism (identical hashes).
- **Developed by:** *Beyond the Numbers* — Project 06 (research and outreach), 2026. Fixed seed 20261129.
- **Licences:** code MIT (`LICENSE`); reports, tables, figures and this card CC BY 4.0 (`LICENSE-CC-BY-4.0`), with
  attribution to the Pace Notes release (A. Kam, CC BY 4.0) for everything derived from the data (README, NOTICE).

## 2. Intended use

- **Intended:** research and science communication on **how predictable the marathon wall is from information
  recorded up to 20 km**, evaluated retrospectively on public race results of finishers: which information helps, how much, for whom, and how stable this is across races and years.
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
| 2023–2026 | **Test, used once** | 25 editions of 8 races, **784,267 race results** (New York 2026 left out of the main test: no start temperature) |
| 2023–2026 | External validation | 18 editions of 11 other races, 315,356 race results (models without age and race) |

- **Population: finishers only.** The release has almost no non-finishers, so a collapse that ended in a
  withdrawal is never observed. Every risk here is the risk of a late collapse *among runners who finish*.
- Splits are by edition and by year, never by row. Rows without published sex M/F are excluded from the main
  analyses (sex is never inferred from names).
- **Use of test rows before the freeze.** As planned (D27), the feasibility phase read test rows to check data
  quality, build the labels (peer medians are computed within each edition) and count walls per race. Model scores
  and performance on test rows were computed only after the freeze.
- **History** uses earlier marathons of the same person (main links). It included the 2020 results for
  validation and test rows, against the written D20 exclusion (found by the first AI-assisted review); the 2020-free
  check is D37 P2a (§8).

## 5. Metrics

- **PR-AUC** (area under the precision–recall curve, as *average precision*): how well the model puts the runners
  who hit the wall at the top of its list. A random ranking scores the **prevalence** (0.247 for `wall_smyth30`,
  0.040 for `wall_v2` on the test years).
- **Top-10 % capture** (D33, post hoc): share of walls detected when the 10 % of runners with the highest score
  are flagged (chance = 10 %).
- **Calibration:** whether a "30 % risk" means about 30 % in reality. **O/E** = observed walls ÷ expected walls
  (1 = right level; < 1 = risk over-estimated). Plan rule: calibration slope 0.8–1.2 and |intercept| < 0.1.
- **Uncertainty:** 95 % confidence intervals from 2,000 bootstrap resamples of whole test editions.

## 6. Quantitative results (test years 2023–2026, one frozen evaluation replayed for determinism)

**Pre-registered tests (all four supported, Holm correction over the four; for each, 0 of 2,000 resamples gave a
non-positive difference).**

| Test | Question | Label | PR-AUC model / reference | Gain [95 % CI] |
|---|---|---|---|---|
| H1-a | Does a model using information recorded up to 20 km beat the profile lookup? (M1 vs B1) | `wall_smyth30` | 0.470 / 0.351 | **+0.119** [0.076; 0.175] |
| H1-b | same | `wall_v2` | 0.110 / 0.065 | **+0.045** [0.037; 0.053] |
| H2-a | Do history features (earlier marathons) improve ranking? (M1-H vs M1) | `wall_smyth30` | 0.477 / 0.449 | **+0.028** [0.018; 0.043] |
| H2-b | same | `wall_v2` | 0.117 / 0.093 | **+0.024** [0.020; 0.029] |

In plain words: a model using information recorded up to 20 km, evaluated retrospectively on finishers, ranks
runners clearly better than the profile lookup; adding history features improves ranking by +0.028 and +0.024
PR-AUC among runners with an earlier marathon. These tests compare complete pipelines, not single variables; a
model using only the runner's own splits up to 20 km, sex and age performs about as well as the full model
(post-hoc ablation, §8). M1 ranks runners 1.9 times better than chance for `wall_smyth30` and 2.75 times for
`wall_v2`.

**Top 10 % flagged (D33, decided after seeing the results, descriptive).** Share of all walls among the 10 % of
runners with the highest score (chance = 10 %):

| Model | `wall_smyth30` | `wall_v2` |
|---|---|---|
| B1 (profile) | 16.3 % | 17.0 % |
| M1 | 23.0 % [19.9; 26.7] | 31.7 % [29.8; 33.2] |
| M2 | 24.1 % | 32.2 % |
| M1-H (with history) | 24.7 % | 35.1 % |
| M2-H (with history) | 26.6 % | 36.2 % |

Gain of M1 over B1: +6.7 points [3.7; 10.3] for `wall_smyth30`, +14.7 points [12.4; 16.8] for `wall_v2`. At
this flagging budget, even the best model leaves about two thirds or more of the walls outside its top 10 %. With
the thresholds frozen on validation (the pre-specified version), the shares flagged differ from 10 %: for
`wall_v2`, the 9.3 % flagged by M1 contain 30.0 % of the walls (B1: 12.2 % flagged, 21.0 %); for `wall_smyth30`,
M1 flags only 2.6 % of runners (6.5 % of the walls), B1 12.2 % (19.7 %).

**Other results (exploratory).** LightGBM over logistic regression: +0.021 [0.007; 0.029] PR-AUC for
`wall_smyth30` (+0.033 with history), both above the plan's 0.02 "little gain" point; +0.005 for `wall_v2`. On 11
other races (external validation) the ranking holds (PR-AUC 0.52 for M2, `wall_smyth30`). M1 and M2 flag mostly
the same runners (82–84 % of their top 10 % in common; D34, post hoc, descriptive) but rely on different inputs:
feature importance describes the fitted models, not the causes of the wall.

## 7. Calibration (level of risk)

- **`wall_v2`: right level overall.** M2 after Platt, all runners, 25 test editions: O/E 1.04, calibration
  slope 1.02.
- **`wall_smyth30`: risk over-estimated on the test years.** M1 and M2 after Platt, all runners: O/E 0.92 and
  0.91; the history models reach 0.94 (about 6–9 % fewer walls than predicted), in line with a lower Smyth wall
  rate in the 2023–2026 test set (24.7 %) than in training (31.4 %). M1 is not recalibrated (by design).
- **Level shifts by race** (D36 addendum, post hoc, descriptive; M2 and M2-H after Platt, both labels). Within
  every race the ranking holds, but each race's average risk level departs from the overall test level: more
  walls than predicted in Eindhoven, Hamburg, Amsterdam, Chicago and New York, fewer in Berlin, Boston and
  Rotterdam (Amsterdam and Rotterdam have cells of both signs). This compares races within the test years, not
  each race with its training years. Quoting percentages for a given race would at least require checking
  calibration on recent editions of that race; whether a recalibration would fix the offsets was not tested.
- **Age** (same post-hoc convention): 18 of 32 age cells fail the plan's calibration rule as such; 0 of 32 cross
  the thresholds once each model's overall offset is set aside: limited evidence of an *additional* age-specific
  miscalibration, under a convention that keeps any shared error and has no interval. Slight over-estimation for
  women on `wall_smyth30` and small shifts for the fastest and slowest tenth. **Personal probabilities were not
  evaluated for deployment.**
- **Outside the training temperature range, the level fails for the Smyth wall.** Berlin 2025 (19.8 °C): O/E
  0.45 (M1) and 0.53 (M2 after Platt) for `wall_smyth30`, about twice too many predicted walls; 0.78 and 0.71 for
  `wall_v2`. Hot external editions (Singapore 2025, Stockholm 2024): O/E 0.46–0.62 for `wall_smyth30`, 0.67–1.12
  for `wall_v2`. Within the training range (24 editions), the correlation between O/E and temperature is
  0.06–0.40 depending on model and label, smaller than for the average-rate model B0 (0.50 and 0.63), and not
  shown to be zero.

## 8. Subgroups and robustness (summary)

- **Robustness (analysis plan §8, pre-specified; 39 separate models, frozen before their single test pass).**
  All 19 comparisons keep the conclusion (gain > 0, interval excluding 0): without the sex variable, without
  temperature, without field-context variables, trained without Boston, with history from weaker person links
  (`medium` and `medium_variant`), with two variants of the `wall_v2` definition, and **without the test runners
  who also ran a training race**. A monotone constraint on pace drift costs almost nothing. In plain words: within
  the variations tested, the result does not depend on Boston, on the sex, temperature or field-context inputs,
  or on runners the model has already seen. R3 (no field-context input, still evaluated retrospectively on
  finishers): H1 gain 0.122 (`wall_smyth30`) and 0.043 (`wall_v2`); it shows that the conclusion does not depend
  on the field-context features.
- **Checks after the first AI-assisted review (D37, post hoc, decided after the results; 6 models frozen by
  `p06-posthoc-frozen`).** (a) H2 with a history rebuilt without the 2020 results: +0.028 [0.018; 0.043]
  (`wall_smyth30`) and +0.025 [0.021; 0.030] (`wall_v2`), as the main result. (b) H2 without the two whole-field
  inputs (M1-H and M1 both without them, still evaluated retrospectively on finishers): adding history features
  improves ranking by +0.048 [0.036; 0.053] and +0.027 [0.023; 0.031]; this shows only that the history gain does not
  depend on those inputs (both pipelines without them also rank the Smyth wall better than the main ones). (c) An M1
  that only sees the runner's own 0–20 km splits (four paces, drift, variability, time at 20 km), sex and age band
  beats B1 by +0.139 [0.117; 0.162] and +0.039 [0.032; 0.048]; adding the rank in the field, field drift, goal
  gap, temperature and race changes PR-AUC by −0.020 [−0.046; 0.020] and +0.006 [0.002; 0.008]. So a model using
  only the runner's own splits up to 20 km, sex and age performs about as well as the full model (post-hoc
  ablation). These are whole-pipeline comparisons (the reduced M1 also differs from B1 in model form), not
  attributions to single features.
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
- **Fairness:** performance and calibration were examined by sex, age band, speed and race (§7–8; D36, post
  hoc); the largest calibration differences are between races, not between groups of runners.

## 10. Caveats and recommendations

- **Finishers only**: collapses ending in a withdrawal are not observed.
- **5 km splits**: onset and abruptness are measured coarsely; a slow segment may be an injury, a stop or a
  deliberate easing, not a wall.
- **The 25 % threshold is a convention**; results hold across a grid of thresholds and with the continuous
  severity model (M3).
- **Nine large city marathons**; results may not transfer to small or trail races. History covers only marathons
  present in the release (one test runner in three).
- **Retrospective**: field-context features use the whole field's first 20 km; in real time, slower runners pass
  20 km later. A live use would need an evaluation on the data available at the scoring time, among starters.
- **Ranking is not level**: use the scores to compare runners, not as percentages, unless calibration has been
  checked on recent editions of the same race; never beyond the training temperature range.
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
