# Consistency check — analysis plan v1 vs protocol (D1–D28) vs code

Date: 2026-11-29, before the tag `p06-analysis-plan-v1`. Checked: `analysis_plan_v1.md`, `research_protocol.md`
(D1–D28), `config/labels.yaml`, `config/splits.yaml`, `src/wall/features.py` (registry), `src/wall/labels.py`.
Nothing substantive was changed; each point needs a decision.

**Result: 5 contradictions, 9 ambiguities → tag not created.**

## Consistent (no action)

- Periods and holdout years (plan §2, protocol §8, `splits.yaml`, now frozen); 78 / 14 / 26 editions.
- Labels and parameters (plan §3 vs `labels.yaml`): Smyth s = 0.25, 5 km, cumulated (D15); `wall_v2` δ = 0.25,
  γ = 0.125 (D25); threshold surface and δ grid; `wall_felt30` descriptive (D23); `wall_rel` 0.25.
- Plan §1 statements match what was computed (training-only label work; F13 permuted; F14 fit time only).
- Missing sex figures (9,221 test rows, 92 % in three editions), temperature range [0.0, 19.1] °C, Marine Corps
  without validation / test editions: match F8, F10, F12.
- External validation rules (plan §2, §7) match D20 (a–d); 11 unverified editions excluded, as stated in D20.
- History rules (plan §4) match D26 and `features.history_features`; over-ambition formula identical.
- Confirmatory family (plan §6) matches protocol §9.3 (H1, H2 × two primary labels, Holm).

## Contradictions

| # | Where | Plan says | Protocol / code says | Proposed resolution |
|---|-------|-----------|----------------------|---------------------|
| C1 | Feature registry | §4 + D28: no `year`, no COVID flag; `age_band_common` only | `features.REGISTRY` still has `year`, `covid_era`, `age_band_race` | Remove the three features from the registry (code follows D28) |
| C2 | Implicit goal | §4: targets {2:30, …, 6:00}, signed distance **in minutes, clipped to [−15, +15]** | Registry `goal_gap_s`: targets 2:30–6:30, seconds, not clipped | Rename `goal_gap_min`, grid to 6:00, clip ±15 |
| C3 | Missing values | §4: "Cold-start features have no missing values after the data rules of §2" | `age_band_common` is missing for 154 training and 71 test pacing rows with sex M/F (0 in validation) | Either exclude these rows (new data rule) or impute inside folds (median / "missing" category); plan §4 wording to change |
| C4 | Missing sex count | §2: D24 excludes "rows without published sex M/F (9,221 test rows …)" | 9,221 counts rows with **no** sex only. Rows with published sex **X** also fall outside M/F: 785 test, 58 validation, 0 training. Excluding non-M/F removes 10,006 test rows | Decide whether X rows are excluded (rule "M/F", §9 counts already applied it) and correct the 9,221 figure, or keep X rows and drop the "M/F" wording |
| C5 | Robustness, recalibration | §8: "without validation-period COVID editions for recalibration (Platt fitted on 2022 only)" | Protocol §8 and P01 config: COVID era = 2021–2022 (P01 `covid_era_years` 2020–2022), so 2022 is itself a COVID-era edition | Reword (e.g. "without 2021, the year of reduced fields") or define which editions count as COVID-affected |

## Ambiguities

| # | Where | Question | Default I would apply |
|---|-------|----------|-----------------------|
| A1 | §6 H2 population | Inside the main test set (without New York 2026), or all test runners with history? | Inside the main test set (§2 "for every model"); §9 counted this way (261,100) |
| A2 | §5 M2 | Number of trees of the final model after early stopping inside folds | Mean best iteration across the 5 folds of the selected configuration |
| A3 | §5 M1 | M1 lists splines for paces, drift, CV, t20, temperature; the t20 percentile rank, edition median drift and goal distance are not listed | Linear terms (goal distance clipped), or add them to the spline list |
| A4 | §2 temperature flag | Rule names validation and test editions; two external editions are outside [0.0, 19.1] °C (Singapore 2025: 23.5 °C, Stockholm 2024: 25.6 °C) | Apply the same flag to external editions |
| A5 | §4 field-context features | Edition median drift and t20 rank: computed before or after the D24 exclusion? | After D24 (same rows as the model) |
| A6 | §4 history vs protocol §6 | Plan: previous wall for each **primary** label; protocol §6: "each label"; not listed among the D28 changes | Primary labels only; add to D28 (d) |
| A7 | Typology | Protocol §4.5 keeps a secondary multinomial typology; the plan does not mention it | Descriptive only (training prevalence already reported), no model |
| A8 | D24 robustness | "Cold-start model without the sex feature, evaluated on all rows": fitted on which rows? | Fitted on the same training rows as the main model (sex M/F), evaluated on all test rows |
| A9 | §7 H7 | V2–V4 recomputed on test editions: label statistics on test (D27) | Only after the frozen models are evaluated on the test set (order stated in the plan) |

## Other notes (no decision needed)

- The plan file is at the repository root (`analysis_plan_v1.md`), not in `research/` as first announced.
- External validation: London 2025 and 2026 have 3,949 and 4,071 rows without sex M/F (7 % of rows); D24 removes them.
- §9 counts are filled in the plan (counts only, D27); source `python -m wall.external`.
