# F12 — Selection

Status: ✅ (all periods). Date: 2026-11-29 (validation and test added at checkpoint 2). Data: Pace Notes release
`pace-notes-marathon-half-20261113-1113` (A. Kam), CC BY 4.0.

## Scope

The Project 01 within-edition selection check (vendored `wall.p01.selection_check`) is run on the
**118 core editions passing D16**: 78 training, 14 validation, 26 test (no 2020 edition passes D16).
First run (training only) under D13; validation and test added after D21, which classes F12 as a
data-quality check allowed on every period. It uses finish times and sample flags only, no wall label
and no model. Non-core external-test editions (D20) are checked once the race mapping table exists.
Results are pooled distributions across editions, by period.

Each comparison gives, per edition, the gap in median finish time (minutes, group A − group B; negative
= group A faster) and the two-sample Kolmogorov–Smirnov statistic. A comparison is computed only when both
groups have ≥ 10 rows. P01 flag rule: |median gap| > 5 min against the finisher sample.

## Results (78 training editions)

| Comparison | Editions computed | Gap min | P10 | Median | P90 | Max | KS median | KS max | \|gap\| > 5 min |
|------------|------------------:|--------:|----:|-------:|----:|----:|----------:|-------:|-------------:|
| Pacing sample (`pace_ok_full`) vs all finishers | 78 | −1.70 | −0.77 | −0.10 | 0.03 | 0.22 | 0.002 | 0.023 | 0 |
| `pace_ok_full` vs rows not usable | 77 | −168.9 | −74.8 | −14.6 | 0.7 | 10.6 | 0.180 | 0.731 | 60 |
| `pace_ok_r20` vs all finishers | 78 | −0.38 | −0.09 | −0.02 | 0.01 | 0.13 | 0.001 | 0.003 | 0 |
| Strict sample vs all finishers | 78 | identical to `pace_ok_full` (P01 D22) | | | | | | | 0 |
| Missing sex vs present | 0 | (fewer than 10 rows without sex in every training edition) | | | | | | | — |

Full table: `outputs/tables/f12_selection_train_pooled.csv`.

## Reading

- In D16 editions, the pacing sample is ≥ 90 % of finishers, so its finish-time distribution is almost
  the finisher distribution (median gap within ±1.7 min, KS ≤ 0.023): no edition is flagged.
- The excluded minority (≤ 10 % of rows) is much slower (median gap −14.6 min, usable faster); in 60 of 77
  editions by more than 5 min. The slowest finishers are therefore under-represented, as anticipated in
  protocol §11 (threat "pacing-usable selection"). Effect on labels to report in F3 (prevalence by t20 decile).
- Non-finishers: see F2 (22 core rows); they cannot change the selection picture.

## Validation and test editions (added at checkpoint 2)

| Period | Comparison | Editions computed | Gap min | P10 | Median | P90 | Max | KS median | KS max | \|gap\| > 5 min |
|--------|------------|------------------:|--------:|----:|-------:|----:|----:|----------:|-------:|-------------:|
| Validation (14) | `pace_ok_full` vs all finishers | 14 | −0.93 | −0.83 | −0.02 | 0.05 | 0.08 | 0.002 | 0.016 | 0 |
| Validation | `pace_ok_full` vs rows not usable | 14 | −188.7 | −126.5 | −10.4 | 12.1 | 16.6 | 0.165 | 0.867 | 13 |
| Validation | `pace_ok_r20` vs all finishers | 14 | −0.05 | −0.05 | −0.02 | 0.03 | 0.03 | 0.001 | 0.002 | 0 |
| Validation | Missing sex vs present | 2 | 30.1 | — | 53.2 | — | 76.4 | 0.377 | 0.534 | 2 |
| Test (26) | `pace_ok_full` vs all finishers | 26 | −0.92 | −0.48 | −0.04 | 0.07 | 0.80 | 0.001 | 0.011 | 0 |
| Test | `pace_ok_full` vs rows not usable | 26 | −208.1 | −113.5 | −6.8 | 11.9 | 37.5 | 0.161 | 0.800 | 20 |
| Test | `pace_ok_r20` vs all finishers | 26 | −0.15 | −0.07 | −0.02 | 0.00 | 0.03 | 0.000 | 0.002 | 0 |
| Test | Missing sex vs present | 18 | −15.1 | −6.5 | 9.7 | 39.7 | 56.5 | 0.156 | 0.658 | 14 |

Strict sample = `pace_ok_full` in every period (P01 D22). Full table: `outputs/tables/f12_selection_by_period_pooled.csv`.

- As in training, no validation or test edition is flagged for the pacing sample (|gap| ≤ 0.93 min,
  KS ≤ 0.016): the selection pattern is stable across periods.
- **Missing sex is a test-period issue.** Pacing-sample rows with missing sex: 28 in training (of 1,998,044),
  about 100 in validation (of 279,278; exact total suppressed, D38), 9,221 in test (of 854,413; 1.1 %). In 14
  of 18 test editions where the comparison is computed, runners without sex differ by more than 5 min in median
  finish time (mostly slower). Consequences: sex-specific statistics exclude them, and the cold-start models
  need an explicit rule for missing sex: D24, below (sex is never inferred from names).

## Missing published sex by test edition (added at checkpoint 3)

Pacing-sample rows without published sex, test editions (cells < 10 suppressed; full table, all periods:
`outputs/tables/f12_missing_sex_by_edition.csv`):

| Edition | Pacing rows | Without sex | Share |
|---------|------------:|------------:|------:|
| Berlin 2024 | 53,416 | 3,276 | 6.1 % |
| Chicago 2024 | 51,813 | 3,191 | 6.2 % |
| Berlin 2025 | 47,847 | 2,035 | 4.3 % |
| Chicago 2023 | 48,227 | 137 | 0.3 % |
| Boston 2026 | 28,702 | 103 | 0.4 % |
| Boston 2025 / 2024 / 2023 | 28,340 / 25,460 / 26,428 | 71 / 48 / 23 | ≤ 0.3 % |
| Chicago 2026 / 2025 | 54,273 / 53,615 | 64 / 61 | 0.1 % |
| Berlin 2026 / 2023 | 49,952 / 42,182 | 53 / 37 | ≤ 0.1 % |
| Amsterdam 2025 / 2024 | 23,220 / 16,732 | 42 / 11 | ≤ 0.2 % |
| New York 2025 / 2024 / 2023 | 58,336 / 55,060 / 50,431 | 18 / 15 / 12 | < 0.1 % |
| Amsterdam 2023, Eindhoven 2023–2025, New York 2026 | — | < 10 each | — |

Total 9,221 test rows. **Not only Chicago 2024 and Berlin 2025: Berlin 2024 is the largest.** These three
editions hold 8,502 rows (92.2 %); the other 23 test editions hold the rest, none above 0.4 %.
(Chicago 2024 is already a known P01 data question: blank sex.) Validation: Chicago 2022 has 83, New York
2022 has 11; training: 28 rows in total.

### Decision D24 (adopted at the analysis-plan freeze, corrected by D29)

Proposed here at checkpoint 3 for missing sex only; adopted at the freeze of analysis plan v1 (§2) and extended
to sex X by D29 (C4) before the tag. Rule applied (protocol decision log):

> **D24 — Missing published sex.** Main analyses exclude rows without published M/F sex (missing or X) in every
> period (training, validation, test, external): 10,006 test rows (9,221 missing, 785 X), 85.0 % of them (8,502)
> in Berlin 2024, Chicago 2024 and Berlin 2025; sex is never inferred. Robustness: a cold-start model without
> the sex feature, fitted on the same training rows, evaluated on all rows (R1). The concentration in the three
> editions is reported with the test results.

Reason: excluding 1.1 % of test rows is small overall, but these rows differ (median finish gap > 5 min in
14 of 18 test editions where computable) and are concentrated in 3 editions (4–6 % of their rows), so
per-edition test results for those editions need the robustness model.
