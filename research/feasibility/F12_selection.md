# F12 — Selection

Status: ✅ (training editions). Date: 2026-11-29. Data: Pace Notes release
`pace-notes-marathon-half-20261113-1113` (A. Kam), CC BY 4.0.

## Scope (D13)

The Project 01 within-edition selection check (vendored `wall.p01.selection_check`) is run on the
**78 training core editions passing D16** only. D13 forbids validity checks on validation and test
editions, so they are not checked here; the non-core external-test editions (D20) are not checked either.
Results are pooled distributions across editions; no edition-level value is reported.

Each comparison gives, per edition, the gap in median finish time (minutes, group A − group B; negative
= group A faster) and the two-sample Kolmogorov–Smirnov statistic. A comparison is computed only when both
groups have ≥ 10 rows. P01 flag rule: |median gap| > 5 min against the finisher sample.

## Results (78 training editions)

| Comparison | Editions computed | Gap min | P10 | Median | P90 | Max | KS median | KS max | |gap| > 5 min |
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
