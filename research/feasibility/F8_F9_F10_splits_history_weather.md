# F8 — Splits, F9 — History coverage, F10 — Weather

Date: 2026-11-29. Data: Pace Notes release `pace-notes-marathon-half-20261113-1113` (A. Kam), CC BY 4.0.
Code: `src/wall/f8f10.py`; tests `tests/test_f8f10.py`. Tables: `outputs/tables/f8_*.csv`, `f9_*.csv`, `f10_*.csv`.

Status: F8 ✅ (holdout years confirmed) · F9 ✅ · F10 ✅ (New York 2026 missing, known).
Counts only (data-quality checks, all periods allowed by D21); no model, no performance. Labels from the
frozen `labels.yaml` (D25: `wall_v2` δ = 0.25, γ = 0.125). Core pacing sample, 118 editions; 2020 has no
edition. Cells < 10 suppressed (none here).

## F8 — Editions, runners and positives per period and race

| Period | Race | Editions | Runners | `wall_smyth30` positives | prev. | `wall_v2` positives | prev. |
|--------|------|---------:|--------:|-------------------------:|------:|--------------------:|------:|
| **Train ≤ 2019** | **All** | **78** | **1,998,044** | **627,534** | **31.4 %** | **78,538** | **3.9 %** |
| | Amsterdam | 8 | 93,306 | 25,023 | 26.8 % | 3,936 | 4.2 % |
| | Berlin | 14 | 491,010 | 115,805 | 23.6 % | 19,642 | 4.0 % |
| | Boston | 5 | 125,776 | 31,821 | 25.3 % | 5,228 | 4.2 % |
| | Chicago | 12 | 461,001 | 168,932 | 36.6 % | 19,390 | 4.2 % |
| | Eindhoven | 6 | 10,892 | 3,013 | 27.7 % | 367 | 3.4 % |
| | Hamburg | 7 | 82,688 | 13,905 | 16.8 % | 2,496 | 3.0 % |
| | Marine Corps | 9 | 177,865 | 79,042 | 44.4 % | 7,820 | 4.4 % |
| | New York | 10 | 471,379 | 159,566 | 33.9 % | 16,860 | 3.6 % |
| | Rotterdam | 7 | 84,127 | 30,427 | 36.2 % | 2,799 | 3.3 % |
| **Validation 2021–22** | **All** | **14** | **279,278** | **88,787** | **31.8 %** | **10,986** | **3.9 %** |
| | Amsterdam | 2 | 18,948 | 4,734 | 25.0 % | 814 | 4.3 % |
| | Berlin | 2 | 57,647 | 16,539 | 28.7 % | 2,365 | 4.1 % |
| | Boston | 2 | 40,045 | 9,088 | 22.7 % | 1,635 | 4.1 % |
| | Chicago | 2 | 65,010 | 23,486 | 36.1 % | 2,818 | 4.3 % |
| | Eindhoven | 2 | 3,836 | 804 | 21.0 % | 175 | 4.6 % |
| | New York | 2 | 71,547 | 28,347 | 39.6 % | 2,294 | 3.2 % |
| | Rotterdam | 2 | 22,245 | 5,789 | 26.0 % | 885 | 4.0 % |
| **Test 2023–26** | **All** | **26** | **854,413** | **212,881** | **24.9 %** | **33,935** | **4.0 %** |
| | Amsterdam | 3 | 55,831 | 9,248 | 16.6 % | 2,201 | 3.9 % |
| | Berlin | 4 | 193,397 | 43,373 | 22.4 % | 7,728 | 4.0 % |
| | Boston | 4 | 108,930 | 19,202 | 17.6 % | 3,829 | 3.5 % |
| | Chicago | 4 | 207,928 | 59,836 | 28.8 % | 9,651 | 4.6 % |
| | Eindhoven | 3 | 11,897 | 3,391 | 28.5 % | 592 | 5.0 % |
| | Hamburg | 2 | 18,824 | 5,156 | 27.4 % | 701 | 3.7 % |
| | New York | 4 | 224,058 | 65,294 | 29.1 % | 8,068 | 3.6 % |
| | Rotterdam | 2 | 33,548 | 7,381 | 22.0 % | 1,165 | 3.5 % |

Observations
- **Marine Corps has no validation or test edition** in the pacing sample (all 9 are training); Hamburg has
  no validation edition. Per-race test results therefore cover 8 races; Marine Corps contributes only to
  training and to leave-one-race-out.
- `wall_smyth30` prevalence drops from 31.4 % (train) to 24.9 % (test); `wall_v2` is stable (3.9 / 3.9 /
  4.0 %). The absolute label shifts with conditions and race mix (cf. V3), the field-normalised one does
  not — relevant for the calibration hypothesis H4.

### Leave-one-race-out viability (≥ 100 positives per held-out race)

Viable for **all 9 races and both labels**, on training editions alone and on all periods pooled. Smallest
held-out race: Eindhoven, 367 `wall_v2` positives (training) / 1,134 (all periods); 3,013 / 7,208 for
`wall_smyth30`. Full table: `f8_loro_viability.csv`.

### Holdout years (confirmed at checkpoint 5)

Train ≤ 2019 (78 editions), validation 2021–2022 (14), test 2023–2026 (26) give ≥ 10,986 positives per
period for `wall_v2` and ≥ 88,787 for `wall_smyth30`. The protocol design (§8) is feasible as written;
no change is proposed.

## F9 — History coverage (strictly earlier main-linked marathons in the release)

Universe: every marathon edition of the release passing the P01 rules (extended base, 361 editions),
main links only (`high` / `high_elite`). "Earlier" = strictly earlier race date. Rule for missing race dates
(New York 2026 and 128 non-core editions have none), recorded as **D26**: conservative, a possibly later race is never counted —
an undated universe edition counts only for later years, an undated runner row counts only strictly
earlier years.

| Period | Runners | Main-linked | With ≥ 1 earlier marathon | Median earlier (if any) |
|--------|--------:|------------:|--------------------------:|------------------------:|
| Train | 1,998,044 | 52.9 % | 488,092 (24.4 %) | 2 (P90 5) |
| Validation | 279,278 | 57.2 % | 91,401 (32.7 %) | 2 (P90 8) |
| Test | 854,413 | 59.4 % | 279,893 (32.8 %) | 2 (P90 8) |

By race (test): Boston 40.4 %, Berlin 37.9 %, Hamburg 35.0 %, Chicago 34.7 %, New York 32.8 %, Amsterdam
11.6 %, Rotterdam 9.1 %, Eindhoven 7.2 %. Training ranges from 8.8 % (Eindhoven) to 38.7 % (Hamburg).
The three Dutch races have low main-link shares (8–21 %), so the history model will rest mostly on the
US and German races. Training coverage is lower partly by construction (fewer earlier years in the release
for early editions).

## F10 — Weather (start-hour temperature)

| Period | Pacing editions | With `temp_c` | Min | Median | Max |
|--------|----------------:|--------------:|----:|-------:|----:|
| Train | 78 | 78 | 0.0 °C | 10.2 °C | 19.1 °C |
| Validation | 14 | 14 | 5.4 °C | 9.4 °C | 20.7 °C |
| Test | 26 | 25 | 5.0 °C | 10.2 °C | 19.8 °C |

Only **New York 2026** lacks a start temperature (known: no `race_conditions` row). Its temperature
feature will be missing (imputation rule fitted inside training folds, §7). Training covers 0–19.1 °C (the 0.0 °C minimum is Marine Corps 2011, 07:55 start, the day after the
October 2011 East Coast snowstorm; Open-Meteo values are modelled); validation reaches 20.7 °C, slightly
outside the training range.
