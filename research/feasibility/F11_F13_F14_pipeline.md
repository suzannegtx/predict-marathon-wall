# F11 — Leakage harness, F13 — Pipeline smoke test, F14 — Compute, F15 — Zero cost

Date: 2026-11-29. Data: Pace Notes release `pace-notes-marathon-half-20261113-1113` (A. Kam), CC BY 4.0.
Code: `src/wall/features.py` (registry, builders, D26 history), `src/wall/splits.py` (edition splits, training
guard), `src/wall/models.py` (smoke pipelines), `src/wall/evaluate.py`, `src/wall/f13f14.py`.
Tests: `tests/test_no_leakage.py`, `tests/test_f13f14.py`. Tables: `outputs/tables/f11_*.csv`, `f13_*.csv`, `f14_*.csv`.

Status: F11 ✅ · F13 ✅ · F14 ✅ · F15 ✅. **Training editions only**. Final run (2026-11-29, before the tag): the
14 cold-start and 7 history features of analysis plan v1 (D28, D29), on the main training sample after D24
(sex M/F) and complete cold-start cases (D29): 78 editions, 1,997,862 runners;
`assert_training_only` raises on any later row. No performance on a true label is computed anywhere.

## F11 — Leakage harness

- Registry of 24 features, each with `available_at_km` (0 = before the start, max 20): 21 model features
  (14 cold start + 7 history) and 3 flagged "not a model feature (D28)" (`year`, `covid_era`, `age_band_race`),
  which the harness rejects as model inputs. `check_columns` rejects any forbidden (e.g. `finish_s`, `half_s`, splits ≥ 25 km, severity,
  onsets), unregistered or late column; every pipeline and every input matrix goes through it.
- Automated tests (`tests/test_no_leakage.py`, 10 tests):
  - every registered feature ≤ 20 km; a feature registered at 25 km is rejected;
  - **deliberate leak: `finish_s` injected → `LeakageError`** at the harness, at pipeline construction and
    at input-matrix construction (the model is never fitted);
  - cold-start features are **identical when every split after 20 km and the finish are changed**;
  - history (D26): the current race and later races are excluded; with a missing date only strictly
    earlier years count; rows without a main link get no history;
  - split guard: rows after 2019 raise `SplitGuardError`; GroupKFold folds never share an edition.
- Preprocessing (median / constant imputation, scaling, one-hot) lives inside one scikit-learn pipeline,
  fitted on each training fold only (§7.2).

Feature coverage on training rows (`f11_feature_coverage_train.csv`): cold-start features complete after the
D24 and D29 row rules; history features missing for 75.6 % (no earlier main-linked marathon);
previous-wall features missing for 81.0 % (earlier edition not labelled: non-core race, or not in the pacing
sample).

## F13 — End-to-end smoke test with a permuted label

Features → harness → pipeline fitted inside 5 GroupKFold-by-edition folds → out-of-fold PR-AUC, with the
label randomly permuted (seed 0). Expected: PR-AUC = prevalence (pass if within ±0.01).

| Label | Model | Features | Prevalence | PR-AUC (permuted) | Gap | Pass |
|-------|-------|----------|-----------:|------------------:|----:|:----:|
| `wall_smyth30` | logistic | cold start (14) | 0.3141 | 0.3147 | +0.0006 | ✅ |
| `wall_smyth30` | logistic | with history (21) | 0.3141 | 0.3145 | +0.0004 | ✅ |
| `wall_smyth30` | LightGBM 200 trees | cold start | 0.3141 | 0.3144 | +0.0003 | ✅ |
| `wall_v2` | logistic | cold start | 0.0393 | 0.0393 | −0.0001 | ✅ |
| `wall_v2` | logistic | with history | 0.0393 | 0.0393 | −0.0000 | ✅ |
| `wall_v2` | LightGBM 200 trees | cold start | 0.0393 | 0.0392 | −0.0001 | ✅ |

Each run takes 56–134 s (5 folds). The pipeline does not create signal from noise. A first run (checkpoint 5,
pre-D29 set of 17 cold-start inputs, 1,998,044 runners) gave gaps within ±0.0004.

## F14 — Compute (local machine, 16 logical CPUs, Windows 11)

Fit on the full training set (1,997,862 rows, 14 cold-start features), fit only:

| Model | `wall_smyth30` | `wall_v2` |
|-------|---------------:|----------:|
| LightGBM, 500 trees, 63 leaves, learning rate 0.05 | 41.3 s | 37.1 s |
| Logistic regression (smoke pipeline) | 31.3 s | 27.4 s |

(The first run at checkpoint 5 took 23–28 s for LightGBM; timings vary with machine load.) Building the training
feature frame takes 19 s. Plan v1 M2 search (20 configurations × 5 folds, up to 2,000 trees with early stopping):
at most ≈ 160 s per fit, so ≤ 4.5 h per label in the worst case: feasible locally.

## F15 — Zero cost

All dependencies are open source (`requirements.txt`: duckdb, pyarrow, pandas, numpy, scipy, statsmodels,
scikit-learn, lightgbm, shap, matplotlib, pyyaml, pytest); data are local (CC BY 4.0 release); no API, cloud
service or paid tool is used or needed. The only web access in the feasibility study was reading public
course pages for the V2 course list (checkpoint 4).
