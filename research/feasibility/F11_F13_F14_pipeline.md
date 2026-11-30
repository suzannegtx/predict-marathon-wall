# F11 — Leakage harness, F13 — Pipeline smoke test, F14 — Compute, F15 — Zero cost

Date: 2026-11-29. Data: Pace Notes release `pace-notes-marathon-half-20261113-1113` (A. Kam), CC BY 4.0.
Code: `src/wall/features.py` (registry, builders, D26 history), `src/wall/splits.py` (edition splits, training
guard), `src/wall/models.py` (smoke pipelines), `src/wall/evaluate.py`, `src/wall/f13f14.py`.
Tests: `tests/test_no_leakage.py`, `tests/test_f13f14.py`. Tables: `outputs/tables/f11_*.csv`, `f13_*.csv`, `f14_*.csv`.

Status: F11 ✅ · F13 ✅ · F14 ✅ · F15 ✅. **Training editions only** (78 editions, 1,998,044 runners);
`assert_training_only` raises on any later row. No performance on a true label is computed anywhere.

## F11 — Leakage harness

- Registry of 24 features (17 cold start + 7 history), each with `available_at_km` (0 = before the start,
  max 20). `check_columns` rejects any forbidden (e.g. `finish_s`, `half_s`, splits ≥ 25 km, severity,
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

Feature coverage on training rows (`f11_feature_coverage_train.csv`): cold-start features complete
(age bands missing for 0.01 %); history features missing for 75.6 % (no earlier main-linked marathon);
previous-wall features missing for 81.0 % (earlier edition not labelled: non-core race, or not in the pacing
sample).

## F13 — End-to-end smoke test with a permuted label

Features → harness → pipeline fitted inside 5 GroupKFold-by-edition folds → out-of-fold PR-AUC, with the
label randomly permuted (seed 0). Expected: PR-AUC = prevalence (pass if within ±0.01).

| Label | Model | Features | Prevalence | PR-AUC (permuted) | Gap | Pass |
|-------|-------|----------|-----------:|------------------:|----:|:----:|
| `wall_smyth30` | logistic | cold start (17) | 0.3141 | 0.3138 | −0.0003 | ✅ |
| `wall_smyth30` | logistic | with history (24) | 0.3141 | 0.3137 | −0.0004 | ✅ |
| `wall_smyth30` | LightGBM 200 trees | cold start | 0.3141 | 0.3143 | +0.0002 | ✅ |
| `wall_v2` | logistic | cold start | 0.0393 | 0.0393 | −0.0000 | ✅ |
| `wall_v2` | logistic | with history | 0.0393 | 0.0395 | +0.0002 | ✅ |
| `wall_v2` | LightGBM 200 trees | cold start | 0.0393 | 0.0395 | +0.0002 | ✅ |

Each run takes 86–184 s (5 folds). The pipeline does not create signal from noise.

## F14 — Compute (local machine, 16 logical CPUs, Windows 11)

Fit on the full training set (1,998,044 rows, 17 cold-start features), fit only:

| Model | `wall_smyth30` | `wall_v2` |
|-------|---------------:|----------:|
| LightGBM, 500 trees, 63 leaves, learning rate 0.05 | 23.3 s | 27.6 s |
| Logistic regression (smoke pipeline) | 16.9 s | 16.9 s |

Building the training feature frame (cold start + history) takes 25 s. A tuning grid of ~50 configurations ×
5 folds ≈ 2 h per label for LightGBM: feasible locally.

## F15 — Zero cost

All dependencies are open source (`requirements.txt`: duckdb, pyarrow, pandas, numpy, scipy, statsmodels,
scikit-learn, lightgbm, shap, matplotlib, pyyaml, pytest); data are local (CC BY 4.0 release); no API, cloud
service or paid tool is used or needed. The only web access in the feasibility study was reading public
course pages for the V2 course list (checkpoint 4).
