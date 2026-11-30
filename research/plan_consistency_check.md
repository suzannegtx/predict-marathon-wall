# Consistency check — analysis plan v1 vs protocol (D1–D29) vs code

Checked: `research/analysis_plan_v1.md`, `research_protocol.md`, `config/labels.yaml`, `config/splits.yaml`,
`src/wall/features.py` (registry), `src/wall/samples.py`, `src/wall/labels.py`.

| Pass | Date | Result |
|------|------|--------|
| 1 | 2026-11-29 | 5 contradictions (C1–C5), 9 ambiguities (A1–A9) → tag not created |
| 2 | 2026-11-29, after D29 | C1–C5 and A1–A9 resolved; **1 new contradiction (N1)** → tag not created |
| 3 | 2026-11-29, after N1 resolved (D29) | **No contradiction** → tag `p06-analysis-plan-v1` |

## Consistent (no action)

- Periods and holdout years (plan §2, protocol §8, `splits.yaml` frozen); 78 / 14 / 26 editions.
- Labels and parameters (plan §3 vs `labels.yaml`, frozen): Smyth s = 0.25, 5 km, cumulated (D15); `wall_v2`
  δ = 0.25, γ = 0.125 (D25); threshold surface and δ grid; `wall_felt30` descriptive (D23); `wall_rel` 0.25.
- Plan §1 statements match what was computed (training-only label work; F13 permuted; F14 fit time only).
- External validation rules (plan §2, §7) match D20 (a–d); the 11 unverified editions of D20 are found.
- History rules (plan §4) match D26 and `features.history_features`; over-ambition formula identical.
- Confirmatory family (plan §6) matches protocol §9.3 (H1, H2 × two primary labels, Holm).
- Pass 2: registry model features = plan §4 (14 cold start + 7 history); excluded features rejected by the
  harness; figures for D24 (10,006 / 8,502 / 85.0 %), C3 (154 / 71) and §9 recomputed and identical in plan,
  protocol and code outputs.

## Pass 1 contradictions — resolved by D29

| # | Issue | Resolution (D29) | Where |
|---|-------|------------------|-------|
| C1 | Registry had `year`, `covid_era`, `age_band_race` as model features | Kept in the registry with `model_feature=False`; rejected by `check_columns`; test `test_d28_excluded_features_never_enter_a_model` | `features.py`, plan §4 |
| C2 | Implicit goal grid / unit / clipping | `goal_gap_min`: targets 2:30–6:00, minutes, clipped ±15; test `test_goal_gap_minutes_nearest_target_clipped` | `features.py`, plan §4 |
| C3 | Missing `age_band_common` vs "no missing values" | Complete cold-start cases: 154 training, 0 validation, 71 test rows excluded; rule in plan §2; `samples.main_rows` | plan §2, §4 |
| C4 | Sex X not counted in D24 | D24 = missing or X: 10,006 test rows (9,221 + 785), 85.0 % (8,502) in Berlin 2024, Chicago 2024, Berlin 2025; 161 validation, 28 training | D24, plan §2 |
| C5 | "Platt fitted on 2022 only" vs COVID-era definition | Robustness removed from plan §8 | plan §8 |

## Pass 1 ambiguities — resolved by D29

| # | Resolution | Source |
|---|------------|--------|
| A1 | H2 population inside the main test set (without New York 2026): 261,100 runners | user; plan §6 |
| A2 | Final M2 refitted on all training editions, trees = rounded mean best iteration of the 5 folds | user; plan §5 |
| A3 | Natural splines (4 df) for the t20 percentile rank and the implicit goal; linear edition median drift | user; plan §5 |
| A4 | External editions outside [0.0, 19.1] °C flagged and reported separately (Singapore 2025, Stockholm 2024) | user; plan §2 |
| A5 | Field-context features computed on the model's rows (after D24 and complete cases) | default; plan §4 |
| A6 | Previous wall for the primary labels only (deviation from protocol §6 recorded in D29) | default; plan §4 |
| A7 | Pacing typology descriptive only, no model | default; plan §7 |
| A8 | No-sex robustness model fitted on the main training rows, evaluated on all rows | default; plan §2 |
| A9 | Test-edition V2–V4 (H7) only after the frozen models are evaluated on the test set (D27) | default; plan §7 |

## Pass 2 — new contradiction (resolved, option a, D29)

| # | Where | Issue | Options |
|---|-------|-------|---------|
| **N1** | C3 applied to the external validation vs D20 (c) / plan §7 | The external models are cold-start models **without age** (D20c), but the C3 instruction listed the external validation "if concerned". `age_band_common` is missing for 156,272 of 315,356 external rows (49.6 %), entirely in most editions (Barcelona, Copenhagen, Gold Coast, Madrid, Oslo, Singapore, Stockholm). Complete cases on the age band would keep 5 of 18 editions (159,084 runners). | (a) C3 does not apply to models without the age band, so the external sample keeps 18 editions and 315,356 runners (D24 only). The core no-age comparison model is scored on the main core test set. (b) Apply C3 literally: 5 editions, 159,084 runners. |

**Decision (user, option a, recorded in D29):** C3 applies only to models using the age band. The external validation keeps 18 editions and 315,356 runners (D24 only), and the core no-age comparison model is scored on the main test set (after D24 and C3). Plan §2 and §9 are updated, and the row for option (b) is removed.

## Pass 3

Checked again: plan §2 (row rules, D24 figures, the scope of C3), §4 (14 + 7 features) and §9 (counts identical to
`outputs/tables/plan_section9_counts.csv`) against D20–D29, `features.REGISTRY`, `samples.py`, `labels.yaml` and
`splits.yaml` (both frozen). F13 / F14 were rerun with the final features and row rules on training editions only.
No contradiction or open ambiguity remains.

## Other notes

- F13 / F14 were rerun with the final 14 cold-start and 7 history features and the D24 / D29 row rules (training
  only): permuted-label PR-AUC within ±0.0006 of the prevalence; LightGBM 500 trees 37–41 s.
- External validation: London 2025 and 2026 have 3,949 and 4,071 rows without M/F sex (7 % of rows); D24 removes them.
