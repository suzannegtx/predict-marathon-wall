# F5 — Mixture threshold, F6 — Construct validity (V1–V6)

Date: 2026-11-29. Data: Pace Notes release `pace-notes-marathon-half-20261113-1113` (A. Kam), CC BY 4.0.
Code: `src/wall/f5f6.py`, `wall.labels.wall_v2_steps`; tests `tests/test_f5f6.py`.
Tables: `outputs/tables/f5_*.csv`, `f6_*.csv`; figure `outputs/figures/f5_mixture.png`.

Status: F5 ⚠️ (δ found by the D17 rule; the distribution has no separate collapse mode) · F6 ✅ computed.
**Training editions only** (78 editions ≤ 2019, 1,998,044 runners). No model, no validation or test data.
`config/labels.yaml` is **not** modified: δ and γ below are candidates for the user to freeze.

## F5 — Mixture (D17)

Two-component Gaussian mixture on log(1 + M), M = mean excess slowdown vs peers over 30–35 and 35–40.

| Component | Mean (log scale) | SD | Weight |
|-----------|-----------------:|---:|-------:|
| Normal fade | −0.026 | 0.076 | 0.680 |
| Collapse | 0.104 | 0.140 | 0.320 |

- Posterior 0.5 crossing between the means: m* = 0.1002 → **δ = 0.1054**, **γ = δ/2 = 0.0527**. No flag
  (crossing exists, fit converged, both weights ≥ 0.005).
- BIC: 2 components −3,105,171; 3 components −3,117,526 (lower is better: 3 components preferred, Δ = 12,355).
- Three-component sensitivity (§4.5): weights 0.456 / 0.374 / 0.170, means −0.058 / 0.049 / 0.139; the
  posterior of the top component never reaches 0.5 between the two upper means → **no δ** from 3 components.
- Soft label π (posterior of the collapse component): median 0.179, P90 0.855, **min 0.122**: the wide
  collapse component also takes the far left tail (runners who speed up), so π is not monotone in M there.
- Figure: the distribution is **unimodal and right-skewed**. The "collapse" component is broad (SD 1.8× the
  other) and models the right tail rather than a separate population.

At δ = 0.1054, γ = 0.0527: `wall_v2` = **15.9 %** (317,168 runners); typology steady 53.2 %, intermediate
25.2 %, collapse 15.9 %, progressive fade 5.7 %. γ sensitivity: γ = δ/4 → 17.6 %, δ/2 → 15.9 %, δ → 10.5 %.
For comparison, the D17 fallback δ = 0.25 gave 3.9 % (F3).

### wall_v2 by t20 decile, criterion by criterion

Shares of runners meeting (i) magnitude (D ≥ δ sustained from some onset to 35–40), (ii) + no recovery
(40–finish ≥ δ/2), (iii) + abrupt onset (jump ≥ γ) = `wall_v2`. "Kept" = share of the previous step kept.

| δ | Decile | (i) magnitude | (ii) + no recovery | kept | (iii) + abrupt | kept |
|---|-------:|--------------:|-------------------:|-----:|---------------:|-----:|
| 0.105 | 0 (fastest) | 22.9 % | 20.7 % | 0.90 | 18.3 % | 0.89 |
| 0.105 | 5 | 23.1 % | 19.2 % | 0.83 | 16.8 % | 0.87 |
| 0.105 | 9 (slowest) | 14.2 % | 11.3 % | 0.80 | 9.4 % | 0.83 |
| 0.25 | 0 | 8.2 % | 7.1 % | 0.87 | 5.7 % | 0.80 |
| 0.25 | 5 | 7.0 % | 5.6 % | 0.80 | 4.0 % | 0.72 |
| 0.25 | 9 | 2.3 % | 1.8 % | 0.80 | 1.2 % | 0.66 |

Decile 9 / decile 0 ratio of `wall_v2` = product of the step ratios:

| δ | (i) magnitude | (ii) recovery | (iii) abrupt | `wall_v2` |
|---|--------------:|--------------:|-------------:|----------:|
| 0.105 | 0.62 | 0.88 | 0.94 | 0.51 |
| 0.25 | 0.27 | 0.92 | 0.83 | 0.21 |

**The lower `wall_v2` among the slowest runners comes mainly from the magnitude criterion, not from the
abrupt-onset criterion.** Already at step (i), slow runners exceed their peers' fade by δ less often
(their peer groups fade more, so the peer-relative excess is smaller). The abrupt criterion adds a smaller
decline (×0.94 at δ = 0.105, ×0.83 at δ = 0.25), and the recovery criterion a similar one (×0.88 / ×0.92).
Full table (all deciles, both δ): `f5_decomposition_by_t20_decile_train.csv`.

## F6 — Construct validity (training editions)

Labels: `wall_smyth30`, `wall_smyth20`, `wall_v2` (δ = 0.105 candidate), `wall_rel`, `wall_felt30` (D23,
descriptive). Hilly segments and flat races for V2 are an a-priori list set in the code, **to be confirmed by
the user**: climbs Boston 25–30 and 30–35 (Newton hills), New York 20–25 (Queensboro Bridge) and 35–40
(Fifth Avenue, Central Park); flat races Amsterdam, Berlin, Chicago, Eindhoven, Hamburg, Rotterdam.

| Check | `wall_smyth30` | `wall_smyth20` | `wall_v2` | `wall_rel` | `wall_felt30` |
|-------|---------------:|---------------:|----------:|-----------:|--------------:|
| Prevalence | 31.4 % | 32.4 % | 15.9 % | 5.1 % | 70.9 % |
| V1 onset ≥ 30 km | 100 % (by construction) | **72.1 %** (20: 8.9, 25: 19.0) | 64.1 % (25: 35.9) | no onset | 100 % (by construction) |
| V2 hilly / flat onset ratio, Boston 30–35 | 1.26 | 1.16 | **1.06** | — | 1.32 |
| V2 ratio, Boston 25–30 | — | 1.43 | **0.85** | — | — |
| V2 ratio, New York 20–25 | — | **2.92** | — | — | — |
| V2 ratio, New York 35–40 | 0.71 | 0.69 | **0.98** | — | 0.58 |
| V3 prevalence < 10 / 10–15 / 15–20 °C | 29.1 / 31.3 / 45.1 % | 30.1 / 32.3 / 46.1 % | 15.9 / 15.8 / 16.2 % | 5.1 / 5.1 / 5.6 % | 69.1 / 70.7 / 83.5 % |
| V3 edition Spearman ρ with start temperature (78 ed.) | 0.45 (p < 0.001) | 0.44 (p < 0.001) | 0.07 (p = 0.55) | 0.16 (p = 0.16) | 0.43 (p < 0.001) |
| V4 odds ratio, wall in next edition (419,505 pairs) | 3.54 [3.48–3.59] | 3.59 [3.54–3.64] | 3.68 [3.60–3.75] | 6.07 [5.82–6.33] | 3.23 [3.18–3.27] |
| V5 median minutes lost, positives vs negatives | 14.7 vs −3.8 | 14.5 vs −3.9 | 19.8 vs −2.0 | 34.4 vs −0.7 | 4.5 vs −7.8 |
| V6 prevalence decile 9 / decile 0 | 1.25 | 1.39 | 0.51 | 0.33 | 1.23 |

Notes
- V3: no training edition starts at ≥ 20 °C (bands: 36, 35 and 7 editions). As expected, absolute labels rise
  with heat; field-normalised labels do not (heat is absorbed by peers).
- V5: counterfactual = own base pace × 22.195 km × the peers' median fade factor (same edition, same t20
  group). `wall_felt30` positives lose a median 4.5 min, and a quarter lose less than 1.5 min or gain time:
  consistent with D23 (not a collapse).
- V1/V2 for `wall_smyth30`, `wall_v2`, `wall_felt30`: the onset domain is limited by the definition, so V1 is
  partly by construction; V2 is the informative check. `wall_rel` has no onset (V1, V2 not applicable).

Reading: `wall_v2` passes V2 (ratios 0.85–1.06), shows no heat gradient (V3, as expected for a field-normalised
label), is repeatable (V4 OR 3.7) and costly (V5, 19.8 min). Absolute labels show course artefacts (New York
20–25: 2.9× the flat-course share; Boston 25–30: 1.4×) and a heat gradient. V6 goes in opposite directions:
absolute labels rise with slower t20, field-normalised labels fall (see the decomposition above).

## Points for checkpoint 4 (user decisions; nothing frozen)

1. D17 gives δ = 0.1054, γ = 0.0527 (no flag), but the distribution is unimodal, BIC prefers 3 components, and
   the 3-component fit gives no δ. With this δ, `wall_v2` = 15.9 % — a "sustained excess fade beyond peers"
   more than a rare collapse (3.9 % at δ = 0.25). Freezing δ = 0.1054 follows D17 as written; any other value
   would be a new decision, never based on predictive performance.
2. Soft label π: min 0.122 on the left tail; if kept for the sensitivity analysis, it needs a rule (e.g.
   π = 0 below the low-component mean) — a new decision.
3. V2 hilly segment / flat race list to confirm.
