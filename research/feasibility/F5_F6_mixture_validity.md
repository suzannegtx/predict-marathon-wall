# F5 — Mixture threshold, F6 — Construct validity (V1–V6)

Date: 2026-11-29 (checkpoint 4; final after D25). Data: Pace Notes release
`pace-notes-marathon-half-20261113-1113` (A. Kam), CC BY 4.0.
Code: `src/wall/f5f6.py`, `wall.labels.wall_v2_steps`; tests `tests/test_f5f6.py`.
Tables: `outputs/tables/f5_*.csv`, `f6_*.csv`; figure: notebook `notebooks/00_feasibility.ipynb`, section 6
(the earlier `outputs/figures/f5_mixture.png` was removed after the visual review of 2026-12-01).

*Wording updated on 2026-12-01 after the independent review; no number changed.*

Status: F5 ⚠️ → **D25** (mixture assumption not met; D17 fallback δ = 0.25, γ = 0.125; labels frozen) ·
F6 ✅. **Training editions only** (78 editions ≤ 2019, 1,998,044 runners). No model, no validation or test data.
Files (moved to `research/feasibility/archive/`) `f5_soft_label_train.csv`, `f5_typology_candidate_train.csv` and `f5_prevalence_candidate_train.csv` are
from the first run at the mixture δ (before D25), kept for the record; they are not current results.

## F5 — Mixture (D17), diagnostic only (D25)

Two-component Gaussian mixture on log(1 + M), M = mean excess slowdown vs peers over 30–35 and 35–40.

| Component | Mean (log scale) | SD | Weight |
|-----------|-----------------:|---:|-------:|
| Lower | −0.026 | 0.076 | 0.680 |
| Upper | 0.104 | 0.140 | 0.320 |

- Posterior 0.5 crossing between the means: m* = 0.1002 → δ = 0.1054 (the D17 formula, no technical flag).
- BIC: 2 components −3,105,171; 3 components −3,117,526 (3 preferred, Δ = 12,355). Three-component fit:
  weights 0.456 / 0.374 / 0.170; the top component's posterior never reaches 0.5 between the two upper means
  → no δ.
- Figure: the distribution is **unimodal with a long right tail**; the upper component (SD 1.8× the lower)
  models the tail, not a second population.

**Finding: at the population level, among finishers and with split times every 5 km, the pooled distribution of
late excess slowdown is unimodal (a continuum).** The mixture fits describe its skewed shape; they do not
establish, or rule out, latent populations. This does not show that the wall is gradual for an individual
runner: collapses at different kilometres, the 5 km resolution and the missing withdrawals can blur two groups
into one curve. D25: δ = 0.1054 is not interpreted as a boundary; the D17 fallback applies, **δ = 0.25,
γ = 0.125**: the runner's pace relative to peers who reached 20 km at the same time (same edition) must rise by
at least 25 % over the runner's own early relative pace, sustained to the finish, with an abrupt onset between
25 and 40 km. Based on distributional diagnostics only. No soft label.

### Frozen labels (δ = 0.25, γ = 0.125)

`wall_v2` = **3.9 %** (78,538 runners). Typology: steady 71.7 %, intermediate 21.9 %, collapse 3.9 %,
progressive fade 2.5 %. γ sensitivity: δ/4 → 4.9 %, δ/2 → 3.9 %, δ → 1.7 %.

D25 robustness grid (γ = δ/2):

| δ | 0.10 | 0.1054 | 0.15 | 0.20 | **0.25** | 0.30 |
|---|-----:|-------:|-----:|-----:|---------:|-----:|
| `wall_v2` | 16.7 % | 15.9 % | 10.2 % | 6.3 % | **3.9 %** | 2.5 % |
| decile 0 / decile 9 | 19.2 / 10.1 % | 18.3 / 9.4 % | 12.6 / 5.0 % | 8.3 / 2.5 % | 5.7 / 1.2 % | 4.0 / 0.6 % |

### wall_v2 by t20 decile, criterion by criterion

(i) magnitude (D ≥ δ sustained from some onset to 35–40), (ii) + no recovery (40–finish ≥ δ/2),
(iii) + abrupt onset (jump ≥ γ) = `wall_v2`. "Kept" = share of the previous step kept.

| δ | Decile | (i) magnitude | (ii) + no recovery | kept | (iii) + abrupt | kept |
|---|-------:|--------------:|-------------------:|-----:|---------------:|-----:|
| 0.25 | 0 (fastest) | 8.2 % | 7.1 % | 0.87 | 5.7 % | 0.80 |
| 0.25 | 5 | 7.0 % | 5.6 % | 0.80 | 4.0 % | 0.72 |
| 0.25 | 9 (slowest) | 2.3 % | 1.8 % | 0.80 | 1.2 % | 0.66 |
| 0.1054 | 0 | 22.9 % | 20.7 % | 0.90 | 18.3 % | 0.89 |
| 0.1054 | 9 | 14.2 % | 11.3 % | 0.80 | 9.4 % | 0.83 |

Decile 9 / decile 0 ratio = product of step ratios: δ = 0.25: 0.27 × 0.92 × 0.83 = 0.21; δ = 0.1054:
0.62 × 0.88 × 0.94 = 0.51. **The lower `wall_v2` among the slowest runners comes mainly from the magnitude
criterion**; the abrupt-onset criterion adds a smaller decline (×0.83 at δ = 0.25).

## F6 — Construct validity (training editions, δ = 0.25)

### V2 course list (final) and sources

Climbs: Boston 25–30 and 30–35 (Newton hills), New York 20–25 (Queensboro Bridge) and 35–40 (Fifth Avenue,
Central Park) — confirmed by the user; **Marine Corps 40–finish** (uphill finish to the Marine Corps War
Memorial). Flat races: Amsterdam, Berlin, Chicago, Eindhoven, Hamburg. **Rotterdam removed from the flat
races**: the Erasmus Bridge is crossed a second time after 20 km.

- Marine Corps: "a final, up-hill challenge to the finish at the Marine Corps War Memorial" (Wikipedia,
  https://en.wikipedia.org/wiki/Marine_Corps_Marathon); "a final uphill stretch to the Marine Corps War
  Memorial", "The finish has not changed since the first race" (Marathon Index,
  https://marathon-index.com/races/marine-corps-marathon/course/). The official course page
  (https://www.marinemarathon.com/events/marathon/course) has no course description; no source gives the
  length or gain of the climb. The finish line is at the memorial, so the climb ends in the 40–finish segment.
- Rotterdam: the official timetable (NN Marathon Rotterdam, https://nnmarathonrotterdam.nl/en/?p=4474) lists
  "Laan op Zuid (25KM)", then "Erasmusbrug terug", then "Warande (30KM)"; Marathon Index
  (https://marathon-index.com/races/rotterdam-marathon/course/) says runners cross the bridge after the start
  and "cross the bridge again". Until 2017 the start was on the Coolsingel; it is now at the foot of the bridge
  (Marathon Index); the return crossing between 25 and 30 km is the relevant one.

### Results

| Check | `wall_smyth30` | `wall_smyth20` | `wall_v2` | `wall_rel` | `wall_felt30` |
|-------|---------------:|---------------:|----------:|-----------:|--------------:|
| Prevalence | 31.4 % | 32.4 % | 3.9 % | 5.1 % | 70.9 % |
| V1 onset ≥ 30 km | 100 % (by construction) | **72.1 %** (20: 8.9, 25: 19.0) | 78.7 % (25: 21.3) | no onset | 100 % (by construction) |
| V2 onset ratio, Boston 25–30 | — | 1.37 | **0.74** | — | — |
| V2 onset ratio, Boston 30–35 | 1.26 | 1.19 | **0.98** | — | 1.32 |
| V2 onset ratio, New York 20–25 | — | **2.90** | — | — | — |
| V2 onset ratio, New York 35–40 | 0.71 | 0.69 | **0.89** | — | 0.58 |
| V3 prevalence < 10 / 10–15 / 15–20 °C | 29.1 / 31.3 / 45.1 % | 30.1 / 32.3 / 46.1 % | 3.9 / 3.9 / 4.3 % | 5.1 / 5.1 / 5.6 % | 69.1 / 70.7 / 83.5 % |
| V3 edition Spearman ρ with start temperature | 0.45 (p < 0.001) | 0.44 (p < 0.001) | 0.12 (p = 0.30) | 0.16 (p = 0.16) | 0.43 (p < 0.001) |
| V4 odds ratio, wall in next edition (419,505 pairs) | 3.54 [3.48–3.59] | 3.59 [3.54–3.64] | 5.76 [5.48–6.07] | 6.07 [5.82–6.33] | 3.23 [3.18–3.27] |
| V5 median minutes lost, positives vs negatives | 14.7 vs −3.8 | 14.5 vs −3.9 | 31.8 vs −0.5 | 34.4 vs −0.7 | 4.5 vs −7.8 |
| V6 prevalence decile 9 / decile 0 | 1.25 | 1.39 | 0.21 | 0.33 | 1.23 |

V2 onset ratio = share of positives whose onset is on the climb / mean share on the same segment in flat
races (1 = no artefact). No wall can start on 40–finish (2.195 km < 5 km), so the Marine Corps finish is
checked with the segment-level exceedance ratio (share of all runners above the threshold on the segment,
climb vs flat races):

| Climb | absolute s ≥ 0.25 | field-normalised D ≥ δ |
|-------|------------------:|-----------------------:|
| Boston 25–30 | 1.27 | 0.74 |
| Boston 30–35 | 1.20 | 0.86 |
| New York 20–25 | **3.50** | 1.58 |
| New York 35–40 | 1.21 | 0.95 |
| Marine Corps 40–finish | **2.22** | 1.26 |

Notes
- V2: on the hill segments checked, strong peer-relative slowdowns are much less over-represented than absolute
  ones; a residual remains on New York 20–25 (1.1 % vs 0.7 % of runners) and the Marine Corps finish (6.9 % vs
  5.5 %). These ratios do not show that field normalisation removes every course effect.
- V3: no training edition starts at ≥ 20 °C (bands: 36, 35 and 7 editions). Absolute labels rise with heat;
  field-normalised labels do not on training editions (expected if heat slows peers in the same proportion).
  **This did not replicate on the test editions** (ρ = 0.58 for `wall_v2`, test report §2.12).
- V5: counterfactual = own base pace × 22.195 km × the peers' median fade factor (same edition, same t20 group).
  `wall_felt30` positives lose a median 4.5 min and a quarter lose < 1.5 min or gain time (D23).
- V1/V2 for `wall_smyth30`, `wall_v2`, `wall_felt30`: the onset domain is limited by the definition, so V1 is
  partly by construction. `wall_rel` has no onset (V1, V2 onset ratio not applicable).

Reading: `wall_v2` (δ = 0.25) passes V2 (onset ratios 0.74–0.98), shows no heat gradient on training editions
(V3; not replicated on test), is repeatable
(V4 OR 5.8) and costly (V5, 31.8 min). Absolute labels show course artefacts (New York 20–25, Marine Corps
finish) and a heat gradient. V6 goes in opposite directions: absolute labels rise with slower t20,
field-normalised labels fall, mainly through the magnitude criterion.
