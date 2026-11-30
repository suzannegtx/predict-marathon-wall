# F3 — Labels, F4 — Peer groups, F7 — Onset and course

Date: 2026-11-29. Data: Pace Notes release `pace-notes-marathon-half-20261113-1113` (A. Kam), CC BY 4.0.
Code: `src/wall/labels.py` (definitions), `src/wall/f3.py` (tables); tests `tests/test_labels_all.py`,
`tests/test_labels_smyth.py`, `tests/test_f3.py`. Tables: `outputs/tables/f3_*.csv`, `f4_*.csv`, `f7_*.csv`.

Status: F3 ⚠️ (all labels computed; H0 level gap to explain) · F4 ✅ · F7 ✅ (descriptive).

## Scope

- Every §4 label is computed for all 118 core pacing editions (row level, `data/labels/`, gitignored).
- **Every table describes the 78 training editions (≤ 2019) only**, 1,998,044 runners. Peer-group counts
  (q per edition) are construction QA and cover all periods. No model is fitted.
- D13 is lifted (D21): per-edition values are reported. Cells < 10 suppressed (D12).
- `wall_v2` and the typology use δ = 0.25, γ = 0.125. At checkpoint 3 these were provisional (D17
  fallback value pending F5); **D25 (checkpoint 4) froze exactly these values**, so the numbers below are
  final. Labels rebuilt with the frozen `labels.yaml` give identical results.

## Unit tests on hand-built runners

Even pacer (no label, typology steady) · progressive fade (+5 % per segment: sustained but no jump ≥ γ →
`progressive_fade`, no `wall_v2`) · abrupt collapse at 30 km (every label, onset 30, S = 0.40) ·
collapse with recovery at the finish (no `wall_v2`) · earliest onset wins · hill-only slowdown (the whole
field slows 30 % on 30–35: `wall_smyth30` = 1, D = 0, no `wall_v2`, no `wall_rel`) · stop after 32 km
(not `pace_ok_full` → every label NA) · `wall_felt30` at 8 % vs 7 % and 40–finish excluded · threshold
surface grid · D18 peer groups (2,000 / 1,000 / 800 / 450 runners → q = 10 / 5 / 4 / excluded).

## F3 — Prevalence (training editions)

| Label | Runners | Positives | Prevalence | Per edition: min / median / max |
|-------|--------:|----------:|-----------:|------------------------:|
| `wall_smyth30` (primary) | 1,998,044 | 627,534 | 31.4 % | 13.6 / 30.4 / 57.0 % |
| `wall_smyth20` | 1,998,044 | 646,809 | 32.4 % | 14.1 / 31.3 / 57.8 % |
| `wall_v2` (δ = 0.25, D25) | 1,998,044 | 78,538 | 3.9 % | 2.6 / 3.8 / 5.1 % |
| `wall_rel` | 1,998,044 | 102,007 | 5.1 % | 3.5 / 5.0 / 6.4 % |
| `wall_felt30` | 1,998,044 | 1,417,598 | 70.9 % | 48.0 / 72.1 / 88.1 % |

By race (`wall_smyth30` / `wall_v2`): Hamburg 16.8 / 3.0 % · Berlin 23.6 / 4.0 % · Boston 25.3 / 4.2 % ·
Amsterdam 26.8 / 4.2 % · Eindhoven 27.7 / 3.4 % · New York 33.9 / 3.6 % · Rotterdam 36.2 / 3.3 % ·
Chicago 36.6 / 4.2 % · Marine Corps 44.4 / 4.4 %. Lowest editions for `wall_smyth30`: Berlin 2010 (13.6 %),
Boston 2015 (13.8 %); highest: Chicago 2008 (52.2 %), Chicago 2010 (52.9 %), Marine Corps 2016 (57.0 %).
The absolute definition varies by a factor 4 across editions, the field-normalised ones by a factor 2.

By sex: men 35.8 % / 5.3 %, women 23.3 % / 1.4 % (`wall_smyth30` / `wall_v2`).

By t20 decile within edition (0 = fastest): `wall_smyth30` rises from 23.2 % (decile 0) to 35.7 %
(decile 7), then 29.0 % in decile 9; `wall_v2` falls from 5.7 % to 1.2 %. Full table:
`f3_prevalence_by_t20_decile_train.csv` (input to V6 at checkpoint 4).

Threshold surface (`wall_smyth30` rule, slowdown × sustained km): from 68.7 % (10 %, 5 km) to 4.3 %
(40 %, 10 km); reference cell (25 %, 5 km) = 31.4 %. Typology: steady 71.7 %, intermediate
21.9 %, collapse 3.9 %, progressive fade 2.5 %. Severity S: median 0.134, P90 0.352, P99 0.645.

### H0 consistency check

| Sex | `wall_smyth20` here | Smyth (2021) | Gap |
|-----|-------------------:|-------------:|----:|
| Men | 36.5 % | 28 % | +8.5 pts |
| Women | 24.7 % | 17 % | +7.7 pts |

Direction holds (men > women; ratio 1.48 vs 1.65 published), but the level is about 8 points higher.
`wall_smyth20` equals Project 01 `sustained_slowdown` row by row (D16), so the gap is not a coding error
in this repository. Investigated so far:
- Base pace including 0–5 km (b = t20 / 20) **raises** prevalence (women 26.9 %, men 37.2 %): not the cause.
- Race mix is a plausible cause: hot or hilly US races (Marine Corps 45.5 %, Chicago 37.7 %, New York
  35.2 % for `wall_smyth20`) weigh 56 % of training runners, cool Berlin / Hamburg are lowest (24.3 / 17.3 %).
- Definition checked by the user (checkpoint 3) against Smyth (2021): base pace 5–20 km, slowdown ≥ 25 %,
  ≥ 5 km cumulated, segments 20–25 to 40–finish — identical to `wall_smyth20`. The published 28 % / 17 %
  are computed on Smyth's returning runners (N = 1,928,813 for this comparison; main analysis 2.18 M results
  of 718 k returners), 270 races, 2005–2019.

#### H0 follow-up (checkpoint 3, training editions; `python -m wall.f3 --h0`)

(a) Returning runners = row with a main link (`high` / `high_elite`) and the same person main-linked in at
least one other edition. Three universes give the same picture (share of training runners returning:
37.0 % release-wide, 35.0 % release ≤ 2019, 35.1 % core only). Release-wide:

| Sex | Returning | Others | Smyth (2021) | Gap, returning |
|-----|----------:|-------:|-------------:|---------------:|
| Women | 23.1 % (n = 283,549) | 25.8 % (n = 419,334) | 17 % | +6.1 pts |
| Men | 34.2 % (n = 456,128) | 37.8 % (n = 839,005) | 28 % | +6.2 pts |

(b) Race × sex (`f3_h0_race_sex_train.csv`): women from 9.8 % (Hamburg) to 35.5 % (Marine Corps), men from
19.5 % (Hamburg) to 52.9 % (Marine Corps); Berlin 14.8 / 27.3 %, Amsterdam 15.9 / 30.5 %, Eindhoven
15.4 / 30.7 % are close to the published figures. With equal weight per race (9 races): women 20.9 %
(pooled 24.7 %), men 35.4 % (pooled 36.5 %).

Reading: restricting to returners lowers prevalence by 2.7 (women) and 3.6 (men) points; equal race weight
lowers it by 3.8 (women) and 1.1 (men) points. Neither closes the gap alone: about 6 points remain for
returners. Our sample is 9 races, 56 % of training runners from three warm or hilly US races, where men
exceed 40 %; Smyth's 270 races are likely a different mix. The direction (men > women) holds in every race.
**H0 stays descriptive**: the gap is documented and attributed mainly to sample composition (races,
returners); no definition is changed.

`wall_felt30` (70.9 %) confirms that the 7.3 % threshold describes a common "felt" slowdown, not a collapse.

## F4 — Peer groups (D18)

- q per edition, all periods: q = 10 for 114 of 118 editions; q = 5 for 4 Eindhoven editions (2011, 2012,
  2015 training; 2021 validation); q = 4 never needed; **no edition excluded** from `wall_v2` / `wall_rel`.
- Training, smallest group per edition: min 201, median 2,499, max 5,267 runners.
- Stability of peer medians (training, split-half: per edition × group × segment, |median of half A −
  median of half B| / median): median 0.19 %, P90 0.79 %, P99 2.1 %, max 5.3 % (6,885 cells).

## F7 — Onset and course (training)

Onset among walls (share by segment start):

| Race | `wall_smyth30`: 30 / 35 | `wall_v2`: 25 / 30 / 35 |
|------|------------------------:|------------------------:|
| Boston | 75 / 25 % | 16 / 32 / 52 % |
| New York | 71 / 29 % | 21 / 39 / 41 % |
| Amsterdam | 71 / 29 % | 23 / 37 / 40 % |
| Berlin | 45 / 55 % | 20 / 30 / 50 % |
| Marine Corps | 61 / 39 % | 25 / 35 / 40 % |

(`wall_smyth20` onsets, all races: `f7_onset_by_race_train.csv`; New York has 15 % at 20–25 km,
the Queensboro Bridge segment, against 3–9 % elsewhere.)

Hilly segments, before (s, absolute) vs after (D, field-normalised) normalisation — share of runners
with s ≥ 0.25 vs D ≥ δ (0.25) on the segment:

| Race · segment (known climb) | s ≥ 0.25 | D ≥ δ | median s | median D |
|------------------------------|---------:|------:|---------:|---------:|
| New York 20–25 (Queensboro Bridge) | 5.3 % | 1.1 % | 0.075 | −0.003 |
| Boston 25–30 (Newton hills start) | 8.3 % | 2.0 % | 0.082 | −0.003 |
| Boston 30–35 (Heartbreak Hill) | 19.0 % | 4.2 % | 0.126 | −0.003 |
| Marine Corps 35–40 (bridge, late climb) | 41.9 % | 7.3 % | 0.215 | −0.004 |
| Hamburg 30–35 (flat reference) | 9.1 % | 3.6 % | 0.066 | −0.002 |

After normalisation the median D is ≈ 0 on every race × segment (|median D| ≤ 0.005), and the share of
D ≥ δ on 30–35 falls within 3.6–6.6 % across races (absolute: 9.1–27.1 %). The Boston onset shift (30–35
→ 35–40) shows the Newton hills no longer trigger the field-normalised label. Formal V1/V2 checks:
checkpoint 4.
