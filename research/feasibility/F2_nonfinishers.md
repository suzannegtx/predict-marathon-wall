# F2 — Non-finishers

Status: ❌ for sub-study B (too few non-finisher rows); decided by D22: sub-studies B, B′ and the bound-based
fallback dropped, all analyses conditional on finishing.
Date: 2026-11-29. Data: Pace Notes release `pace-notes-marathon-half-20261113-1113` (A. Kam), CC BY 4.0.
D13 exception (a): counts per edition allowed; no pacing metric of non-finishers. Cells < 10 suppressed.

## What the release contains

- The release is built from published **finisher lists**. Its documentation lists no DNF category among
  row exclusions (`RELEASE-ROW-EXCLUSIONS`: distance, relay, virtual, non-running, duplicate editions).
- The only explicit status is `pending_review_flags = sportstats_nonfinish_status` (Sportstats DNF/DQ,
  1,501 marathon rows in the whole release). `record_flags` booleans such as `dnf_split_as_finish` cannot be
  recovered (data description §3).
- `edition_meta` / `EDITION-TIERS` give the official **finisher** count only; there is **no starter count**.

## Method

Candidate rows = rows of included editions dropped by the P01 row rules for a non-finish reason
(`qa:no_finish_time`, `finish_missing_or_unparsable`, `qa:finish_zero`, `pending:sportstats_nonfinish_status`,
`qa:finish_equals_earlier_split`). Valid 20 km split = parsed, not `00:00:00`, present splits up to 20 km
strictly increasing. Code: `src/wall/nonfinishers.py`; tables: `outputs/tables/f2_*.csv`.

## Results

| Sample | Editions | Kept (finisher) rows | Non-finishers with valid t20 | Editions with ≥ 1 |
|--------|---------:|---------------------:|-----------------------------:|------------------:|
| Core | 131 | 3,425,343 | 22 | 4 |
| Extended (core + non-core) | 361 | 5,306,470 | 42 | 7 |

- Core: all 22 are `finish_equals_earlier_split` (a DNF whose last split was stored as the finish).
  They are spread over 4 of the 131 core editions; per-edition counts are suppressed (D38: one edition has 10 or
  more, the three others fewer than 10 each).
  The 46 core `qa:no_finish_time` rows have no valid 20 km split.
- Non-core: 20 more, in 3 editions (Toronto Waterfront 2026: 11 published DNF/DQ; fewer than 10 in each of the two
  other editions, not named, D38).
- Stop location, extended sample pooled: most at the 40 km split; fewer than 10 in total at the 20 km and 30 km
  splits (exact counts suppressed, D38).
- Core non-finishers = 22 / (3,425,343 + 22) ≈ 0.0006 % of rows.

## Consequence

Sub-study B needs runners who stopped after 20 km; the release has almost none (22 core rows, 0 per
edition in 127 of 131 core editions). Protocol §5 fallback (edition-level bounds from official starter and
finisher counts) is not possible from the release alone, because starter counts are absent.
