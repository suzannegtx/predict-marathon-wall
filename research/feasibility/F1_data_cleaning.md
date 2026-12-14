# F1 — Data and cleaning

Status: ✅ pass (core reproduced exactly). Extension: size reported; scope decided by D20 (main analyses on the
9 core races; non-core editions of the test period for a secondary external validation).
Date: 2026-11-29. Data: Pace Notes release `pace-notes-marathon-half-20261113-1113` (A. Kam), CC BY 4.0,
DOI 10.6084/m9.figshare.34858428.v3.

D13 applies: this note gives only counts of editions and rows (by race with years pooled, or by split
period), pooled distributions of edition-level QA quantities, and names of editions failing a quality
rule (rule only). No pacing outcome is reported.

## Method

- Project 01 cleaning code vendored unchanged in `src/wall/p01/` (P01 commit `48226a2`); rules copied
  verbatim to `config/p01_rules.yaml`. Only I/O was adapted (imports, data paths, no CLI `main`).
  `tests/test_vendored.py` checks the origin headers and that the rules equal P01's config at `48226a2`.
- The 42 Project 01 unit tests of the vendored modules are vendored too (`tests/p01/`) and pass.
- Inputs: the shared read-only copy of the release. `race_records.parquet`, `EDITION-TIERS.csv` and the
  person-link file have the same SHA-256 as Project 01's downloaded copies.
- Build: `python -m wall.data core` and `python -m wall.data extended` (row-level outputs in `data/`, gitignored).
  Tables: `python -m wall.feasibility` → `outputs/tables/f1_*.csv`.

## Parity with Project 01 (core sample)

| Check | Expected | Result |
|-------|----------|--------|
| Rows after cleaning | 3,425,343 | 3,425,343 |
| Keys (`source_db`, `id`) | identical to P01 `results_core.parquet` | identical (0 only-ours, 0 only-P01, 0 duplicates) |
| All 83 columns, value by value | — | identical |
| Editions | 131 | 131 |
| Editions passing D16 on `pace_ok_full` (≥ 90 %) | 118 | 118 |
| `wall_smyth20` vs P01 `sustained_slowdown` (all `pace_ok_full` rows) | identical | 3,285,448 rows, 0 mismatches |

With 5 km splits and a 5 km minimum, the protocol's cumulated rule for `wall_smyth20` is equivalent to
P01's rule (one whole 5 km segment at ≥ 1.25 × base): the 2.195 km finish stub alone can never reach 5 km.
641 rows have a segment at exactly +25 % (whole-second splits); both implementations count them as qualifying.

Core pacing sample (D16-passing editions, `pace_ok_full` rows): 3,131,735 rows.

| Period | Editions | Rows | Pacing editions | Pacing rows |
|--------|---------:|-----:|----------------:|------------:|
| train (≤ 2019) | 89 | 2,263,644 | 78 | 1,998,044 |
| validation (2021–22) | 14 | 281,843 | 14 | 279,278 |
| test (2023–26) | 28 | 879,856 | 26 | 854,413 |

Share of `pace_ok_full` rows per core edition, pooled over 131 editions: min 0.000, P10 0.903,
median 0.988, P90 0.996, max 0.999.

Core editions failing D16 (rule: < 90 % of rows `pace_ok_full`): Berlin 2011; Chicago 2005, 2009;
Eindhoven 2009, 2010, 2014, 2026; Marine Corps 2013, 2017, 2023; New York 2006, 2007; Rotterdam 2012.

## Extended sample

Same edition rule as Project 01 (allowed verification tier, split tier = `splits`, coverage ≥ 97 % of
official finishers, `source_db = full`, marathon only), applied to every city of the release, then the
same row rules and the D16 edition rule.

- 363 split editions pass the edition rule: 131 core + 232 non-core (54 city keys).
- 2 non-core editions lose every row under the row rules: Antarctica Marathon 2019 (rule:
  `sportstats_nonfinish_status`), Ottawa Fall Colours Run 2010 (rule: `finish_equals_earlier_split`).
- Non-core after row cleaning: 230 editions, 53 races, 1,881,127 rows.
- Non-core passing D16: **65 editions in 22 races, 685,110 pacing rows** (+21.9 % over the core pacing sample).
  31 non-core races have no D16-passing edition.

| Non-core period | Editions | Rows | Pacing editions | Pacing rows |
|-----------------|---------:|-----:|----------------:|------------:|
| train (≤ 2019) | 130 | 1,042,788 | 33 | 297,830 |
| unassigned (2020) | 4 | 6,386 | 2 | 2,674 |
| validation (2021–22) | 22 | 133,982 | 7 | 39,922 |
| test (2023–26) | 74 | 697,971 | 23 | 344,684 |

Largest non-core contributors (pacing rows, years pooled): London 152,320 (3 editions), Copenhagen
104,183 (10), Paris 99,969 (2), Madrid 62,579 (7), Warsaw 46,588 (10), Barcelona 44,665 (2),
Prague 26,329 (4), Stockholm 23,901 (2), Frankfurt 21,053 (2), Los Angeles 20,710 (1). Full table:
`outputs/tables/f1_noncore_by_race.csv`.

Quality of the non-core pacing rows compared with the core pacing rows (pooled shares):

| Field | Core | Non-core |
|-------|-----:|---------:|
| Published sex M/F | 0.997 | 0.988 |
| Age or age group published | 1.000 | 0.933 |
| `age_band_common` assigned (D19 grids exist only for core races) | 1.000 | 0.461 |
| Start temperature | 0.981 | 0.942 |
| High-confidence person link | 0.551 | 0.386 |

Timing basis of non-core pacing editions: 51 published, 3 chip_verified, 7 inconclusive, 4 gun_suspected
(core: 105 published, 13 chip_verified).

## Points for the scope decision (decided: D20)

1. The extension adds races mainly for leave-one-race-out; most of the gain is in a few European
   races. Their viability as held-out races (≥ 100 positives) is checked in F8 on training editions only.
2. Race identity is the city key: some races appear under two keys (Austin; Toronto has two
   different events), and Spain was set aside in Project 01 (P01 D18). Race keys would need a
   mapping table before any race-level use.
3. Age bands, the D17/D25 timing rules and the D23 sex flag were built for the core races; for non-core
   races age bands are missing for over half of the rows and 11 editions have an unverified timing basis.
