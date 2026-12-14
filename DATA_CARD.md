# Data card — Project 06, *Can we predict hitting the marathon wall?*

## Source

| Item | Value |
|------|-------|
| Dataset | Pace Notes public release `pace-notes-marathon-half-20261113-1113` |
| Author | Andrew Kam |
| DOI | [10.6084/m9.figshare.34858428.v3](https://doi.org/10.6084/m9.figshare.34858428.v3) (Figshare); code and documentation on GitHub `koolkam00/pace-notes` |
| Licence | **CC BY 4.0** — reuse allowed with attribution. The aggregated tables of this repository are CC BY 4.0 too, crediting both this project and the release (README, NOTICE) |
| Content used | Marathon results (`distance = 'marathon'` only; halves never pooled), 5 km splits to 40 km and finish, published sex and age category, start-hour weather from `race_conditions` (Open-Meteo, modelled), person links v5.1 |
| Cleaning | Row and pacing-usability rules of an earlier pipeline by the same author, copied unchanged (`src/wall/p01/`, `config/p01_rules.yaml`) |

Suggested citation: Kam, A. *Pace Notes: marathon and half-marathon results* (release
pace-notes-marathon-half-20261113-1113). Figshare, doi:10.6084/m9.figshare.34858428.v3. Licensed CC BY 4.0.

Course facts used for one validity check (V2 course list) come from public course pages, cited in
`research/feasibility/F5_F6_mixture_validity.md`. No other external data is used.

## Samples

| Sample | Definition | Size |
|--------|------------|------|
| Core finishers | 9 races (Amsterdam, Berlin, Boston, Chicago, Eindhoven, Hamburg, Marine Corps, New York, Rotterdam), 131 editions | 3,425,343 rows |
| Pacing sample | Core editions with ≥ 90 % of rows having all 8 splits (D16); rows with all splits | 118 editions, 3,131,735 race results |
| External validation | Non-core editions 2023–2026, D16, verified timing basis | 18 editions, 11 races |

Periods: training ≤ 2019, validation 2021–2022, test 2023–2026 (`config/splits.yaml`).
Rows without published sex M/F are excluded from the main analyses (D24); sex is never inferred.
Known limitations: almost no non-finishers in the release (results are conditional on finishing, D22);
New York 2026 has no start temperature; person links cover only marathons present in the release.

## What this repository contains

- **Aggregated tables and figures only** (`outputs/`, `research/`): counts, prevalences, quantiles and
  test statistics by race, period, sex, decile or edition. Cells with fewer than 10 runners are suppressed.
- Code, configuration and documentation.

**Counting convention (D38).** A count pooled over several editions counts **race results** (one finisher in
one edition), not people: a person who finished several editions counts once per edition. Some tables and the
frozen analysis plan (§9) name such counts "runners"; they are left unchanged and read as race results.

## What it does not contain

- **No raw or row-level data**: the release is read from a local copy (`config/paths.yaml`, gitignored);
  intermediate row-level files live in `data/` (gitignored).
- No names, bib numbers, source URLs or source runner identifiers; no person identifiers.
- No individual predictions: they never leave the local pipeline.

## Limits of the automated privacy check

`wall.nb.check_notebook` runs on every notebook build (`scripts/build_notebook_0*.py --execute`); together with
the `.gitignore` rules it covers:
- **displayed tables and text outputs** of the notebooks: identifier column names (`id`, `person_id`, `bib`,
  `name`, `source_url`, `record_id`, …), tables longer than 120 rows, and 32-character hexadecimal identifiers;
- **the tracked file inventory**: no raw release file, row-level Parquet, model binary or prediction file is
  versioned (`data/`, `models/*` except the manifests, `outputs/row_level/` are gitignored); the tracked CSVs are
  aggregate tables.

What it **cannot prove**:
- the absence of a name or identifier in **free text** (Markdown, figure titles, captions, commit messages) that
  does not match its patterns;
- the content of **images** (rendered figures in notebooks or `outputs/figures/`): pixels are not inspected;
- that every displayed cell has at least 10 runners: suppression is applied when the aggregate tables are written,
  not re-checked by `check_notebook`.

Hence a visual check of the exported figures (`python scripts/export_figures.py`) and a read-through of the
published text before any publication ([`docs/MAINTAINING.md`](docs/MAINTAINING.md), "Before publishing"). The published tables themselves follow an
explicit schema, `research/public_outputs_schema.md`: every table, its columns, their meaning, the unit of
aggregation and the smallest count. `tests/test_public_schema.py` fails on an unlisted table, an undeclared column
or a count of 1 to 9 runners.

To reproduce, download the release from the DOI above, set the paths in `config/paths.yaml`
(template `config/paths.example.yaml`) and follow [`docs/REPRODUCING.md`](docs/REPRODUCING.md).
