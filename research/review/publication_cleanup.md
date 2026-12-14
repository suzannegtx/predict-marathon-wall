# Publication cleanup (December 2026)

Preparation of the repository for public release, after an **external publication audit** of privacy, personal
information and consistency, and after a verification of each of its findings in this repository. Decisions:
D38 (secondary suppression, race results) in the protocol decision log; D39 (history rewrite) to follow.

**What did not change.** No model was retrained and no evaluation was rerun. The three model manifests and the
freeze tags are unchanged: `wall.guard.manifest_ok` and the manifest-versus-tag check pass for the main,
robustness and post-hoc freezes (44, 54 and 6 model files identical). Published values changed only where a
count was masked (block A). The frozen analysis plan (`research/analysis_plan_v1.md`) and the two reviews of
this folder are unchanged.

**Status of each finding.** *Reproduced*: the issue was recomputed from the published files. *Checked in the
code*: confirmed by reading the code or the configuration. Commits are on the branch `publication-cleanup`; their
identifiers are those before the history rewrite (mapping in D39).

## 1. Findings of the external audit

| # | Finding | Status | Correction | Files | Commit |
|---|---------|--------|------------|-------|--------|
| A1 | F12: counts of 1 to 9 recoverable as the gap between rows without sex among all finishers and among pacing rows (4 editions) | Reproduced | All-finisher count masked on those editions (D38) | `outputs/tables/f12_missing_sex_by_edition.csv`, `src/wall/f3.py`, `src/wall/privacy.py` | Block A, `dcb55aa` |
| A2 | F2: three editions named with a published total, so their sum (< 10) was recoverable | Reproduced | Fourth core edition masked so that the total minus the published cells is 0; text without per-edition counts | `outputs/tables/f2_nonfinishers_core_by_edition.csv`, `research/feasibility/F2_nonfinishers.md`, `src/wall/feasibility.py` | Block A, `dcb55aa` |
| A3 | Privacy test limited to `outputs/` and to single columns | Checked in the code | Test covers every tracked table, archive included; checks nested columns, nested populations, totals and margins; a fabricated pre-D38 F12 table is caught | `tests/test_public_schema.py`, `src/wall/privacy.py`, `src/wall/schema_doc.py` | Block A, `dcb55aa` |
| B1 | User paths and an organisation name in tracked files (instructions file, one session prompt), in every commit and tag | Reproduced | Session prompts and the instructions file removed from the repository (kept locally, ignored); references replaced; test against absolute user paths. History: D39 | `.gitignore`, `README.md`, `config/splits.yaml`, `research_protocol.md`, `tests/test_no_personal_paths.py` | Block B, `c8cd39f` |
| B2 | `.gitignore` without Word drafts or `.env*` | Checked in the code | Word drafts by name, `*.docx`, Office lock files, `.env*` except `.env.example`, `local/` | `.gitignore`, `tests/test_config.py` | Block B, `c8cd39f` |
| B3 | A local snapshot reference held the three Word drafts (with the author's name in their metadata) | Reproduced (local only, never pushed) | Reference deleted after a verified backup bundle kept outside the repository | — | — |
| C1 | `wall.verify` failed on a model-hash difference, which the README called informative | Checked in the code | Warning and exit code 0; `--strict` to fail | `src/wall/verify.py`, `tests/test_verify.py`, `README.md` | Block C, `be0e78a` |
| C2 | Run-time files compared byte for byte | Checked in the code | `training_wallclock.json` compared on its structure; timing columns and the wall-clock sentence left out of the comparison | same | Block C, `be0e78a` |
| D1 | The robustness and post-hoc chains pushed by default | Checked in the code | Commits and freeze tags stay local; push only with `--push`; `WALL_NO_PUSH=1` forbids it | `src/wall/run_robustness.py`, `src/wall/run_posthoc.py`, `tests/test_verify.py`, `tests/test_posthoc.py`, `README.md` | Block D, `07503ba` |
| D2 | Boolean environment variables read as "set or not": `WALL_VERIFY=0` switched the guard into verification mode | Checked in the code | One parser (`wall.envflags.env_flag`): `1/true/yes/on`, `0/false/no/off/empty`, anything else is an error | `src/wall/envflags.py`, `src/wall/guard.py` | Block D, `07503ba` |
| E1 | No licence | Checked | MIT for the code, CC BY 4.0 for everything else, data attribution kept; provenance of `src/wall/p01/` (Project 01, same author, no licence of its own, republished under MIT) | `LICENSE`, `LICENSE-CC-BY-4.0`, `NOTICE`, `CITATION.cff`, `README.md`, `MODEL_CARD.md`, `DATA_CARD.md`, `src/wall/p01/__init__.py` | Block E, `fb87152` |
| E2 | No dependencies in `pyproject.toml` | Checked | Runtime dependencies with the lower bounds of `requirements.txt` (met by the lock file), optional extras; test | `pyproject.toml`, `tests/test_packaging.py` | Block E, `fb87152` |
| E3 | `requires-python >=3.12` but CI on 3.13 only | Checked | CI on Ubuntu and Windows, Python 3.12 and 3.13; every locked package resolves to a wheel for 3.12 on both platforms, so `>=3.12` is kept | `.github/workflows/tests.yml`, `README.md` | Block E, `fb87152` |
| F1 | Instructions file still described session 4 | Checked | File no longer published; updated locally | — | Block B |
| F2 | F2 note: design decision "pending" | Checked | Refers to D22 | `research/feasibility/F2_nonfinishers.md` | Block F, `8a7badd` |
| F3 | F12 note and feasibility report: D24 "proposed, not applied" | Checked | D24 presented as adopted, extended to sex X by D29 | `research/feasibility/F12_selection.md`, `research/feasibility/feasibility_report.md` | Block F, `8a7badd` |
| F4 | Counts pooled over several editions called "runners" | Checked | "Race results" in the Data Card (with the convention), Model Card and notebooks; frozen plan §9 and tables unchanged (D38 b) | `DATA_CARD.md`, `MODEL_CARD.md`, `scripts/build_notebook_0*.py`, `notebooks/` | Block F, `8a7badd` |
| K1 | An earlier version of `outputs/figures/f5_mixture.png` remains in the history | Checked | Kept as is (author's decision) | — | — |
| K2 | Three superseded tables in `research/feasibility/archive/` | Checked | Kept as is (author's decision); their README names the decision that replaced them (D25); they pass the D38 checks | — | — |

## 2. Findings added during the verification

| # | Finding | Status | Correction | Files | Commit |
|---|---------|--------|------------|-------|--------|
| N1 | F12 note: the validation total of rows without sex, with two editions published, gave the sum (< 10) of the two suppressed editions | Reproduced | Total given as "about 100" | `research/feasibility/F12_selection.md` | Block A, `dcb55aa` |
| N2 | F2 note: non-core count minus the named edition gave the sum (< 10) of two named editions | Reproduced | Those two editions no longer named | `research/feasibility/F2_nonfinishers.md` | Block A, `dcb55aa` |
| N3 | F2 note: stop location, the 40 km count with the total gave the sum (< 10) of the 20 km and 30 km cells | Reproduced | No exact count by stop location | `research/feasibility/F2_nonfinishers.md` | Block A, `dcb55aa` |
| N4 | Post-hoc check P2a is a subset of P2b: the gap in `wall_v2` positives was below 10 | Reproduced | Positives and prevalence of P2a `wall_v2` masked (metrics unchanged) | `outputs/tables/posthoc_test_*.csv`, `research/modelling/posthoc_report.md`, `src/wall/evaluate_posthoc.py` | Block A, `dcb55aa` |
| N5 | `ext_editions`: rows not usable for pacing (rows minus usable rows) below 10 in 3 editions, also recoverable from the sums by race and period of `f1_noncore_*` | Reproduced | Not a D12 cell: data-quality control counts are outside the scope of D12 (D38). A first correction masked 18 editions; it was withdrawn and the table is published unmasked. The privacy test exempts these columns through a closed list (`wall.privacy.QA_COLUMNS`) | `outputs/tables/ext_editions.csv`, `src/wall/privacy.py`, `tests/test_public_schema.py` | Scope commit after block F |
| N6 | The model manifests must stay identical to their version at the tag (`wall.guard`), so commit identifiers recorded in them cannot be updated after a history rewrite | Checked in the code | Manifests, run metadata, reports and reviews keep their original identifiers; D39 gives the mapping | — | D39 |

Checked without a finding: the test-period total of rows without sex (the suppressed editions sum to 10 or more),
the training total, `history_ties_test`, the archived tables, and direct cells of 1 to 9 in every tracked table.

## 3. Checks

- `pytest`: 745 passed, none skipped (local data present).
- Notebooks 00–02 rebuilt with `--execute`: `check_notebook` clean; text and HTML outputs identical to the
  version before the cleanup (prose and figure titles changed only).
- `python -m wall.verify --ref <pre-cleanup commit>`: manifests 44/44, 54/54, 6/6 identical; 125 of 130 public
  outputs identical; the 5 that differ are the expected block A changes: `f12_missing_sex_by_edition.csv`, `f2_nonfinishers_core_by_edition.csv`, `posthoc_test_metrics.csv`,
  `posthoc_test_populations.csv`, `posthoc_report.md`. `posthoc_determinism.json` then kept the hashes of the tables
  written by the original runs, so a replay, which writes the masked tables, would have been reported as
  differing. Resolved by D40 (session 8): the file lists the fingerprints of the published, masked tables and
  keeps the original ones under `pre_d38`, the only key `wall.verify` leaves out.
- Search of the final tree for personal information: no user path, local account name, organisation name or
  personal e-mail address. The author's name (licence, citation, package metadata, README) and the GitHub
  account in the repository URL are there by the author's decision.

## 4. History rewrite (D39)

Done on a mirror clone with `git filter-repo`: working files removed from every commit, identity rewritten to the
GitHub no-reply address, the D38 masking applied to the 11 earlier versions of the files concerned, all 79 commits
kept, commit and tag messages unchanged, the four freeze tags with the same names, messages and dates. At each tag,
the tree differs from the original only by the removed files and the masked files. No personal information and no
derivable small count in any version (all 272 versions of the tables and notes checked). Mapping of the commit
identifiers: D39 in the protocol. The original repository is kept private as an archive.

## 5. Remaining

- `CITATION.cff`: version 1.0.0 set; release date at the `v1.0.0` tag.
- CI on the new repository (first run of the Ubuntu/Windows × 3.12/3.13 matrix).
