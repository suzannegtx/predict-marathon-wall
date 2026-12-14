# Can we predict hitting the marathon wall?

[![tests](https://github.com/suzannegtx/predict-marathon-wall/actions/workflows/tests.yml/badge.svg)](https://github.com/suzannegtx/predict-marathon-wall/actions/workflows/tests.yml)

**Beyond the Numbers — Project 06**

Using information recorded up to 20 km, evaluated retrospectively on finishers, can we rank marathon runners by their risk of a severe late pace collapse? And do those rankings hold on races and years the model has never seen?

Every model is evaluated on runners who finished, with a complete record of 5 km splits — a population known only after the race — so no result here is a live prediction at the 20 km crossing. The main models also use two summaries of the whole field's 20 km splits. The robustness variant R3 and the post-hoc check D37b, which drop those two inputs, only show that the conclusions do not depend on them. A model using only the runner's own splits up to 20 km, sex and age performs about as well as the full model (post-hoc ablation, D37c).

> **Status:** analysis plan frozen ([`research/analysis_plan_v1.md`](research/analysis_plan_v1.md)); models frozen and evaluated on the test years in one frozen evaluation, replayed for determinism ([`research/modelling/test_report.md`](research/modelling/test_report.md)); robustness analyses (pre-specified) and subgroup analyses (D36, post hoc, descriptive) done ([`research/modelling/robustness_report.md`](research/modelling/robustness_report.md)); independent review and response ([`research/review/`](research/review/)), with post-hoc checks D37 ([`research/modelling/posthoc_report.md`](research/modelling/posthoc_report.md)); results notebook [`notebooks/02_results.ipynb`](notebooks/02_results.ipynb). What the models are for, and not for: **[`MODEL_CARD.md`](MODEL_CARD.md)**. Data: see [`DATA_CARD.md`](DATA_CARD.md). A guided tour for non-specialists, from race splits to conclusions: **[`docs/guide/marathon-wall-guided-tour.pdf`](docs/guide/marathon-wall-guided-tour.pdf)** (Word source alongside, CC BY 4.0).

---

## What this project does

- **Ranks finishers by their risk of a late-race collapse, using information recorded up to 20 km, evaluated retrospectively on finishers** (split paces, level, sex, age band, start temperature, how the field is drifting), with an optional history-aware model for returning runners.
- **Defines "the wall" in several complementary ways:** the established pace-based definition (Smyth, 2021), a continuous severity score, and a field-normalised definition that compares each runner with peers who reached 20 km at the same time, on the same day and course — separating abrupt collapse from progressive fade.
- **States the finisher condition explicitly:** the release has almost no non-finishers (22 core rows with a 20 km split, no starter counts), so predicted risk is the risk of a late collapse among runners who finish (D22).
- **Evaluates honestly:** splits by edition and by year, never by row; calibration reported overall and by race; leakage controls on every input.

The full design is in [`research_protocol.md`](research_protocol.md).

## Data

Pace Notes public release `pace-notes-marathon-half-20261113-1113` by Andrew Kam — [Figshare DOI 10.6084/m9.figshare.34858428.v3](https://doi.org/10.6084/m9.figshare.34858428.v3) — licensed **CC BY 4.0**.

The raw data is **not** included in this repository. Download the release yourself and point the code to it (see *Setup*). Cleaning rules are reused from Project 01 (*The Performance Paradox*).

Ethics: outputs are aggregates only; cells with fewer than 10 runners are suppressed; no runner is named; individual predictions never leave the pipeline.

## Repository layout

```
predict-marathon-wall/
├── README.md
├── MODEL_CARD.md              # intended use, results, limits of the models
├── DATA_CARD.md               # data source, samples, what the repository contains
├── research_protocol.md       # design, hypotheses, decision log
├── config/
│   ├── paths.example.yaml     # copy to paths.yaml (gitignored) and set data paths
│   ├── labels.yaml            # wall-definition parameters (frozen after feasibility)
│   ├── splits.yaml            # edition-level split design (frozen)
│   ├── race_map.yaml          # release city keys -> races (external validation)
│   └── p01_rules.yaml         # Project 01 cleaning rules (vendored, unchanged)
├── src/wall/
│   ├── config.py              # loads config/*.yaml
│   ├── p01/                   # vendored Project 01 cleaning code (commit 48226a2)
│   ├── data.py                # loading + Project 01 cleaning rules
│   ├── segments.py            # segment paces, field-normalised paces
│   ├── labels.py              # all wall definitions
│   ├── features.py            # feature registry with available_at_km
│   ├── splits.py              # edition-level splits
│   ├── models.py              # baselines, logistic regression, LightGBM
│   ├── evaluate.py            # PR-AUC, calibration, bootstrap by edition
│   └── interpret.py           # SHAP, coefficients
├── tests/                     # incl. test_no_leakage.py
├── notebooks/                 # numbered, thin; logic lives in src/
├── docs/guide/                # guided tour for non-specialists (PDF and Word, CC BY 4.0, D41)
├── research/feasibility/      # feasibility notes and report
├── outputs/                   # aggregated tables and figures only
└── data/                      # gitignored
```

## Workflow

| Stage | Content | Gate |
|-------|---------|------|
| 0 | Feasibility study (checks F1–F15) | Go / no-go; label parameters frozen |
| 1 | Analysis plan frozen (git tag `p06-analysis-plan-v1` pushed to GitHub) | Protocol frozen |
| 2 | Labels and features | Leakage tests pass |
| 3 | Models (baselines → logistic regression → LightGBM) | Tuning on training years only |
| 4 | Evaluation on held-out editions, calibration, robustness | One frozen evaluation per freeze, replayed for determinism |
| 5 | Interpretation and write-up | — |

## Setup

To read and test the code (for a full reproduction of the results, see the next section):

```bash
git clone https://github.com/suzannegtx/predict-marathon-wall.git && cd predict-marathon-wall
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp config/paths.example.yaml config/paths.yaml   # then edit the data paths
pytest                                           # data-dependent tests are skipped until data/ exists
```

`requirements.txt` lists minimum versions. To reproduce the exact environment used for the analysis
(Python 3.13.7), install from the lock file instead:

```bash
pip install -r requirements.lock.txt && pip install -e .
```

## Full reproduction from a clean clone

The aggregated tables, reports and notebooks are in the repository; reproducing them from the raw release takes
the steps below. Reference machine: Windows 11 laptop, Intel i7-1360P, 32 GB RAM, Python 3.13.7, on mains power
(Windows forces sleep on battery). The code also runs on Linux (the test suite runs on GitHub Actions, Ubuntu and Windows);
the long chains were only run on Windows. `data/` reached 2.4 GB on the reference run, plus about 1.7 GB for the
release files read.

**1. Data (not in the repository).** Download the Pace Notes release `pace-notes-marathon-half-20261113-1113`
(A. Kam, CC BY 4.0, [doi:10.6084/m9.figshare.34858428.v3](https://doi.org/10.6084/m9.figshare.34858428.v3)). The
code reads the folders `core/` and `person_ids/`. The files read by this project have these SHA-256:

| File | SHA-256 |
|---|---|
| `core/race_records.parquet` | `d56d8e4b850ae64659c9efe8768135bf29d8d4af6a5e489221cd57de25541678` |
| `core/edition_meta.parquet` | `bc6583569e2b62810f6dc2dc17ce426d92c5d79127b65c47f4e965e04b5cbad7` |
| `core/race_conditions.parquet` | `98c46d81c54a9d3496e3f0e0997d74f48f34fa8bf0354d04854799a60cbc7f4f` |
| `core/qa_row_flags.parquet` | `62bfffcd4ebc9cc01754dd377a0e2900dbc58619305ebab27c5f85bc2f8919c6` |
| `core/record_flags.parquet` | `a462bc8d77cd201b1d61cb960981de831ca0a7a387a6b415200d6347d7ee799f` |
| `core/pending_review_flags.parquet` | `0aa038c3b1dc2947d4249df6f6d0cf9f0a2e746eee8f9922bdfd9ccbb845d71b` |
| `core/EDITION-TIERS.csv` | `f3a8f5ed2f696f3c0945fcaf83d324a2592c7f14731ace73da19610016e949bd` |
| `core/RELEASE-ROW-EXCLUSIONS.parquet` | `b1752d7d6723a15118aaddd17931a0312e799dcac6c87fb04a6454a0ae4af77f` |
| `core/course_segments.parquet` | `42cc28ae06f2041901b466e75c30aa442ecdab5500984144abda06d49c336e16` |
| `person_ids/person-ids-v5.1-race_results_linked.parquet` | `60d528ee5f47360a6222674ea684af0e3631fd9ed1a696d825c88babe9f3a593` |
| `person_ids/person-ids-v5.1-persons.parquet` | `f94e63aceb446f18cefda9f0b39f585ad80f9dac5fc99abc62d1d6904abdb89a` |

The nine `core/` files are listed in the release's `core/SHA256SUMS.txt`; the two `person_ids/` files are not, so
compare them with the hashes above. Optional: the Project 01 base layer (`project01.results_core` in
`config/paths.yaml`) is used only by the F1 parity test; without it that test is skipped.

**2. A disposable clone.** A normal clone already holds the three published freeze tags (`p06-models-frozen`,
`p06-robustness-frozen`, `p06-posthoc-frozen`). Do **not** recreate or move them: reproduce in a disposable clone,
in **verification mode**. In that mode nothing is committed, tagged or pushed; the test guard still requires the
published tags and the local model hashes, and reports (instead of refusing) a locally retrained manifest that
differs from the one at its tag — the test results are already public, so blinding no longer applies.

PowerShell (Windows):

```powershell
git clone https://github.com/suzannegtx/predict-marathon-wall.git p06-verify; cd p06-verify
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements.lock.txt; pip install -e .
copy config\paths.example.yaml config\paths.yaml      # then set the two release folders
git config core.hooksPath .githooks
$env:WALL_VERIFY = "1"; $env:WALL_NO_PUSH = "1"         # verification mode for every command of the session
pytest -q                                              # setup check: data-dependent tests are skipped until data/ exists
```

macOS / Linux:

```bash
git clone https://github.com/suzannegtx/predict-marathon-wall.git p06-verify && cd p06-verify
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock.txt && pip install -e .
cp config/paths.example.yaml config/paths.yaml        # then set the two release folders
git config core.hooksPath .githooks
export WALL_VERIFY=1 WALL_NO_PUSH=1
pytest -q
```

**3. Pipeline, in order** (aggregated tables to `outputs/tables/`, row-level files to the gitignored `data/`;
times on the reference machine; each step must finish without error before the next).

| Step | Command | Time |
|---|---|---|
| Cleaned base layer (Project 01 rules) | `python -m wall.data core`, then `python -m wall.data extended` | not recorded |
| Feasibility F1, F2, F12 (data checks) | `python -m wall.feasibility` | not recorded |
| Feasibility F3–F14, labels (notebook 00) | `python -m wall.f3`, `python -m wall.f5f6`, `python -m wall.f8f10`, `python -m wall.f13f14`, `python -m wall.external` | not recorded |
| Model frames | `python -m wall.matrices --rebuild` (`--rebuild` when the workspace was used before) | not recorded |
| Training and tuning (training years only) | `python -m wall.run_training --detach`, progress `python -m wall.run_status`; wait for "finished" | 4.4 h (573 tasks) |
| Validation, Platt, thresholds, leakage alarm | `python -m wall.run_validation` (must report no leakage alarm), `python -m wall.validation_report` | not recorded |
| Main manifest (no commit, no tag) | `python -m wall.manifest` | seconds |
| Test evaluation, run twice, determinism | `python -m wall.evaluate_test`, `python -m wall.evaluate_test --out data/rerun`, `python -m wall.determinism` | 37 min and 51 min |
| Post-hoc test analyses D33, D34 | `python -m wall.evaluate_d33`, `python -m wall.evaluate_d34` | not recorded |
| Robustness R1–R9 and subgroups D36 (chain) | `python -m wall.run_robustness --verify --detach`, progress `python -m wall.run_status robustness`; then `python -m wall.calibration_d36` | ≈ 16 min training, 1 h 15–1 h 50 per evaluation run, 33 min subgroups |
| Post-hoc checks D37 (chain) | `python -m wall.run_posthoc --verify --detach`, progress `python -m wall.run_status posthoc` | ≈ 5 min training, 21 min and 18 min for the two evaluation runs |
| History-tie diagnostic (second review) | `python -m wall.history_ties` | minutes |
| Final reports, after D36 and D37 | `python -m wall.test_report`, `python -m wall.robustness_report`, `python -m wall.posthoc_report` | seconds |
| Notebooks | `python scripts/build_notebook_00.py --execute`, `python scripts/build_notebook_01.py --execute`, `python scripts/build_notebook_02.py --execute` | minutes |
| **Compare with the published results** | `python -m wall.verify` | seconds |

The two chains, with `--verify`, train and evaluate exactly as the published runs but create no tag and make no
commit or push (`WALL_VERIFY` is passed to their subprocesses). Without `--verify` (and without the environment
variable) they create the freeze tags, which fails in a clone that already holds them.

**What `python -m wall.verify` compares.** (1) For each freeze, the SHA-256 of every locally retrained model file
against the manifest committed at its tag; byte identity across machines is not guaranteed, so a difference here
is a warning, not an error (exit code 0); `python -m wall.verify --strict` makes it an error. (2) Every public
output tracked at the reference commit (`HEAD` by default: the published state of the clone) under
`outputs/tables/`, `research/modelling/` and `notebooks/`, against the working tree: text files after normalising
line endings, notebooks on the text and HTML outputs of their code cells. Run times differ on every replay: the
timing file `outputs/tables/training_wallclock.json` is checked for its structure only, and timing columns
(`seconds`, `fit_seconds`, `compute_seconds`, ...) and the wall-clock sentence of the validation report are left
out of the comparison. `outputs/run_metadata/` (times and machine of the original runs) is not compared. Two kinds
of check are kept apart: the replay reproduces the original analyses, and the public files are the masked versions
of D38, so the comparison is made with the published (masked) tables; `outputs/tables/posthoc_determinism.json`
lists the fingerprints of these published tables and keeps those of the original runs under `pre_d38`, the only
key `wall.verify` leaves out (D40). The
report is written to `data/verify/verify_report.json`; the command exits with an error if a public output
differs or is missing.

**Freeze and the test guard.** In normal mode, the test rows open only when the freeze tag exists, every model
file matches its SHA-256 in the manifest, and the manifest equals its version at the tag (`wall.guard`). The
model files are not versioned. To run a new analysis with your own freezes instead of a verification, use a
clone without the three model-freeze tags (keep `p06-analysis-plan-v1`); the chains create the tags locally and
push nothing unless `--push` is given.

**Run metadata of the frozen computations.** `outputs/run_metadata/main.json`, `robustness.json` and
`posthoc_d37.json` (written by `python -m wall.run_metadata` from the run logs of the published runs) record,
for the main models, the robustness models and the D37 checks: freeze tag, commit and date, SHA-256 of the
manifest at its tag, code commits; SHA-256 of the release files read (the nine `core/` files checked against the
release's `SHA256SUMS.txt`); Python, platform, CPU, threads, RAM and package versions of each run; start and end
of training, freeze and each evaluation run (Chicago time); SHA-256 of every table of the determinism check
(prediction files are compared as frames, not hashed). Values the runs did not record are written
"not recorded". Do not regenerate them in a verification clone: they describe the published runs.

**Git side effects.** Without `--verify`, the robustness and post-hoc chains commit the manifest and tables and
create the freeze tag, in the local repository only. They push the commits and the tag only with `--push`
(`python -m wall.run_robustness --detach --push`); `WALL_NO_PUSH=1` forbids pushing even then. The boolean
environment variables (`WALL_VERIFY`, `WALL_PUSH`, `WALL_NO_PUSH`) accept `1/true/yes/on` and
`0/false/no/off/empty`; any other value stops the command with an error (`wall.envflags`).
`python -m wall.run_robustness --smoke DIR` checks the code path on 3 % of the training rows without git.

## Regenerating the notebooks

Notebooks 00, 01 and 02 are built from scripts and read aggregated tables of `outputs/tables/` (notebook 00 also
reads one training-period column through the guard), so they run in seconds to minutes. From the repository root,
with the package installed:

```bash
python scripts/build_notebook_00.py --execute    # notebooks/00_feasibility.ipynb
python scripts/build_notebook_01.py --execute    # notebooks/01_validation.ipynb
python scripts/build_notebook_02.py --execute    # notebooks/02_results.ipynb
```

Without `--execute` the scripts write the cells only. With it, they run the notebook in place and check the saved
outputs for row-level content (`wall.nb.check_notebook`); the script exits with an error if anything is found.

## Before publishing

The automated privacy check has limits (see `DATA_CARD.md`, "Limits of the automated privacy check"). Before any
figure, notebook or text leaves the repository:

1. Rebuild the notebooks with `--execute` (runs `check_notebook`) and run `pytest -q`.
2. **Visual check of exported figures**: `python scripts/export_figures.py` writes every figure of notebooks 00–02
   and the versioned PNGs of `outputs/figures/` to `outputs/figures_review/` (not versioned), with an `index.csv`;
   open each one and check that no title, label, annotation or legend names a runner or shows a group of fewer
   than 10 runners.
3. **Schema of the public tables**: `research/public_outputs_schema.md` (generated by `python -m wall.schema_doc`)
   lists every published table with its columns, their meaning, the unit of aggregation and the smallest count;
   `tests/test_public_schema.py` fails if a published table is missing from it, has an undeclared column, or holds
   a count of 1 to 9 runners, and, for every tracked table, if such a count can be derived by difference (nested
   counts, a total minus its published cells, published margins; D38, `wall.privacy`). Regenerate it after any
   change to the published tables. `tests/test_no_personal_paths.py` fails if a tracked file holds an absolute
   user path.
4. Read the published text (posts, captions, model card) against the wording rules of `research/writing_notes.md`.
5. Cite the Pace Notes release (A. Kam, CC BY 4.0, DOI 10.6084/m9.figshare.34858428.v3).

## Continuous integration

GitHub Actions (`.github/workflows/tests.yml`) installs `requirements.lock.txt` and runs `pytest` on every push
and pull request, on Ubuntu and Windows with Python 3.12 and 3.13. The data is never in the repository, so tests that read the local release or local
intermediate files are marked `@pytest.mark.needs_data` and skipped automatically when `config/paths.yaml` or
`data/` is missing (`tests/conftest.py`); every other test runs.

## Commit messages

Commit messages are UTF-8 without BOM. A versioned hook strips a BOM if one slips in (some Windows tools add
one); enable it once per clone:

```bash
git config core.hooksPath .githooks
```

## Leakage policy (short version)

A feature is allowed only if it refers to the runner's race up to 20 km or to information known before the start. Every feature declares `available_at_km`; `tests/test_no_leakage.py` fails if any feature exceeds 20. Two field-context features use the whole field's 20 km splits, so the analysis is retrospective (see above). M1 preprocessing (splines, scaling, imputation, encoding) is fitted inside the training folds; Platt recalibration of M2 is fitted on the validation years 2021–2022. History features were built once before the tuning folds and the LightGBM category vocabulary comes from all training editions (limits recorded after the independent review). The feasibility phase read test rows for data checks, labels and counts (D27); model scores on test rows were computed only after each freeze, in one frozen evaluation replayed once for determinism.

## References

- Smyth, B. (2021). How recreational marathon runners hit the wall. *PLOS ONE* 16(5): e0251513. https://doi.org/10.1371/journal.pone.0251513
- Johansson, M., Atterfors, J., & Lamm, J. (2023). Pacing patterns of half-marathon runners. *IJCSS* 22(1): 124–138. https://doi.org/10.2478/ijcss-2023-0014

See the protocol for the full list.

## Authorship and use of AI tools

This project was conceived, designed and directed by Suzanne Guilteaux. AI tools were used extensively to implement and review it.

- **Design and decisions — Suzanne Guilteaux.** Research questions and scope; the research protocol and the analysis plan, frozen (git tag) before any model was trained; the decisions recorded in the log (`research_protocol.md`, §0), most of which she originated and all of which she approved before they were applied; the decisions taken in response to both reviews (`research/review/response_to_review.md`).
- **Implementation — Claude Code (Anthropic), under her direction.** Code (`src/`, `scripts/`, `tests/`), computations, and drafts of the reports, notebooks, Data Card and Model Card. Work proceeded in sessions with checkpoints at which she reviewed the results and approved the next step. She reviewed the checkpoint outputs and most of the reports; she did not review all of the code line by line. Code correctness is checked by the test suite and by the reviews below. The session instructions are not published; they are available on request.
- **Reviews and audit.** The two reviews in `research/review/` were written by separate Claude Code sessions that had not built the project, not by human reviewers. A pre-publication audit (privacy, personal information, consistency) was carried out with Codex (OpenAI). Every commit carries a `Co-Authored-By: Claude` line.

## Repository history

The history of this repository was cleaned before publication: personal information and working files were removed, and the small-count masking of D38 was applied to every earlier version of the files concerned (D39 in `research_protocol.md`, with the table of commit identifiers before and after). The original history, with its freeze tags pushed at their original dates, is kept and available on request.

## Citation and licence

Two licences, by path:

| What | Licence | File |
|------|---------|------|
| Code: `src/`, `scripts/`, `tests/` and the code cells of `notebooks/` | MIT, Copyright (c) 2026 Suzanne Guilteaux | [`LICENSE`](LICENSE) |
| Everything else: the guided tour (`docs/guide/`), reports and notes (`research/`, `research_protocol.md`), Data Card, Model Card, README, tables (`outputs/tables/`, `outputs/run_metadata/`), figures, text of the notebooks | CC BY 4.0, Suzanne Guilteaux | [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0) |

The tables and figures are derived from the Pace Notes release (A. Kam, CC BY 4.0, DOI
10.6084/m9.figshare.34858428.v3): when reusing them, credit both this project and the Pace Notes release.
`src/wall/p01/` comes from Project 01 of the same series, by the same author, republished here under MIT
([`NOTICE`](NOTICE)). How to cite this project: [`CITATION.cff`](CITATION.cff).
