# Can we predict hitting the marathon wall?

[![tests](https://github.com/suzannegtx/predict-marathon-wall/actions/workflows/tests.yml/badge.svg)](https://github.com/suzannegtx/predict-marathon-wall/actions/workflows/tests.yml)

**Beyond the Numbers — Project 06**

From what is known at the 20 km mark of a marathon, can we rank finishers by their risk of a severe late pace collapse? And do those predictions hold on races and years the model has never seen?

This is a **retrospective** analysis of finishers with a complete record of 5 km splits: two inputs use the whole field's 20 km splits, part of which arrive after the runner concerned passes 20 km. The robustness variant R3, without them, gives the estimate compatible with real time. Most of the signal is in the runner's own first 20 km, combined with sex and age (post-hoc ablation, D37).

> **Status:** analysis plan frozen ([`research/analysis_plan_v1.md`](research/analysis_plan_v1.md)); models frozen and evaluated once on the test years ([`research/modelling/test_report.md`](research/modelling/test_report.md)); robustness analyses (pre-specified) and subgroup analyses (D36, post hoc, descriptive) done ([`research/modelling/robustness_report.md`](research/modelling/robustness_report.md)); independent review and response ([`research/review/`](research/review/)), with post-hoc checks D37 ([`research/modelling/posthoc_report.md`](research/modelling/posthoc_report.md)); results notebook [`notebooks/02_results.ipynb`](notebooks/02_results.ipynb). What the models are for, and not for: **[`MODEL_CARD.md`](MODEL_CARD.md)**. Data: see [`DATA_CARD.md`](DATA_CARD.md).

---

## What this project does

- **Ranks finishers by their risk of a late-race collapse from the information available at 20 km** (split paces, level, sex, age band, start temperature, how the field is drifting), with an optional history-aware model for returning runners.
- **Defines "the wall" in several complementary ways:** the established pace-based definition (Smyth, 2021), a continuous severity score, and a field-normalised definition that compares each runner with peers who reached 20 km at the same time, on the same day and course — separating abrupt collapse from progressive fade.
- **States the finisher condition explicitly:** the release has almost no non-finishers (22 core rows with a 20 km split, no starter counts), so predicted risk is the risk of a late collapse among runners who finish (D22).
- **Evaluates honestly:** splits by edition and by year, never by row; calibration by race; strict leakage controls.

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
├── CLAUDE.md                  # standing instructions for Claude Code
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
├── research/feasibility/      # feasibility notes and report
├── research/prompts/          # Claude Code session prompts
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

```bash
git clone <repo-url> && cd predict-marathon-wall
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
cp config/paths.example.yaml config/paths.yaml   # then edit the data paths
pytest
```

`requirements.txt` lists minimum versions. To reproduce the exact environment used for the analysis
(Python 3.13.7), install from the lock file instead:

```bash
pip install -r requirements.lock.txt && pip install -e .
```

## Full reproduction from a clean clone

The aggregated tables, reports and notebooks are in the repository; reproducing them from the raw release takes
the steps below. Reference machine: Windows 11 laptop, Intel i7-1360P, 32 GB RAM, Python 3.13.7, on mains power
(Windows forces sleep on battery). The code also runs on Linux (the test suite runs on GitHub Actions, Ubuntu);
the long chains were only run on Windows. `data/` reached 2.4 GB on the reference run, plus about 1.7 GB for the
release files read.

**1. Data (not in the repository).** Download the Pace Notes release `pace-notes-marathon-half-20261113-1113`
(A. Kam, CC BY 4.0, [doi:10.6084/m9.figshare.34858428.v3](https://doi.org/10.6084/m9.figshare.34858428.v3)). The
code reads the folders `core/` and `person_ids/`. Check the files against the release's own `core/SHA256SUMS.txt`;
the files read by this project have these SHA-256:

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

Optional: the Project 01 base layer (`project01.results_core` in `config/paths.yaml`) is used only by the F1
parity test; without it that test is skipped.

**2. Environment.**

```bash
git clone https://github.com/suzannegtx/predict-marathon-wall.git && cd predict-marathon-wall
python -m venv .venv && .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.lock.txt && pip install -e .
copy config\paths.example.yaml config\paths.yaml        # macOS/Linux: cp; then set the two release folders
git config core.hooksPath .githooks
pytest -q                                               # all tests run once the data and base layer exist
```

**3. Pipeline, in order** (each command writes aggregated tables to `outputs/tables/` and row-level files to the
gitignored `data/`; times on the reference machine).

| Step | Command | Time |
|---|---|---|
| Cleaned base layer (Project 01 rules) | `python -m wall.data core` then `python -m wall.data extended` | not recorded |
| Feasibility checks F1–F15, labels (notebook 00) | `python -m wall.f3`, `python -m wall.f5f6`, `python -m wall.f8f10`, `python -m wall.f13f14`, `python -m wall.external` | not recorded |
| Model frames | `python -m wall.matrices` | not recorded |
| Training and tuning (training years only) | `python -m wall.run_training --detach`, progress `python -m wall.run_status` | 4.4 h (573 tasks) |
| Validation, Platt, thresholds, leakage alarm | `python -m wall.run_validation`, `python -m wall.validation_report` | not recorded |
| Freeze | `python -m wall.manifest`, commit `models/manifest.json`, annotated tag `p06-models-frozen` | — |
| Test evaluation, run twice | `python -m wall.evaluate_test`, `python -m wall.evaluate_test --out data/rerun` | 37 min and 51 min |
| Post-hoc test analyses D33, D34, report | `python -m wall.evaluate_d33`, `python -m wall.evaluate_d34`, `python -m wall.test_report` | not recorded |
| Robustness R1–R9 and subgroups D36 (chain) | `python -m wall.run_robustness --detach`, progress `python -m wall.run_status robustness`; then `python -m wall.calibration_d36` | ≈ 16 min training, 1 h 15–1 h 50 per evaluation run, 33 min subgroups |
| Post-hoc checks D37 (chain) | `python -m wall.run_posthoc --detach`, progress `python -m wall.run_status posthoc`; then `python -m wall.posthoc_report` | ≈ 5 min training, 21 min and 18 min for the two evaluation runs |
| Notebooks | `python scripts/build_notebook_00.py --execute`, `python scripts/build_notebook_01.py --execute`, `python scripts/build_notebook_02.py --execute` | seconds |

**Freeze and the test guard.** The test rows open only when the freeze tag exists, every model file matches its
SHA-256 in the manifest, and the manifest equals its version at the tag (`wall.guard`). The model files are not
versioned, so a fresh clone that only reads the published tags cannot pass the guard. To reproduce the scores,
retrain (steps above) and freeze in your own copy: the published manifests let you compare hashes, but byte
identity of retrained model files across machines is not guaranteed. Expected outputs: the tables of
`outputs/tables/` (compare the CSVs; the determinism JSON files list their SHA-256).

**Run metadata of the frozen computations.** `outputs/run_metadata/main.json`, `robustness.json` and
`posthoc_d37.json` (written by `python -m wall.run_metadata` from the run logs) record, for the main models, the
robustness models and the D37 checks: freeze tag, commit and date, SHA-256 of the manifest at its tag, code
commits; SHA-256 of the release files read (checked against the release's `SHA256SUMS.txt`); Python, platform,
CPU, threads, RAM and package versions of each run; start and end of training, freeze and each evaluation run
(Chicago time); SHA-256 of every table of the determinism check. Values the runs did not record are written
"not recorded".

**Git side effects.** The robustness and post-hoc chains commit the manifest and tables, create the freeze tag
and push both. For a local run, set `WALL_NO_PUSH=1` before launching (commits and tags stay local), or run the
chains in your own fork. `python -m wall.run_robustness --smoke DIR` checks the code path on 3 % of the training
rows without git.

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
2. **Visual check of exported figures**: open every figure to be published (notebook outputs and
   `outputs/figures/`) and check that no title, label, annotation or legend names a runner or shows a group of
   fewer than 10 runners.
3. Read the published text (posts, captions, model card) against the wording rules of `research/writing_notes.md`.
4. Cite the Pace Notes release (A. Kam, CC BY 4.0, DOI 10.6084/m9.figshare.34858428.v3).

## Continuous integration

GitHub Actions (`.github/workflows/tests.yml`) installs `requirements.lock.txt` and runs `pytest` on every push
and pull request. The data is never in the repository, so tests that read the local release or local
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

## Citation and licence

Please cite the Pace Notes release when reusing results. Code licence: TBD.
