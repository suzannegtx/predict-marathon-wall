# Full reproduction from a clean clone

Back to the [README](../README.md). Codes such as D33 or R1 refer to the decision log and analyses of
[`research_protocol.md`](../research_protocol.md).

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
compare them with the hashes above. Optional: the base layer of the earlier pipeline (`project01.results_core` in
`config/paths.yaml`, not published) is used only by the F1 parity test; without it that test is skipped.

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
| Cleaned base layer | `python -m wall.data core`, then `python -m wall.data extended` | not recorded |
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
