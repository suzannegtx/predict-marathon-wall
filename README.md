# Can we predict hitting the marathon wall?

[![tests](https://github.com/suzannegtx/predict-marathon-wall/actions/workflows/tests.yml/badge.svg)](https://github.com/suzannegtx/predict-marathon-wall/actions/workflows/tests.yml)

**Beyond the Numbers — Project 06**

Using information recorded up to 20 km, evaluated retrospectively on finishers, can we rank marathon runners by their risk of a severe late pace collapse? And do those rankings hold on later years, and on marathons the models have never seen?

**Short answer: yes for ranking, with clear limits.** The models put runners in a better order of risk than a lookup table of their profile, but most walls remain outside the group they flag, and their scores should not be read as personal probabilities.

**What "never seen" means here.** The main test uses new editions (2023–2026) of marathons whose earlier editions were in the training data. Marathons entirely new to the models are a separate, exploratory check: 18 editions of 11 other races, with models that use neither age nor race. The ranking stays better than chance there too ([test report](research/modelling/test_report.md), §2.9).

## Results at a glance

Test years 2023–2026: 784,267 race results from 25 editions of 8 large city marathons, never used to train or tune a model.

When the 10 % of finishers with the highest scores are flagged, what share of all the walls do they contain? (Chance = 10 %.)

| Definition of the wall | How common | Profile lookup (sex, age band, speed at 20 km) | Main model (logistic regression) [95 % CI] |
|---|---|---|---|
| **Classic** (`wall_smyth30`): at least 25 % slower than the runner's own average pace between 5 and 20 km, over at least 5 cumulative kilometres after 30 km | 24.7 % of finishers | 16.3 % | **23.0 %** [19.9; 26.7] |
| **Relative to peers** (`wall_v2`): an abrupt, lasting slowdown compared with runners of similar speed in the same race | 4.0 % of finishers | 17.0 % | **31.7 %** [29.8; 33.2] |

This measure was chosen after seeing the results (D33). The tests fixed in advance use another one, PR-AUC, and all four were supported: the main model ranks better than the profile lookup, and adding a runner's earlier marathons improves the ranking further, for both definitions ([`MODEL_CARD.md`](MODEL_CARD.md), §6).

**What limits these results**

- **Finishers only, after the fact.** Every model is evaluated on runners who finished, with a complete record of 5 km splits — a population known only after the race — so no result here is a live prediction at the 20 km crossing.
- **Order, not level.** For the classic wall, the models over-estimate the risk on the test years (about 8–9 % fewer walls than predicted), and the level varies by race and fails on races hotter than those used for training.
- **Prediction, not causes.** Nothing here is pacing, training or medical advice.

The main models also use two summaries of the whole field's 20 km splits. The robustness variant R3 and the post-hoc check D37b, which drop those two inputs, only show that the conclusions do not depend on them. A model using only the runner's own splits up to 20 km, sex and age performs about as well as the full model (post-hoc ablation, D37c).

## Where to start

| You want | Read |
|---|---|
| The story, without a technical background | [Guided tour (PDF)](docs/guide/marathon-wall-guided-tour.pdf), Word source alongside |
| The results, with figures | [`notebooks/02_results.ipynb`](notebooks/02_results.ipynb) |
| What the models are for, and not for | [`MODEL_CARD.md`](MODEL_CARD.md) |
| Where the data come from | [`DATA_CARD.md`](DATA_CARD.md) |
| The plan fixed before any predictive performance was measured on the real labels | [`research/analysis_plan_v1.md`](research/analysis_plan_v1.md) |
| The design and every dated decision (D1, D2, …) | [`research_protocol.md`](research_protocol.md) |
| The full results | [Test](research/modelling/test_report.md), [robustness](research/modelling/robustness_report.md) and [post-hoc](research/modelling/posthoc_report.md) reports |
| The reviews and the responses (AI-assisted, by separate sessions; no human reviewer) | [`research/review/`](research/review/) |
| To reproduce the results | [`docs/REPRODUCING.md`](docs/REPRODUCING.md) |

The analysis is complete. The models were frozen before they were scored on the test years, in one frozen evaluation replayed once for determinism.

## What this project does

- **Ranks finishers by their risk of a late-race collapse, using information recorded up to 20 km, evaluated retrospectively on finishers** (split paces, level, sex, age band, start temperature, how the field is drifting), with an optional history-aware model for returning runners.
- **Defines "the wall" in several complementary ways:** the established pace-based definition (Smyth, 2021), a continuous severity score, and a field-normalised definition that compares each runner with peers who had similar 20 km split times in the same race edition — separating abrupt collapse from progressive fade.
- **States the finisher condition explicitly:** the release has almost no non-finishers (22 core rows with a 20 km split, no starter counts), so predicted risk is the risk of a late collapse among runners who finish (D22).
- **Evaluates honestly:** splits by edition and by year, never by row; calibration reported overall and by race; leakage controls on every input.

## Data

Pace Notes public release `pace-notes-marathon-half-20261113-1113` by Andrew Kam — [Figshare DOI 10.6084/m9.figshare.34858428.v3](https://doi.org/10.6084/m9.figshare.34858428.v3) — licensed **CC BY 4.0**.

The raw data is **not** included in this repository. Download the release yourself and point the code to it (see [`docs/REPRODUCING.md`](docs/REPRODUCING.md)). The cleaning rules come, unchanged, from an earlier pipeline by the same author (`src/wall/p01/`).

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
│   └── p01_rules.yaml         # cleaning rules of the earlier pipeline (copied unchanged)
├── src/wall/
│   ├── config.py              # loads config/*.yaml
│   ├── p01/                   # cleaning code of the earlier pipeline (copied, logic unchanged)
│   ├── data.py                # loading and cleaning
│   ├── segments.py            # segment paces, field-normalised paces
│   ├── labels.py              # all wall definitions
│   ├── features.py            # feature registry with available_at_km
│   ├── splits.py              # edition-level splits
│   ├── baselines.py           # baselines B0, B1, B2
│   ├── ladder.py              # logistic regression (M1) and LightGBM (M2, M3)
│   ├── models.py              # feasibility smoke-test models only (F13, F14)
│   ├── evaluate.py            # PR-AUC, calibration, bootstrap by edition
│   ├── test_eval.py           # test-evaluation helpers, incl. SHAP and coefficients
│   └── ...                    # run chains, test guard, reports, privacy checks
├── scripts/                   # notebook builders, figure export
├── tests/                     # incl. test_no_leakage.py
├── notebooks/                 # numbered, thin; logic lives in src/
├── models/                    # manifests only (SHA-256 of the frozen models); no model file
├── docs/
│   ├── guide/                 # guided tour for non-specialists (PDF and Word)
│   ├── REPRODUCING.md         # full reproduction from a clean clone
│   └── MAINTAINING.md         # checks before publishing, commit hook
├── research/
│   ├── analysis_plan_v1.md    # analysis plan, frozen before any performance was measured on the real labels
│   ├── feasibility/           # feasibility notes and report
│   ├── modelling/             # validation, test, robustness and post-hoc reports
│   └── review/                # AI-assisted reviews and responses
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

To read and test the code (Python 3.12 or later):

```bash
git clone https://github.com/suzannegtx/predict-marathon-wall.git && cd predict-marathon-wall
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
pytest          # tests that need the data are skipped
```

`requirements.txt` lists minimum versions. To reproduce the exact environment used for the analysis
(Python 3.13.7), install from the lock file instead:

```bash
pip install -r requirements.lock.txt && pip install -e .
```

## Full reproduction from a clean clone

The aggregated tables, reports and notebooks are in the repository. Reproducing them from the raw release (data files and their SHA-256, commands in order, run times, comparison with the published results) is described step by step in [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

## Before publishing

Checks to run before any figure, notebook or text leaves the repository (privacy, figures, wording, citation), and the commit hook: [`docs/MAINTAINING.md`](docs/MAINTAINING.md).

## Continuous integration

GitHub Actions (`.github/workflows/tests.yml`) installs `requirements.lock.txt` and runs `pytest` on every push
and pull request, on Ubuntu and Windows with Python 3.12 and 3.13. The data is never in the repository, so tests that read the local release or local
intermediate files are marked `@pytest.mark.needs_data` and skipped automatically when `config/paths.yaml` or
`data/` is missing (`tests/conftest.py`); every other test runs.

## Leakage policy (short version)

A feature is allowed only if it refers to the runner's race up to 20 km or to information known before the start. Every feature declares `available_at_km`; `tests/test_no_leakage.py` fails if any feature exceeds 20. Two field-context features use the whole field's 20 km splits, so the analysis is retrospective (see above). M1 preprocessing (splines, scaling, imputation, encoding) is fitted inside the training folds; Platt recalibration of M2 is fitted on the validation years 2021–2022. History features were built once before the tuning folds and the LightGBM category vocabulary comes from all training editions (limits recorded after the first AI-assisted review). The feasibility phase read test rows for data checks, labels and counts (D27); model scores on test rows were computed only after each freeze, in one frozen evaluation replayed once for determinism.

## References

- Smyth, B. (2021). How recreational marathon runners hit the wall. *PLOS ONE* 16(5): e0251513. https://doi.org/10.1371/journal.pone.0251513
- Johansson, M., Atterfors, J., & Lamm, J. (2023). Pacing patterns of half-marathon runners. *IJCSS* 22(1): 124–138. https://doi.org/10.2478/ijcss-2023-0014

See the protocol for the full list.

## Authorship and use of AI tools

This project was conceived, designed and directed by Suzanne Guilteaux. AI tools were used extensively to implement and review it.

- **Design and decisions — Suzanne Guilteaux.** Research questions and scope; the research protocol and the analysis plan, frozen (git tag) before any predictive performance was measured on the real labels; the decisions recorded in the log (`research_protocol.md`, §0), most of which she originated and all of which she approved before they were applied; the decisions taken in response to both reviews (`research/review/response_to_review.md`).
- **Implementation — Claude Code (Anthropic), under her direction.** Code (`src/`, `scripts/`, `tests/`), computations, and drafts of the reports, notebooks, Data Card and Model Card. Work proceeded in sessions with checkpoints at which she reviewed the results and approved the next step. She reviewed the checkpoint outputs and most of the reports; she did not review all of the code line by line. Code correctness is checked by the test suite and by the reviews below. The session instructions are not published; they are available on request.
- **Reviews and audit.** The two reviews in `research/review/` were written by separate Claude Code sessions that had not built the project, not by human reviewers. A pre-publication audit (privacy, personal information, consistency) was carried out with Codex (OpenAI). Every commit carries a `Co-Authored-By: Claude` line.

## Repository history

The history of this repository was cleaned before publication: personal information and working files were removed, and the small-count masking of D38 was applied to every earlier version of the files concerned (D39 in `research_protocol.md`, with the table of commit identifiers before and after). The original history, with its freeze tags pushed at their original dates, is kept and available on request.

## Citation and licence

Two licences, by path:

| What | Licence | File |
|------|---------|------|
| Code: `src/`, `scripts/`, `tests/` and the code cells of `notebooks/` | MIT, Copyright (c) 2026 Suzanne Guilteaux | [`LICENSE`](LICENSE) |
| Everything else: the guided tour and other documents (`docs/`), reports and notes (`research/`, `research_protocol.md`), Data Card, Model Card, README, tables (`outputs/tables/`, `outputs/run_metadata/`), figures, text of the notebooks | CC BY 4.0, Suzanne Guilteaux | [`LICENSE-CC-BY-4.0`](LICENSE-CC-BY-4.0) |

The tables and figures are derived from the Pace Notes release (A. Kam, CC BY 4.0, DOI
10.6084/m9.figshare.34858428.v3): when reusing them, credit both this project and the Pace Notes release.
`src/wall/p01/` comes from an earlier pipeline by the same author, published here under MIT
([`NOTICE`](NOTICE)). How to cite this project: [`CITATION.cff`](CITATION.cff).
