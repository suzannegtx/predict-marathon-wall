# Can we predict hitting the marathon wall?

[![tests](https://github.com/suzannegtx/predict-marathon-wall/actions/workflows/tests.yml/badge.svg)](https://github.com/suzannegtx/predict-marathon-wall/actions/workflows/tests.yml)

**Beyond the Numbers — Project 06**

At the 20 km mark of a marathon, can we estimate — with calibrated probabilities — which runners will suffer a severe pace collapse after 30 km? And do those predictions hold on races and years the model has never seen?

> **Status:** analysis plan frozen ([`research/analysis_plan_v1.md`](research/analysis_plan_v1.md)); models frozen and evaluated once on the test years ([`research/modelling/test_report.md`](research/modelling/test_report.md)); robustness and subgroup analyses done ([`research/modelling/robustness_report.md`](research/modelling/robustness_report.md)); results notebook [`notebooks/02_results.ipynb`](notebooks/02_results.ipynb). What the models are for, and not for: **[`MODEL_CARD.md`](MODEL_CARD.md)**. Data: see [`DATA_CARD.md`](DATA_CARD.md).

---

## What this project does

- **Predicts late-race collapse from race-day information at 20 km** (split paces, level, sex, age band, start temperature, how the field is drifting), with an optional history-aware model for returning runners.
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
| 4 | Evaluation on held-out editions, calibration, robustness | Test set used once per frozen model |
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

## Regenerating the notebooks

Notebooks 01 and 02 are built from scripts and only read aggregated tables of `outputs/tables/`, so they run in
seconds. From the repository root, with the package installed:

```bash
python scripts/build_notebook_01.py --execute    # notebooks/01_validation.ipynb
python scripts/build_notebook_02.py --execute    # notebooks/02_results.ipynb
```

Without `--execute` the scripts write the cells only. With it, they run the notebook in place and check the saved
outputs for row-level content (`wall.nb.check_notebook`); the script exits with an error if anything is found.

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

A feature is allowed only if it was knowable at 20 km or before the start. Every feature declares `available_at_km`; `tests/test_no_leakage.py` fails if any feature exceeds 20. Preprocessing and calibration are fitted inside training folds; test editions are evaluated once.

## References

- Smyth, B. (2021). How recreational marathon runners hit the wall. *PLOS ONE* 16(5): e0251513. https://doi.org/10.1371/journal.pone.0251513
- Johansson, M., Atterfors, J., & Lamm, J. (2023). Pacing patterns of half-marathon runners. *IJCSS* 22(1): 124–138. https://doi.org/10.2478/ijcss-2023-0014

See the protocol for the full list.

## Citation and licence

Please cite the Pace Notes release when reusing results. Code licence: TBD.
