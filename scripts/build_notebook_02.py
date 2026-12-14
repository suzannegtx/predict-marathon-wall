"""Builds notebooks/02_results.ipynb from the cells below.

Usage (from the repository root, with the package installed):
    python scripts/build_notebook_02.py              # write the cells only
    python scripts/build_notebook_02.py --execute    # write, run in place, then check the saved outputs

The notebook only reads aggregated tables of outputs/tables/; execution takes a few seconds.
"""
import sys
from pathlib import Path

import nbformat as nbf

from wall.nb import write_notebook

root = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip("\n")))


md(r"""
# Can we predict hitting the marathon wall? — 02. Results on the test years

*Beyond the Numbers — Project 06*

**The question.** Using information recorded up to 20 km, evaluated retrospectively on finishers, can we rank
marathon runners by their risk of a severe late slowdown ("hitting the wall")? Notebook `00_feasibility`
checked the data and the definitions; notebook `01_validation` trained the models and checked them on
2021–2022. This notebook gives the **final answer**: the frozen models are judged on races they have never seen,
in one frozen evaluation replayed once for determinism.

**A retrospective analysis, not a live one.** The scores are computed after the race, for runners who finished
with a complete record of 5 km splits — a population known only after the race — so no result here is a live
prediction at the 20 km crossing. Two inputs of the main models (the runner's speed rank within the race and the
median drift of the whole field) also use the 20 km splits of the whole field. The robustness model R3 and the
check D37b, which drop these two inputs, only show that the conclusions do not depend on them (section 8).

**The data.** Results with 5 km split times from the Pace Notes public release (A. Kam, licence CC BY 4.0,
DOI [10.6084/m9.figshare.34858428.v3](https://doi.org/10.6084/m9.figshare.34858428.v3)). The **test years** are
2023–2026: 25 editions of eight large city marathons, **784,267 race results** (New York 2026 is left out because its
start temperature is missing). We also check the models on **18 editions of 11 other races** (315,356 race results).

**What you will see.**
1. The test set, and the rules of this single evaluation.
2. Two different questions: *ranking* runners and predicting the right *level* of risk.
3. The four pre-registered tests and their verdicts.
4. What the gain means in plain words: how many walls the "top 10 % at risk" contain.
5. The level of risk: calibration, and what happens on days hotter than any training race.
6. Other results: exploratory analyses of the plan (flexible model, other races, decision curves), without
   correction for multiplicity.
7. What the models rely on — and why that must be read with care.
8. Robustness (pre-specified variations) and subgroups (added after the results, descriptive).
9. Limits, conclusion and glossary.

**How to read it.** Each section starts with what we do and why. Each table or figure is followed by a box
*"What this shows"*: what the result means, and what it does not allow us to conclude. Technical terms are defined
at first use and collected in a glossary at the end.

**Ground rules.** Every model was frozen (git tag `p06-models-frozen`, file fingerprints in a manifest) before
any model score or performance was computed on the test years, and the test set was scored in **one frozen
evaluation, replayed once for determinism** with identical results. The feasibility phase did read test rows, as
planned (D27): to check data quality, build the labels and count walls per race; no model was fitted or scored on them. The study is **predictive, not causal**: a high risk for some runners does not show that
running differently would change the outcome, and nothing here is training or pacing advice. Only aggregates are
shown: no individual runner, groups of fewer than 10 runners hidden. The notebook only reads tables already
computed (`outputs/tables/test_*.csv` and `rob_*.csv`), so it runs in seconds.
""")

md(r"""
## Setup

We load the plotting library and `table()` from `src/wall/nb.py`, which reads one aggregated table of
`outputs/tables/`. Each model keeps the colour it had in notebook 01: grey for the baseline, blue for the
logistic regression, orange for LightGBM.
""")
code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from wall.nb import table                      # reads one aggregated CSV of outputs/tables/
from wall.test_report import heat_replication, decision_summary   # small summaries of the test tables

BLUE, ORANGE, AQUA, GREY, INK, RED = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#c0392b"
COLOR = {"B0": INK, "B1": GREY, "B2": AQUA, "M1": BLUE, "M2": ORANGE, "M1-H": BLUE, "M2-H": ORANGE}
NAME = {"B0": "B0 average rate", "B1": "B1 profile baseline", "B2": "B2 drift alone", "M1": "M1 logistic",
        "M2": "M2 LightGBM", "M1-H": "M1-H logistic + history", "M2-H": "M2-H LightGBM + history"}
LABEL_NAME = {"wall_smyth30": "wall_smyth30 (Smyth wall after 30 km)",
              "wall_v2": "wall_v2 (abrupt late slowdown relative to peers)"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "font.size": 10})
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
""")

# ------------------------------------------------------------------ 1. test set
md(r"""
## 1. The test set and the rules of a single evaluation

**Why a single evaluation?** If we could look at the test results, adjust a model and look again, the final
numbers would be flattered by our own choices, like a student who sees the exam before revising. So the analysis
plan was frozen first (which tests, which metrics, which thresholds), then the models were frozen, and only then
was the test set opened, once. Any decision taken after seeing the results is labelled as such (here: D33,
section 4).

**Two labels.** We predict two definitions of the wall, fixed before any model was trained:
- **`wall_smyth30`**: at least one 5 km segment after 30 km run at least 25 % slower than the runner's own
  5–20 km pace (the definition of Smyth, 2021). It is common: about one finisher in four.
- **`wall_v2`**: a sudden, sustained slowdown starting between 25 and 40 km, at least 25 % worse than runners of
  similar speed in the same race. It is rare: about one finisher in 25.

**Two populations.** *All runners*, and *runners with history*: those with at least one earlier marathon linked
to them in the data, for whom the models "with history" (M1-H, M2-H) can use their past races.

**What we expect.** If the training years are a good guide, about 25 % of test runners meet `wall_smyth30` and
about 4 % meet `wall_v2`.
""")
md("We read the counts from the test metrics table (the rows of B0, the 'no information' model, carry them).")
code(r"""
m = table("test_metrics")
counts = m[(m.model == "B0")][["label", "population", "n", "positives", "prevalence"]].rename(columns={
    "label": "Label", "population": "Runners", "n": "Runners (n)", "positives": "Walls", "prevalence": "Prevalence"})
counts["Runners"] = counts["Runners"].map({"all": "all test runners", "history": "with an earlier linked marathon"})
counts
""")
md(r"""
> **What this shows.** 24.7 % of the 784,267 test race results hit the Smyth wall and 4.0 % the stricter `wall_v2`.
> The Smyth rate is **lower than in the training years (31.4 %) and in validation (31.8 %)**; the `wall_v2` rate is
> the same as before (3.9–4.0 %). One test race result in three (261,100) has an earlier marathon of the same person in the data. These
> are finishers only: runners who collapsed and dropped out are not in the data, so these rates are not the
> rate of the wall among starters.
""")

# ------------------------------------------------------------------ 2. ranking vs level
md(r"""
## 2. Two different questions: ranking runners, and the level of risk

A risk model can be right in two different ways, and the rest of the notebook keeps them apart.

1. **Ranking: who is more at risk than whom?** If we sort the evaluated finishers by their score (computed from
   information recorded up to 20 km), do those who
   later hit the wall sit near the top? This is measured by:
   - **PR-AUC** (area under the precision–recall curve, computed as *average precision*): roughly, the average
     share of true walls among the runners flagged as you go down the risk list. A model with no information
     scores the **prevalence** (share of runners who hit the wall): 0.247 for `wall_smyth30`, 0.040 for
     `wall_v2`. Higher is better; the gap above the prevalence is what the model adds.
   - **ROC-AUC**: the probability that a random runner who hit the wall gets a higher predicted risk than a random
     runner who did not. 0.5 = coin toss, 1 = perfect.
2. **Level: is a "30 % risk" really 30 %?** Among runners given about 30 %, do about 30 % hit the wall? This is
   **calibration**, summarised by **O/E** (observed walls divided by expected walls, the sum of predicted
   risks): **O/E = 1** is the right level, **O/E < 1** means fewer walls than predicted (the model
   *over*-estimates the risk), **O/E > 1** means more walls than predicted (it *under*-estimates).

An analogy: a weather forecaster can be excellent at saying which days are rainier than others (ranking) while
announcing 60 % rain on days when it rains 40 % of the time (level). The pre-registered tests below are about
ranking; calibration is reported alongside.
""")

# ------------------------------------------------------------------ 3. confirmatory
md(r"""
## 3. The four pre-registered tests

**What we test.** Two questions were written down before the models existed, each for both labels:
- **H1 — does the information recorded up to 20 km help?** Does **M1** (a *logistic regression*: a model that adds
  up the effects of the variables on the log-odds of a wall), which uses the 0–20 km splits, the start temperature,
  the race and how the whole field is running, rank runners better than **B1**, a lookup table of the wall rate by
  sex, age band and speed tenth at 20 km (the tenth is computed within the edition)? H1 compares two complete
  models: it measures the gain of all this information together, not of one variable.
- **H2 — do history features help?** Among runners with an earlier marathon, does **M1-H** (M1 plus history
  features: earlier finishes and earlier walls, fitted and tuned on runners with history) rank better than M1?

**How.** For each test, the difference in PR-AUC (Δ) between the two models. Its uncertainty comes from a
**cluster bootstrap**: 2,000 times, we draw 25 editions at random with replacement and recompute both models on
the same draw; the middle 95 % of the 2,000 differences is the **95 % confidence interval** (CI). The p-value is
twice the share of draws where the difference is zero or negative. Four tests run together raise the chance of a
false alarm, so the p-values are corrected by the **Holm** method. A test is *supported* when the corrected
p-value is below 0.05 and Δ is positive. When no draw is on the wrong side, the table says "0 of 2,000": the
p-value is then below what 2,000 draws can resolve, not a precise number.

**What we expect.** If the splits carry information, H1 should show a clear gain; history is a smaller piece of
information, so H2 should show a smaller gain, if any.
""")
md("We read the confirmatory table written by `wall.evaluate_test` and keep the columns of the verdict.")
code(r"""
conf = table("test_confirmatory")
v = conf.assign(**{
    "Comparison": conf.model + " vs " + conf.reference,
    "95 % CI": [f"[{a:.3f}, {b:.3f}]" for a, b in zip(conf.delta_pr_ci_low, conf.delta_pr_ci_high)],
    "Holm p": ["0 of 2,000 resamples gave Δ ≤ 0" if p == 0 else f"{p:.3f}" for p in conf.p_holm],
    "Verdict": np.where(conf.supported, "supported", "not supported")})
v[["test", "label", "population", "Comparison", "prevalence", "pr_model", "pr_reference", "delta_pr", "95 % CI",
   "Holm p", "Verdict"]].rename(columns={"test": "Test", "label": "Label", "population": "Runners",
   "prevalence": "Prevalence", "pr_model": "PR-AUC model", "pr_reference": "PR-AUC reference", "delta_pr": "Δ PR-AUC"})
""")
md("We draw each difference with its 95 % interval; 0 (no gain) is the vertical line.")
code(r"""
fig, ax = plt.subplots(figsize=(8.5, 3.2))
ypos = np.arange(len(conf))[::-1]
for y, r in zip(ypos, conf.itertuples()):
    ax.plot([r.delta_pr_ci_low, r.delta_pr_ci_high], [y, y], color=BLUE, lw=2)
    ax.plot(r.delta_pr, y, "o", color=BLUE, ms=7)
    ax.annotate(f"+{r.delta_pr:.3f}", (r.delta_pr_ci_high, y), xytext=(6, -3), textcoords="offset points", fontsize=9)
ax.axvline(0, color=INK, lw=1)
ax.set_yticks(ypos, [f"{r.test}: {r.model} vs {r.reference}, {r.label}" for r in conf.itertuples()])
ax.set_xlabel("Δ PR-AUC (model minus reference), 95 % bootstrap interval")
ax.set_xlim(-0.02, 0.2)
ax.set_title("Pre-specified tests on the test years 2023–2026\n(frozen analysis plan, git tag; all four supported after Holm correction)",
             fontsize=11, loc="left")
fig.tight_layout()
""")
md(r"""
> **What this shows.** **All four tests are supported.** A model using information recorded up to 20 km (splits,
> conditions, field) ranks runners better than the profile lookup by a wide margin: PR-AUC 0.470 vs 0.351 for
> `wall_smyth30` (Δ +0.119, 95 % CI 0.076 to 0.175) and 0.110 vs 0.065 for `wall_v2` (Δ +0.045, 0.037 to 0.053).
> Adding history features improves ranking by +0.028 (0.018 to 0.043) and +0.024 (0.020 to 0.029) among runners
> with an earlier marathon. For each of the four, 0 of 2,000 resamples gave a non-positive difference. These
> compare complete pipelines; the post-hoc checks of section 8.5 (D37) compare a model using only the runner's own
> splits, sex and age, and check H2 without the field-context inputs. Measured against chance, M1's PR-AUC is **1.9 times** the prevalence for
> `wall_smyth30` and **2.75 times** for `wall_v2`: useful, far from certain. These tests are about *ranking*;
> they say nothing about the level of risk (section 5), and they do not show *why* some runners hit the wall.
""")

# ------------------------------------------------------------------ 4. effect sizes
md(r"""
## 4. The gain in plain words: what the "top 10 % at risk" contain

A difference in PR-AUC is hard to picture. A simpler question: **if we rank the evaluated finishers by score and
flag the top 10 %, what share of all the walls do they contain?** By chance, 10 %.

We show two versions, and keep them apart:
- **Pre-specified (frozen thresholds).** The plan fixed, on the validation years, the risk threshold above which
  10 % of validation runners were flagged, and applies it unchanged to the test years. This is how a threshold
  would be used in practice, set in advance.
- **D33 (decided after seeing the results).** On the test years the frozen thresholds no longer flag 10 % of
  runners for `wall_smyth30` (because the wall is rarer in 2023–2026), so the comparison between models is not
  between groups of the same size. D33 therefore also flags exactly the 10 % of *test* runners with the highest
  score of each model. It is descriptive, with the same bootstrap intervals, and openly labelled as a choice made
  after seeing the results.
""")
md("We read the pre-specified captures from the test metrics table (rows with a frozen threshold).")
code(r"""
fz = m[m.flagged_share.notna() & m.model.isin(["B1", "M1", "M1-H"]) & (m.model != "B2")]
fz = fz[((fz.population == "all") & (fz.model != "M1-H")) | ((fz.population == "history") & fz.model.isin(["M1", "M1-H"]))]
fz[["label", "population", "model", "flagged_share", "walls_captured", "precision_flagged"]].rename(columns={
    "label": "Label", "population": "Runners", "model": "Model", "flagged_share": "Share of runners flagged",
    "walls_captured": "Share of walls among them", "precision_flagged": "Share of flagged who hit the wall"})
""")
md(r"""
> **What this shows.** With thresholds set in advance, **for `wall_v2` the 9.3 % of runners flagged by M1 contain
> 30.0 % of the walls**, against 21.0 % for the 12.2 % flagged by the profile baseline B1; with history, 8.7 %
> flagged contain 32.1 % (29.1 % without). For `wall_smyth30` the frozen thresholds are too high for the test
> years: M1 flags only **2.6 %** of runners. They contain 6.5 % of the walls, and 62 % of them do hit the wall
> (against 25 % of all runners), while B1 flags 12.2 % (19.7 % of the walls, 40 % hit rate). A threshold fixed
> on years with more walls flags fewer runners when walls become rarer: a practical lesson for anyone using a
> fixed cut-off. Because the groups differ in size, this table cannot say which model captures more walls for
> the same effort; the next one can.
""")
md("We read the D33 table (same-size top 10 %) and draw the share of walls captured with its 95 % interval.")
code(r"""
d33 = table("test_d33_top10_capture")
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
for ax, lab in zip(axes, ["wall_smyth30", "wall_v2"]):
    d = d33[d33.label == lab].reset_index(drop=True)
    names = list(d.model)                         # population shown by the headers above the bars
    x = np.arange(len(d))
    for xi, r in zip(x, d.itertuples()):         # lighter bars = runners with history
        ax.bar(xi, 100 * r.walls_captured, color=COLOR[r.model], width=0.7, edgecolor="white", linewidth=2,
               alpha=0.6 if r.population == "history" else 1.0)
    ax.errorbar(x, 100 * d.walls_captured, yerr=[100 * (d.walls_captured - d.ci_low), 100 * (d.ci_high - d.walls_captured)],
                fmt="none", ecolor=INK, capsize=3, lw=1)
    ax.axhline(10, color=RED, lw=1, ls="--")
    ax.text(len(d) - 0.5, 10.6, "chance (10 %)", color=RED, ha="right", fontsize=8)
    ax.axvline(3.5, color=GREY, lw=0.8)
    ax.text(1.5, 41, "all runners", ha="center", fontsize=8.5); ax.text(6.5, 41, "runners with history", ha="center", fontsize=8.5)
    ax.set_xticks(x, names, fontsize=7.5)
    ax.set_ylim(0, 44)
    ax.set_ylabel("Share of all walls in the top 10 % (%)")
    ax.set_title(LABEL_NAME[lab], fontsize=10)
fig.suptitle("Walls captured by the 10 % of test finishers with the highest predicted risk (D33, post-hoc; 95 % bootstrap intervals)",
             fontsize=10.5)
fig.tight_layout()
""")
md("We read the D33 differences for the four pre-registered comparisons.")
code(r"""
d33c = table("test_d33_comparisons")
c = d33c[d33c.family == "confirmatory"]
pd.DataFrame({"Test": c.test, "Label": c.label, "Comparison": c.model + " vs " + c.reference,
              "Walls in top 10 %, model": c.captured_model, "Walls in top 10 %, reference": c.captured_reference,
              "Difference (points)": 100 * c.delta,
              "95 % CI (points)": [f"[{100 * a:.1f}, {100 * b:.1f}]" for a, b in zip(c.ci_low, c.ci_high)]})
""")
md(r"""
> **What this shows.** In plain words: **the 10 % of test runners judged most at risk by M1 contain 23 % of the
> Smyth walls and 32 % of the `wall_v2` collapses**, where chance would give 10 %. The profile baseline B1 reaches
> 16 % and 17 %: at equal effort, M1 adds **+6.7 points** for `wall_smyth30` (95 % CI 3.7 to 10.3)
> and **+14.7 points** for `wall_v2` (12.4 to 16.8). With history, the top 10 % contain 25 % and 35 % of the
> walls (+1.3 and +4.8 points over M1). The flexible LightGBM models do a little better still (24–27 % and
> 31–36 %). Drift alone at 20 km (B2) captures 20 % and 14 %. This D33 analysis was chosen after seeing the
> results; it is descriptive and does not replace the pre-registered tests (the frozen-threshold captures above
> remain the pre-specified result). Even the best model leaves 64 % to 77 % of the walls outside its top 10 %:
> at this flagging budget, most walls are not among the top-ranked finishers.
""")

# ------------------------------------------------------------------ 5. calibration + heat
md(r"""
## 5. The level of risk: calibration, and days hotter than any training race

**What we look at.** For each model, runners are sorted by predicted risk and cut into ten equal groups; for
each group we compare the average predicted risk with the share who actually hit the wall. On the diagonal, the
level is right. M2 (LightGBM, a model made of many small decision trees, each correcting the previous ones) was
corrected after training by **Platt scaling**, a monotone adjustment of its risks fitted on the validation years;
M1 is not corrected (as planned).

**What we expect.** The Smyth wall is rarer in the test years than in the years the models learnt from, so the
models may over-estimate it (points below the diagonal, O/E < 1).
""")
md("We read the binned calibration table and draw M1 and M2 after Platt for both labels.")
code(r"""
cb = table("test_calibration_bins")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, lab in zip(axes, ["wall_smyth30", "wall_v2"]):
    for mod, stage in (("M1", "raw"), ("M2", "platt")):
        d = cb[(cb.model == mod) & (cb.label == lab) & (cb.population == "all") & (cb.stage == stage)]
        ax.plot(100 * d.mean_predicted, 100 * d.observed_rate, "o-", color=COLOR[mod], ms=5, lw=1.5,
                label=NAME[mod] + (" (after Platt)" if stage == "platt" else ""))
    hi = 100 * cb[(cb.label == lab) & cb.model.isin(["M1", "M2"])][["mean_predicted", "observed_rate"]].max().max() * 1.05
    ax.plot([0, hi], [0, hi], color=GREY, lw=1, ls="--", label="perfect level")
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.set_xlabel("Predicted risk, mean of the group (%)"); ax.set_ylabel("Observed share hitting the wall (%)")
    ax.set_title(LABEL_NAME[lab], fontsize=10); ax.legend(fontsize=8)
fig.suptitle("Calibration on the test years 2023–2026 (each point: one tenth of the 784,267 race results)", fontsize=11)
fig.tight_layout()
""")
md("We list the calibration summaries of the main models on all test runners.")
code(r"""
cal = m[(m.population == "all") & m.model.isin(["B1", "M1", "M2"]) & m.stage.isin(["raw", "platt"])]
cal = cal[~((cal.model == "M2") & (cal.stage == "raw"))]
cal[["label", "model", "stage", "prevalence", "observed_expected", "calibration_slope", "calibration_intercept"]].rename(
    columns={"label": "Label", "model": "Model", "stage": "Stage", "prevalence": "Prevalence", "observed_expected": "O/E",
             "calibration_slope": "Calibration slope", "calibration_intercept": "Calibration intercept"})
""")
md(r"""
> **What this shows.** For `wall_v2` the level is right: M2 after Platt has O/E 1.04 and a calibration slope of
> 1.02 (ideal: 1 and 1). For `wall_smyth30` the models **over-estimate** the risk: O/E 0.92 for M1 and 0.91 for
> M2 after Platt, i.e. about 8–9 % fewer walls than predicted, in line with the lower Smyth rate of the test
> years. The excess sits in different places: for M1, in the highest-risk tenth (predicted 69 %, observed 57 %),
> the other groups being close to the diagonal; for M2 after Platt, across the low and middle groups (for example
> predicted 12 %, observed 8 %). So the same models can rank runners well (section 3) and still announce a risk level that is too high:
> ranking and level are different qualities. For the peer-relative label `wall_v2`, M2 after Platt kept the right
> overall level on the 25 test editions; for the absolute Smyth label, the same model did not.
""")

md(r"""
### 5.1 Hotter than any training race

The training races started between 0 °C and 19.1 °C. One test edition is warmer: **Berlin 2025, 19.8 °C**. Two
external editions are much warmer: Singapore 2025 (23.5 °C) and Stockholm 2024 (25.6 °C). Models can only learn
from conditions they have seen; decision trees in particular cannot extend a trend beyond the last value they
saw. We plot O/E per test edition against the start temperature (Spearman's ρ measures whether O/E rises or
falls with temperature, from −1 to 1).
""")
md("We read the O/E of each test edition (written by `wall.evaluate_test`, H4a) and draw M2 after Platt.")
code(r"""
h4 = table("test_h4a_editions")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, lab in zip(axes, ["wall_smyth30", "wall_v2"]):
    d = h4[(h4.model == "M2 (Platt)") & (h4.label == lab)]
    inside = d[~d.outside_training_range]; out = d[d.outside_training_range]
    ax.scatter(inside.temp_c, inside.observed_expected, color=ORANGE, s=28, label="test edition")
    ax.scatter(out.temp_c, out.observed_expected, color=RED, s=50, marker="D", label="Berlin 2025 (outside training range)")
    ax.axhline(1, color=GREY, lw=1, ls="--"); ax.axvline(19.1, color=GREY, lw=0.8, ls=":")
    ax.text(18.9, 2.2, "warmest\ntraining\nstart", ha="right", va="top", fontsize=7.5, color="#666666")
    ax.set_yscale("log"); ax.set_ylim(0.4, 2.4)
    ax.set_yticks([0.5, 0.7, 1, 1.4, 2], ["0.5", "0.7", "1", "1.4", "2"]); ax.set_yticks([], minor=True)
    ax.set_xlabel("Start temperature (°C)"); ax.set_title(LABEL_NAME[lab], fontsize=10)
axes[0].set_ylabel("Observed / expected walls (log scale; < 1 = risk over-estimated)")
axes[0].legend(fontsize=8, loc="lower left")
fig.suptitle("Level of risk per test edition vs start temperature — M2 after Platt, 25 editions", fontsize=11)
fig.tight_layout()
""")
md("We list Spearman's ρ between temperature and O/E per model, with and without Berlin 2025.")
code(r"""
rho = table("test_h4a_spearman")
rho.pivot_table(index=["label", "model"], columns="editions", values="spearman_rho", sort=False)
""")
md(r"""
> **What this shows.** The correlation between O/E and start temperature is smaller for the models than for the
> average-rate model B0, which ignores conditions (ρ = 0.49 for `wall_smyth30` and 0.59 for `wall_v2`, 25
> editions). On the 24 editions inside the training range it is 0.13 (`wall_smyth30`) and 0.18 (`wall_v2`) for M1,
> 0.29 and 0.24 for M2 after Platt, and 0.40 for M2-H after Platt on `wall_smyth30`: smaller than B0, but not zero,
> and 24 editions cannot show that it is zero. **Beyond the range, the level fails for the Smyth wall**: on
> Berlin 2025, M1 and M2 after Platt predict about **twice too many** Smyth walls (O/E 0.45 and 0.53), and 30–40 %
> too many `wall_v2` (O/E 0.78 and 0.71). On the two hot external editions, O/E is 0.46–0.62 for `wall_smyth30`,
> while `wall_v2` ranges from 0.67 to 1.12 (Singapore 2025 with M2: 1.12). One edition per case is far too little to
> say why; the safe reading is that **the models should not be used to quote risk levels on days warmer than the
> training races**. Whether runners adapt their pace on very hot days cannot be told from these data.
""")
md(r"""
### 5.2 A check on the labels: is `wall_v2` as heat-related as the Smyth wall?

The plan also re-runs, on the test editions, checks of what the labels measure (H7). One of them asks whether
editions with a warmer start have more walls. On the training editions, the absolute labels were clearly
heat-related while the peer-relative `wall_v2` was not. We put both periods side by side (`heat_replication`
from `src/wall/test_report.py`).
""")
code(r"""
heat_replication(table("test_h7_v3_heat_edition_rho"), table("f6_v3_heat_edition_rho_train"))
""")
md(r"""
> **What this shows.** The absolute labels behave as before (ρ 0.41–0.49 on test, 0.43–0.45 in training). The
> peer-relative labels do not: **`wall_v2` has ρ = 0.58 on the 25 test editions, against 0.12 on the 78 training
> editions** (`wall_rel` 0.50 vs 0.16). This is a **non-replication** of the training pattern: the idea that
> comparing runners with their peers removes most of the heat association is not confirmed on the test years.
> Dividing by the peer median removes, by construction, a slowdown shared by all peers in the same proportion; a
> hot day may instead widen the differences between peers. A difference in significance between two periods does
> not by itself establish a difference between the correlations; with 25 editions, this is reported as a
> non-replication, not as a new finding.
""")
md(r"""
**Is the correlation carried by one or two hot editions?** (D34, decided after seeing the results, descriptive.)
We plot the wall rate of each test edition against its start temperature, then recompute ρ leaving out each
edition in turn (*leave-one-out*): if a single edition carried the correlation, removing it would make ρ drop.
""")
md("We read the per-edition rates (written by `wall.evaluate_d34`) and draw them for the two peer-relative labels and the Smyth wall.")
code(r"""
ed = table("test_d34_heat_editions")
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
for ax, lab, col in zip(axes, ["wall_v2", "wall_rel", "wall_smyth30"], [ORANGE, AQUA, BLUE]):
    inside, out = ed[~ed.outside_training_range], ed[ed.outside_training_range]
    ax.scatter(inside.temp_c, 100 * inside[lab], color=col, s=26)
    ax.scatter(out.temp_c, 100 * out[lab], color=RED, s=46, marker="D", label="Berlin 2025")
    ax.set_xlabel("Start temperature (°C)"); ax.set_title(lab, fontsize=10)
    ax.set_ylim(0, 100 * ed[lab].max() * 1.15)
axes[0].set_ylabel("Share of finishers hitting the wall (%)"); axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Wall rate per test edition vs start temperature (25 editions; D34, post-hoc)", fontsize=11)
fig.tight_layout()
""")
md("We summarise the leave-one-out correlations: all editions, without Berlin 2025, and the lowest and highest ρ.")
code(r"""
loo = table("test_d34_heat_loo")
rows = []
for lab, g in loo.groupby("label", sort=False):
    one = g[g.left_out != "none"]
    rows.append({"Label": lab, "ρ, all 25 editions": g.spearman_rho.iloc[0],
                 "ρ without Berlin 2025": one.loc[one.left_out == "Berlin 2025", "spearman_rho"].iloc[0],
                 "lowest ρ (edition left out)": f"{one.spearman_rho.min():.2f} ({one.loc[one.spearman_rho.idxmin(), 'left_out']})",
                 "highest ρ (edition left out)": f"{one.spearman_rho.max():.2f} ({one.loc[one.spearman_rho.idxmax(), 'left_out']})"})
pd.DataFrame(rows)
""")
md(r"""
> **What this shows.** No single edition carries the correlation. Berlin 2025, the hottest, sits in the middle of
> the cloud: leaving it out *raises* ρ for `wall_v2` from 0.58 to 0.61. Leaving out any one edition keeps ρ between
> 0.55 and 0.62 for `wall_v2`, and between 0.46 and 0.58 for `wall_rel`. The spread is modest in absolute terms
> (the `wall_v2` rate goes from 2.5 % to 6.8 % across editions, with one small edition, Eindhoven 2025, at the top),
> and temperature is only one of many differences between editions, so this describes an association between
> editions, not an effect of heat on runners.

### 5.3 A check on the labels: the hills

Another label check (H7, V2) asks whether walls of each definition "start" more often on known climbs (Boston
25–35 km, New York 20–25 km and 35–40 km) than on the same stretch of flat races. A slow uphill segment can look
like a wall for an absolute definition. Dividing each pace by the peer median removes, by construction, a
slowdown that all peers on the same course share in the same proportion; whether that is enough is what the check
looks at. The ratio compares, among the runners who hit the wall, the share whose wall starts on the climb with
the mean share on that segment in flat races (1 = same share). These are shares without an interval or an
equivalence margin. Marine Corps, the third hilly course, has no test edition.
""")
md("We read the training-vs-test comparison (written by `wall.evaluate_d34`, D34).")
code(r"""
table("test_d34_course")
""")
md(r"""
> **What this shows.** For the absolute labels, walls start more often on Boston's 30–35 km climb than on the same
> stretch of flat races (`wall_smyth30` ratio 1.26 in training, 1.44 in test) and on New York's 20–25 km bridge
> (`wall_smyth20` 2.90 and 3.11). On Boston 30–35 km, the ratio is 0.98 (training) and 1.03 (test) for `wall_v2`,
> against 1.26 and 1.44 for `wall_smyth30`: **close to 1 for the peer-relative wall, clearly above 1 for the
> classic definition, on the hill segments checked**. Boston 25–30 km and New York 35–40 km are below 1 for
> `wall_v2` in both periods; Boston 30–35 km is the one applicable row whose side of 1 changes (flagged "not
> replicated" by the descriptive same-side rule). This is limited to
> these segments and to shares among runners who hit the wall; it does not show that peer normalisation removes
> every course effect. "not applicable" marks segments where the label cannot start.
""")

# ------------------------------------------------------------------ 6. exploratory
md(r"""
## 6. Other results (exploratory: no pre-set hypothesis, no correction)

Everything below was planned but not as a formal test; it describes, it does not prove.

**H3 — does the flexible model add much?** LightGBM (M2) vs logistic regression (M1), same bootstrap. The plan
calls a gain below 0.02 PR-AUC "little gain".
""")
md("We read the H3 table.")
code(r"""
h3 = table("test_h3")
h3.assign(Comparison=h3.model + " vs " + h3.reference,
          CI=[f"[{a:.3f}, {b:.3f}]" for a, b in zip(h3.delta_pr_ci_low, h3.delta_pr_ci_high)])[
    ["label", "population", "Comparison", "pr_model", "pr_reference", "delta_pr", "CI", "little_gain"]].rename(columns={
    "label": "Label", "population": "Runners", "pr_model": "PR-AUC model", "pr_reference": "PR-AUC reference",
    "delta_pr": "Δ PR-AUC", "CI": "95 % CI", "little_gain": "Little gain (< 0.02)"})
""")
md(r"""
> **What this shows.** For `wall_v2` the flexible model adds little (+0.005, +0.009 with history). For
> `wall_smyth30` it adds +0.021 (95 % CI 0.007 to 0.029) and +0.033 with history, both above the plan's 0.02
> point criterion for "little gain". The simpler, more transparent model captures most of the ranking performance
> of the flexible one.
""")
md(r"""
**Decision curves.** A model is only useful if acting on it does more good than harm. *Net benefit* counts the
walls correctly flagged minus the runners wrongly flagged, weighted by how costly a false alarm is judged to be
(the *threshold probability*: flag a runner if their risk exceeds it). A model is useful at a threshold if it
beats both "flag everyone" and "flag no one". We summarise each curve with `decision_summary` from
`src/wall/test_report.py`.
""")
code(r"""
dc = table("test_decision_curves")
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, lab in zip(axes, ["wall_smyth30", "wall_v2"]):
    d = dc[(dc.label == lab) & (dc.population == "all")]
    for mod in ["B1", "M1", "M2"]:
        g = d[d.model == mod]
        ax.plot(100 * g.threshold, 1000 * g.net_benefit, color=COLOR[mod], lw=2 if mod != "B1" else 1.5,
                ls="--" if mod == "B1" else "-", label=NAME[mod] + (" (after Platt)" if mod == "M2" else ""))
    g = d[d.model == "M1"]
    ax.plot(100 * g.threshold, 1000 * g.treat_all, color=INK, lw=1, ls=":", label="flag everyone")
    ax.axhline(0, color=GREY, lw=1, label="flag no one")
    ax.set_ylim(-5, 1000 * d.net_benefit.max() * 1.1)
    ax.set_xlabel("Threshold probability (%)"); ax.set_ylabel("Net benefit (walls per 1,000 runners)")
    ax.set_title(LABEL_NAME[lab], fontsize=10); ax.legend(fontsize=8)
fig.suptitle("Decision curves on the test years, all finishers", fontsize=11)
fig.tight_layout()
""")
md("We summarise each curve: thresholds where the model beats both default strategies, and where it beats B1.")
code(r"""
decision_summary(dc)
""")
md(r"""
> **What this shows.** On all runners, M2 beats both default strategies and B1 at every threshold of the grid (56
> of 56 thresholds from 5 to 60 % for `wall_smyth30`, 39 of 39 from 1 to 20 % for `wall_v2`); M1 does so at 53 of
> 56 for `wall_smyth30` and 39 of 39 for `wall_v2`; the profile baseline B1 is useful only on a narrow range. This says the scores could support a flag *if* flagging had some benefit; it does not say what
> that action should be, and nothing here shows that any action at 20 km would prevent a wall.
""")
md(r"""
**Other races.** The external models leave out age and race (not available or not comparable for the other 11
races); M2 without age is not recalibrated.
""")
code(r"""
ext = table("test_external")
ext[["model", "label", "population", "n", "prevalence", "pr_auc", "roc_auc", "observed_expected"]].rename(columns={
    "model": "Model", "label": "Label", "population": "Editions", "n": "Runners", "prevalence": "Prevalence",
    "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "observed_expected": "O/E"})
""")
md(r"""
> **What this shows.** On 11 races the models never saw, ranking holds: PR-AUC 0.52 for M2 on `wall_smyth30`
> (prevalence 0.30) and 0.10 for `wall_v2` (prevalence 0.04), close to the main test set. Without the two hot
> editions, the level is about right for `wall_smyth30` (O/E 0.99 for M2); on those two editions it is far off
> (section 5.1). These are still city marathons; nothing is known about trail or small races.
""")

# ------------------------------------------------------------------ 7. interpretation
md(r"""
## 7. What do the models rely on? Read with care

**What we look at.** We group the variables into five blocks: *pacing* (the four 5 km paces, the drift between
5–10 and 15–20 km, the variability of pace), *level* (time at 20 km and its rank), *demographics* (sex, age band),
*conditions and field* (start temperature, how the whole field drifted), and *race*. For M1, each runner's
predicted log-odds is split exactly into the contributions of each variable. For M2 we use **SHAP** (TreeSHAP),
a method that splits each prediction of a tree model into contributions of the variables, on 100,000 test
runners. We then ask whether the two models **tell the same story**: same ranking of blocks, same top block, same
direction of effect for each continuous variable.

**What we expect.** If the models had found the "true" drivers of the wall, they would agree on them.
""")
md("We read the block ranks (1 = most used) and the agreement summary.")
code(r"""
ib = table("test_interpretation_blocks")
ranks = ib.pivot_table(index="block", columns=["label", "model"], values="rank")
display(ranks)
table("test_interpretation_agreement")
""")
md("We list the continuous variables whose direction of effect differs between M1 and M2.")
code(r"""
s = table("test_interpretation_signs")
s[~s.same_sign][["label", "feature", "m1_ame_per_sd", "m2_spearman_value_shap"]].rename(columns={
    "label": "Label", "feature": "Variable", "m1_ame_per_sd": "M1: change in risk per +1 SD",
    "m2_spearman_value_shap": "M2: correlation of value with its SHAP contribution"})
""")
md(r"""
**Do the two models flag the same runners?** (D34, decided after seeing the results, descriptive.) For each
label, we take the 10 % of runners with the highest risk according to M1 and according to M2, and count the share
of runners found in both lists. If the two rankings were unrelated, about 10 % would be in common.
""")
md("We read the overlap table (written by `wall.evaluate_d34` from the saved predictions).")
code(r"""
ov = table("test_d34_top10_overlap")
ov[["label", "population", "model_1", "model_2", "runners", "common_share", "chance", "spearman_scores"]].rename(columns={
    "label": "Label", "population": "Runners", "model_1": "Model 1", "model_2": "Model 2", "runners": "Runners (n)",
    "common_share": "Share of top 10 % in common", "chance": "Expected by chance",
    "spearman_scores": "Rank correlation of the two scores"})
""")
md(r"""
> **What this shows.** The two models largely **flag the same runners**: 82 % of M1's top 10 % are also in M2's
> top 10 % for `wall_smyth30`, 84 % for `wall_v2` (chance: 10 %), and 82–83 % for the models with history. The
> rank correlation of their scores is 0.95–0.96.

> **What the whole section shows.** The two models have close PR-AUC (0.470 vs 0.491 for `wall_smyth30`, 0.110 vs
> 0.115 for `wall_v2`) and flag mostly the same runners (D34, post hoc, descriptive), but they **rely on different
> inputs**. For `wall_smyth30` the block rankings barely agree (ρ = 0.20): demographics come first for M1, pacing
> for M2, and 1 of 11 continuous variables changes direction. For `wall_v2` they agree more (ρ = 0.70,
> demographics first for both), yet 5 of 11 continuous variables change direction, among them the 5–10 km and
> 15–20 km paces. The variables are strongly linked to each other (four paces of the same runner), so a model can
> lean on one or another and rank as well. These numbers describe the functions each model fitted; they are not
> mechanisms or causes, and they must not be read as "running the second 5 km slower would lower your risk".
""")

# ------------------------------------------------------------------ 8. robustness and subgroups
md(r"""
## 8. Robustness and subgroups

**Why robustness analyses?** A conclusion can depend on one particular choice made along the way: a variable
included, a race kept in the training data, the way runners are linked across years, the exact definition of the
wall. A **robustness analysis** changes one such choice at a time, retrains the model in the same way, and asks:
does the conclusion still hold? If it does, the result is not an artefact of that choice.

**Two parts with two different statuses.**
- **Robustness analyses R1–R9 — pre-specified.** They were written in the analysis plan (§8) before any test
  result was seen. Their exact settings were fixed in decision D35 before the robustness models were trained:
  same hyperparameters as the main models (no new tuning), training and validation years only. The 39 robustness
  models were then frozen (git tag `p06-robustness-frozen`, fingerprints in `models/robustness/manifest.json`)
  before the test years were scored for them, once, by a program run twice with identical results.
- **Subgroups — added after seeing the results (D36), descriptive.** We look at how the *main* models (no
  refit) perform by sex, age band, speed at 20 km and race. These analyses were decided after the test results
  were known: they describe, they do not test anything.

There is **no correction for multiple comparisons and no new verdict**: the four pre-registered tests of section
3 stand as they are. This section only says whether their conclusions survive each variation.

*Run note.* During the first evaluation run the computer, on battery, went into standby and hibernation for
about 7 hours; the run took 8 h 48 min instead of about 1 h 15 min. The second run was made on mains power. Both
runs gave identical fingerprints for every table and every score file: the incident changed the run time, not a
number.
""")

md(r"""
### 8.1 Robustness: does the gain survive each variation? (pre-specified)

**What we compare.** For each variation we recompute the pre-registered comparison: **H1**, race-day model M1
against the profile baseline B1; **H2**, model with history M1-H against M1 on runners with history. The measure
is the same as in section 3: **Δ PR-AUC**, the difference in PR-AUC between the two models, with its 95 %
confidence interval from 2,000 resamples of whole test editions. The variations are:

| | What changes | Why |
|---|---|---|
| **R1** | No sex variable (the speed rank within the race is computed for all runners together); runners with sex other than M/F or missing are added at test | the gain should not rest on sex |
| **R2** | No start temperature; New York 2026 (no temperature) is added at test | the gain should not rest on weather data |
| **R3** | No "field context" variables (speed rank within the race, race median drift) | the gain should not rest on comparing a runner with the rest of the field |
| **R4** | Trained without Boston (a qualifying race with a different field), tested without Boston | the gain should not rest on one race |
| **R5** | History built with weaker person links too (`medium` and `medium_variant`, on top of `high_elite` and `high`) | the history gain should not rest on the strictest linking |
| **R6** | `wall_v2` with peers matched within sex | the label definition |
| **R7** | `wall_v2` with a looser and a stricter persistence rule (γ = δ/4 and γ = δ) | the label definition |
| **R9** | Test runners who also ran a training race are removed | the model must not just recognise runners it has already seen |

R8 (a constraint on how LightGBM may use the drift) is shown separately below. R6 and R7 change the label: their
PR-AUC level is not comparable with `wall_v2`, only their gain over B1 on the same label is.

**What we expect.** If the main conclusions are solid, every Δ stays positive with an interval that excludes 0,
and stays close to the main result.
""")
md("We read the robustness comparisons (written by `wall.evaluate_robustness`) and the main confirmatory results, "
   "and draw each Δ PR-AUC with its interval next to the main result (shaded band).")
code(r"""
from wall.robustness_report import MAIN_REF, synthesis   # main test matching each comparison; synthesis table
from wall.robustness import ROB_LABELS                    # labels of R6 / R7 (variants of wall_v2)

comp, conf = table("rob_test_comparisons"), table("test_confirmatory")
rob = comp[comp.family.isin(["H1", "H2"])].copy()
rob["main_test"] = [MAIN_REF[(f, "wall_v2" if l in ROB_LABELS else l)] for f, l in zip(rob.family, rob.label)]
SHORT = {"R1": "R1 no sex variable", "R2": "R2 no temperature (+ NY 2026)", "R3": "R3 no field-context variables",
         "R4": "R4 trained and tested without Boston", "R5": "R5 history with medium links",
         "R9": "R9 runners seen in training removed", "R6": "R6 label: peers within sex"}
rob["name"] = [("R7 label: γ = δ/4" if l == "wall_v2_g00625" else "R7 label: γ = δ") if r == "R7" else SHORT[r]
               for r, l in zip(rob.r, rob.label)]
TITLE = {"H1-a": "H1-a  M1 vs B1 — wall_smyth30", "H1-b": "H1-b  M1 vs B1 — wall_v2",
         "H2-a": "H2-a  M1-H vs M1 — wall_smyth30", "H2-b": "H2-b  M1-H vs M1 — wall_v2"}

fig, axes = plt.subplots(2, 2, figsize=(11, 7.2))
for ax, test in zip(axes.flat, TITLE):
    ref = conf[conf.test == test].iloc[0]
    d = rob[rob.main_test == test].iloc[::-1]
    y = np.arange(len(d))
    ax.axvspan(ref.delta_pr_ci_low, ref.delta_pr_ci_high, color=GREY, alpha=0.18, lw=0)
    ax.axvline(ref.delta_pr, color=GREY, lw=1.2)
    ax.axvline(0, color=INK, lw=0.8)
    other = d.label.isin(ROB_LABELS).to_numpy()
    for mask, face in ((~other, INK), (other, "white")):
        ax.errorbar(d.delta_pr[mask], y[mask], xerr=[d.delta_pr[mask] - d.delta_pr_ci_low[mask],
                    d.delta_pr_ci_high[mask] - d.delta_pr[mask]], fmt="o", color=INK, mfc=face, ms=6, lw=1.4,
                    capsize=0)
    ax.set_yticks(y, d.name, fontsize=8.5)
    ax.set_xlim(left=min(0, d.delta_pr_ci_low.min()) - 0.005)
    ax.set_xlabel("Δ PR-AUC (95 % CI)")
    ax.set_title(f"{TITLE[test]}   (main result {ref.delta_pr:.3f})", fontsize=10, loc="left")
fig.suptitle("Robustness R1–R9 (pre-specified): gain of each variant, test years 2023–2026\n"
             "grey line and band: main result and its 95 % CI; open circles: R6 / R7 change the label, "
             "compare the gain only", fontsize=10.5)
fig.tight_layout()
""")
md("We list the same comparisons with the top-10 % capture and the verdict \"conclusion holds\" (Δ > 0 and the "
   "interval excludes 0), from `synthesis()` in `src/wall/robustness_report.py`.")
code(r"""
syn = synthesis(comp, conf)
syn[["R", "test", "label", "population", "comparison", "Δ PR-AUC", "95 % CI", "Δ top-10 % capture (pts)",
     "main result (Δ PR-AUC, 95 % CI)", "conclusion holds"]]
""")
md(r"""
> **What this shows.** **All 19 comparisons keep the conclusion**: every gain is positive with an interval that
> excludes 0, and 14 of the 16 that keep a main label sit inside the band of the main result. For the Smyth wall the race-day gain stays
> between 0.116 and 0.129 (main 0.119); for `wall_v2` between 0.036 and 0.048 (main 0.045). Removing the sex
> variable (R1) lowers the `wall_v2` gain from 0.045 to 0.036, which remains clearly above 0. The history gain
> (H2) stays positive in every variant (0.019–0.026), its lowest values when runners already seen in training are
> removed (R9). The label variants R6 and R7 keep a gain over B1 on their own label (0.014 to 0.063).
> **In plain words: within the variations tested, the result does not depend on Boston, on the sex, temperature or
> field-context inputs, on the strictness of the person links, or on runners the model has already seen.** R3,
> without the two whole-field inputs (still evaluated retrospectively on finishers), gives 0.122 and 0.043: the
> conclusion does not depend on those inputs. Other races than
> Boston were not left out one by one here, and the result is not shown to hold beyond these nine city marathons,
> finishers only and 5 km splits.
""")

md(r"""
**R8 — a constraint on the drift.** LightGBM (M2) is free to use the drift between 5–10 km and 15–20 km in any
shape. R8 forces it to be *monotone*: more drift can never lower the predicted risk. If M2's small edge over M1
came from an implausible use of drift, the constrained model would lose it.
""")
md("We read the R8 rows of the comparison table.")
code(r"""
r8 = comp[comp.r == "R8"]
r8[["label", "model", "reference", "pr_model", "pr_reference", "delta_pr", "delta_pr_ci_low", "delta_pr_ci_high"]]
""")
md(r"""
> **What this shows.** The monotone constraint costs almost nothing: −0.006 in PR-AUC for `wall_smyth30` (interval
> −0.010 to 0.001) and −0.001 for `wall_v2`. The constrained M2 stays ahead of M1 (+0.014 and +0.004). M2's edge
> does not rest on an odd shape of the drift effect. It remains a small, exploratory edge (section 6).
""")

md(r"""
### 8.2 Subgroups: does the model rank runners equally well everywhere? (D36, added after the results, descriptive)

**What we look at.** For each subgroup we compute the PR-AUC of the main models and divide it by the subgroup's
own prevalence. This **lift over chance** says how many times better than a random ranking the model does *inside*
that subgroup: 1 = no better than chance. Dividing by the prevalence matters because wall rates differ between
subgroups, and a raw PR-AUC would mostly reflect that. Subgroups: sex (as published), age band, the runner's
speed decile at 20 km within the race (0 = fastest tenth, 9 = slowest) and race.

**What we expect.** If the model works for everyone, the lift stays well above 1 in every subgroup, perhaps
lower in some.
""")
md("We read the D36 subgroup table (written by `wall.subgroups`) and draw the lift of M2 after Platt, with its "
   "interval, next to its value on all test runners (dashed line).")
code(r"""
sg = table("test_d36_subgroups")
sg = sg[~sg.suppressed.astype(bool)]
DIMS = {"sex": "Sex", "age_band_common": "Age band", "t20_decile": "Speed decile at 20 km (0 = fastest)",
        "race": "Race"}
ORDER = {"age_band_common": ["<40", "40-49", "50-59", "60+"]}
mm = m[(m.model == "M2") & (m.stage == "platt") & (m.population == "all")].set_index("label")

fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), gridspec_kw={"width_ratios": [2, 4, 10, 8]})
for row, lab in enumerate(["wall_smyth30", "wall_v2"]):
    overall = mm.loc[lab, "pr_auc"] / mm.loc[lab, "prevalence"]
    for ax, (dim, title) in zip(axes[row], DIMS.items()):
        d = sg[(sg.model == "M2") & (sg.label == lab) & (sg.dimension == dim)].copy()
        order = ORDER.get(dim, sorted(d.level, key=int) if dim == "t20_decile" else sorted(d.level))
        d = d.set_index("level").loc[order]
        x = np.arange(len(d))
        ax.errorbar(x, d.pr_over_prevalence, yerr=[(d.pr_auc - d.pr_ci_low) / d.prevalence,
                    (d.pr_ci_high - d.pr_auc) / d.prevalence], fmt="o", color=ORANGE, ms=5, lw=1.2)
        ax.axhline(overall, color=GREY, ls="--", lw=1)
        ax.axhline(1, color=INK, lw=0.8)
        ax.set_xticks(x, d.index, rotation=45 if dim == "race" else 0, ha="right" if dim == "race" else "center",
                      fontsize=8)
        ax.set_ylim(0, 4.2 if lab == "wall_v2" else 3.2)
        if row == 0:
            ax.set_title(title, fontsize=9.5)
    axes[row][0].set_ylabel(f"{lab}\nPR-AUC / prevalence (1 = chance)")
fig.suptitle("Lift over chance by subgroup — M2 after Platt, all test finishers (dashed: all finishers; "
             "D36, descriptive)", fontsize=11)
fig.tight_layout()
""")
md("We list, for each model and dimension, the subgroup where the lift is lowest.")
code(r"""
low = sg.loc[sg.groupby(["label", "model", "dimension"]).pr_over_prevalence.idxmin(),
             ["label", "model", "dimension", "level", "runners", "prevalence", "pr_auc", "pr_over_prevalence"]]
low.pivot_table(index=["label", "model"], columns="dimension", values="pr_over_prevalence", sort=False)
""")
md(r"""
> **What this shows.** The models rank runners clearly better than chance in **every** subgroup: the lowest lift is
> 1.48 (M1, `wall_smyth30`, speed decile 8) and most subgroups lie between 1.6 and 3 times chance. The weakest
> subgroups are the same for every model: runners aged 60 and over, men, Eindhoven, and speed decile 8 for
> `wall_smyth30` (the fastest decile for `wall_v2`). They are weaker, not failures. Because these subgroups were chosen after seeing
> the results and are many (192 cells), a single low cell is not evidence of a real difference.
""")

md(r"""
### 8.3 Subgroups: is the *level* of risk right in each subgroup? (D36, descriptive)

**Ranking and level, once more, with a real example.** Take Eindhoven and model M2 (after Platt) for `wall_v2`.
Inside Eindhoven, the model ranks runners **2.6 times better than chance**: the runners it puts at the top of the
list are much more likely to hit the wall. But it predicts 448 walls when 589 happen (O/E 1.32): the *order* is
good, the *level* is too low. Ranking is like sorting runners from most to least at risk; the level is the
percentage written next to each name. Multiply every percentage by 0.75 and the order, hence the PR-AUC, does not
change at all, but every percentage is wrong.

**How the level is checked.** For each subgroup cell we use the plan's rule for good calibration: **calibration
slope** between 0.8 and 1.2 (are high and low risks spread correctly?) and **calibration intercept** below 0.1 in
absolute value (is the average level right?). Both are on the logit scale (log of the odds).

We read the calibration in three steps:
- **(a)** which cells fail the rule, and on what (slope or intercept);
- **(b)** how much of this is simply inherited: either from a level that is already off for all test runners,
  or from M1, which is not recalibrated by design;
- **(c)** what is left: a miscalibration that belongs to the subgroup itself.

For (b) and (c) we set each cell against the calibration of the same model on all test runners (D36 addendum):
**residual intercept** = cell intercept − global intercept, **slope ratio** = cell slope ÷ global slope. A cell has
an *own miscalibration* when the residual intercept reaches 0.1 or the slope ratio leaves 0.8–1.2. This reading
convention was chosen after seeing the results; it is descriptive and approximate on the logit scale.
""")
md("**(a) What fails, and why.** We read the per-model summary written by `wall.calibration_d36`.")
code(r"""
cs = table("test_d36_calibration_summary")
cs[["label", "model", "stage", "cells", "outside_rule", "slope_only", "intercept_only", "both"]].rename(columns={
    "stage": "Stage", "cells": "Cells", "outside_rule": "Outside the rule", "slope_only": "Slope only",
    "intercept_only": "Intercept only", "both": "Both"})
""")
md(r"""
> **What this shows.** 130 of the 192 cells fall outside the rule, and **120 of them fail on the intercept** (94
> on the intercept alone, 26 on both); only 10 fail on the slope alone. What goes wrong is mostly the **average
> level** of risk in a subgroup, not the spread between low and high risks. M2 after Platt for `wall_v2`, the
> best-calibrated model overall, has the fewest cells outside the rule (7 of 24).
""")
md("**(b) What is inherited.** We put the global calibration of each model next to the count of cells with an own "
   "miscalibration, then count by dimension (`by_dimension()` in `src/wall/calibration_d36.py`).")
code(r"""
from wall.calibration_d36 import by_dimension, remaining

cs[["label", "model", "stage", "global_slope", "global_intercept", "global_observed_expected", "global_outside_rule",
    "outside_rule", "own_miscalibration"]].rename(columns={
    "global_slope": "Global slope", "global_intercept": "Global intercept", "global_observed_expected": "Global O/E",
    "global_outside_rule": "Global outside rule", "outside_rule": "Cells outside rule",
    "own_miscalibration": "Cells with own miscalibration"})
""")
code(r"""
cc = table("test_d36_calibration")
by_dimension(cc).rename(columns={"cells": "Cells", "outside_rule": "Outside the rule",
                                 "own_miscalibration": "Own miscalibration (all models)",
                                 "cells_m2": "Cells M2 / M2-H", "own_miscalibration_m2": "Own miscalibration (M2 / M2-H)"})
""")
md(r"""
> **What this shows.** For `wall_smyth30`, every model already over-estimates the risk on all test runners
> (global intercept −0.09 to −0.15, O/E 0.91–0.94: the Smyth wall was rarer in 2023–2026, section 5). A subgroup
> cell that shows the same offset is not a problem of that subgroup: it **inherits** the global offset. The same
> holds for M1 and M1-H, not recalibrated by design, and for M2-H on `wall_v2` (global intercept 0.117). Once the
> global offset is removed, 63 of the 192 cells keep an own miscalibration (instead of 130). For **age**, 18 of
> the 32 cells fail the plan's rule as such, and 0 of 32 cross the relative thresholds of the post-hoc convention
> (residual intercepts between −0.04 and +0.09): limited evidence of an *additional*, age-specific
> miscalibration under this convention, which keeps any error shared by all ages and has no interval. Race carries
> most of the rest (53 of 64 cells).
""")
md("**(c) What is left.** We keep the recalibrated models M2 and M2-H only, and draw the residual intercept of each "
   "race (shaded: within ±0.1, the plan's threshold).")
code(r"""
rc = cc[cc.model.isin(["M2", "M2-H"]) & (cc.dimension == "race")]
races = sorted(rc.level.unique())
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
for ax, lab in zip(axes, ["wall_smyth30", "wall_v2"]):
    for k, mod in enumerate(["M2", "M2-H"]):
        d = rc[(rc.label == lab) & (rc.model == mod)].set_index("level").reindex(races)
        ax.scatter(d.delta_intercept, np.arange(len(races)) + (0.15 if k else -0.15), color=ORANGE,
                   marker="o" if k == 0 else "s", facecolors=ORANGE if k == 0 else "white", s=34,
                   label=NAME[mod] + " (after Platt)")
    ax.axvspan(-0.1, 0.1, color=GREY, alpha=0.18, lw=0); ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(np.arange(len(races)), races)
    ax.set_xlabel("Residual intercept (logit; > 0: more walls than predicted)")
    ax.set_title(LABEL_NAME[lab], fontsize=10)
axes[0].legend(fontsize=8, loc="lower right")
fig.suptitle("Level of risk by race once the global offset is removed (D36 addendum, descriptive)", fontsize=11)
fig.tight_layout()
""")
md("We list the cells outside races that keep an own miscalibration with M2 or M2-H (`remaining()`).")
code(r"""
rest = remaining(cc)
rest[rest.dimension != "race"][["label", "model", "dimension", "level", "runners", "walls", "observed_expected",
                                "delta_intercept", "slope_ratio"]].rename(columns={
    "observed_expected": "O/E", "delta_intercept": "Residual intercept", "slope_ratio": "Slope ratio"})
""")
md(r"""
> **What this shows.** With the recalibrated models and the global offset set aside, 31 cells remain, **25 of them
> races**. Every race has at least one such cell. Among the cells beyond the threshold, the direction is the same
> across labels and models: more walls than predicted in Eindhoven, Hamburg, Amsterdam, Chicago and New York, fewer
> in Berlin, Boston and Rotterdam; for Amsterdam and Rotterdam, some cells inside the band have the opposite sign.
> Their slopes stay close to the global slope: within each race the ranking holds, but **each race's average
> risk level in 2023–2026 departs from the model's average level over all test races** (M2 and M2-H after
> Platt, both labels, 25 test editions). This compares races within the test years; it is not a direct
> comparison with each race's training years. Each race has only two to four test editions, so this is a shift
> of the race-and-year level. These data do not tell why. Outside races, only six cells remain: **women on
> `wall_smyth30`** (residual intercept −0.12 for M2 and M2-H, just past the 0.1 threshold) and the **two extreme
> speed deciles** (fastest and slowest tenth, residual intercepts of 0.11 to 0.21 in absolute value, in both
> directions). No age band crosses the relative thresholds.
""")
md(r"""
### 8.4 What the robustness and subgroup analyses add

- **The pre-registered conclusions survive every pre-specified variation** (19 of 19): without Boston, without
  the sex, temperature or field-context inputs, with weaker person links, with two variants of the `wall_v2`
  definition, and without runners the model had already seen.
- **The models rank runners well in every subgroup examined** (D36, post hoc): in every sex, age band, speed
  decile and race, the lift over chance stays between about 1.5 and 5.4.
- **Calibration by subgroup** (D36 addendum, post hoc): for age, 18 of 32 cells fail the plan's rule as such and
  0 of 32 exceed the post-hoc relative thresholds once each model's overall offset is set aside (a convention
  without interval that keeps any shared error). For race, each race's average risk level departs from the
  overall test level (M2 and M2-H after Platt, both labels, 25 test editions). Quoting percentages for a race
  would at least require checking calibration on its recent editions; personal probabilities were not evaluated
  for any such use.
- **The confirmatory tests are not affected**: they rest on ranking (PR-AUC), not on the level of risk.
- Subgroups were chosen after the results and are descriptive: no verdict, no correction for multiplicity.
""")

md(r"""
### 8.5 Checks after the independent review (D37, post hoc)

An independent review of the repository (`research/review/independent_review.md`) raised three questions that
the analyses above do not answer. We answered them with three small extra checks, **decided after seeing the
results** and labelled post hoc. They follow the same discipline as the robustness models: same settings as the
main models, trained on the training years, frozen (git tag `p06-posthoc-frozen`) before being scored on the test
years in one frozen evaluation, replayed once for determinism.

- **P2a — H2 without the 2020 results.** The history of validation and test runners had kept their 2020
  marathons, although the protocol left 2020 out. We rebuild the history without 2020 and retrain M1-H.
- **P2b — H2 without the whole-field inputs.** M1-H without the two whole-field inputs, against R3 M1 (the M1
  without them). Still evaluated retrospectively on finishers: it only checks that H2 does not depend on those
  inputs.
- **P2c — a reduced model.** An M1 that only sees the four 0–20 km paces, the drift, the
  variability of pace, the time at 20 km, sex and age band (no rank in the field, field drift, goal gap,
  temperature or race), against B1.
""")
md("We read the D37 comparisons (written by `wall.evaluate_posthoc`) and put the main result of the same test "
   "next to each (`summary()` in `src/wall/posthoc_report.py`).")
code(r"""
from wall.posthoc_report import summary

ph = table("posthoc_test_comparisons")
summary(ph, conf)
""")
md(r"""
> **What this shows.** (a) **Without the 2020 results, H2 is unchanged**: +0.028 (95 % CI 0.018 to 0.043) for
> `wall_smyth30` and +0.025 (0.021 to 0.030) for `wall_v2`; 82 test race results lose their history (post hoc, D37a).
> (b) **Without the whole-field inputs, adding history features still improves ranking**: +0.048 (0.036 to 0.053)
> and +0.027 (0.023 to 0.031) (post hoc, D37b). Both pipelines without field context rank the Smyth wall better
> than the main ones on these runners (PR-AUC 0.513 and 0.464, against 0.477 and 0.449), so the larger gap there
> is not a gain of the history model alone; the difference between the two H2 gains was not tested. (c) **Reduced
> model** (post hoc, D37c): an M1 that sees only the four 0–20 km paces, the drift, the variability of pace, the
> time at 20 km, sex and age band beats B1 by +0.139 (0.117 to 0.162) and +0.039 (0.032 to 0.048). Adding the
> rank in the field, the field drift, the goal gap, temperature and race changes PR-AUC by −0.020 (−0.046 to
> 0.020) for `wall_smyth30` and +0.006 (0.002 to 0.008) for `wall_v2`. In short: **a model using only the
> runner's own splits up to 20 km, sex and age performs about as well as the full model (post-hoc ablation)**.
> These are whole-pipeline comparisons (the reduced M1 also differs from B1 in model form and in how it uses the
> time at 20 km), not attributions to single features. They were decided after the results: they describe, they
> do not add a verdict.
""")

# ------------------------------------------------------------------ 9. limits, conclusion
md(r"""
## 9. Limits

- **Finishers only.** Runners whose collapse ended in a withdrawal are not in the data; the models predict the
  wall among finishers.
- **5 km splits.** Onset and abruptness are measured coarsely; a slow segment may be an injury, a stop or a
  deliberate easing, not a wall.
- **The 25 % threshold is a convention.** Results on a grid of thresholds (from 10 % to 40 % slowdown, and δ from
  0.10 to 0.30 for `wall_v2`) are in `research/modelling/test_report.md` (H5): the gain over chance holds across
  the grid.
- **Nine large city marathons**, plus 11 other city races in the external check; no small or trail races.
- **History** covers only marathons present in the release (one test runner in three; fewer in Dutch races).
- **Heat.** No model can be trusted beyond the temperatures of its training races (section 5.1).
- **M1 is not recalibrated** (plan): its `wall_smyth30` risks are too high on the test years.
- **The level of risk differs by race** within the test years (section 8.3; M2 and M2-H after Platt): quoting
  percentages for a race would at least require checking calibration on its recent editions; subgroup results
  were chosen after the results and are descriptive.
- **Retrospective.** Every result uses information recorded up to 20 km, evaluated retrospectively on finishers;
  none is a live prediction at the 20 km crossing.
- **Prediction is not prevention.** Observational data: nothing here shows that changing pace, training or
  anything else would change the outcome.
""")
md(r"""
## Conclusion

- **Can a late collapse be ranked from information recorded up to 20 km?** Partly, evaluated retrospectively on
  finishers. All four pre-registered tests are supported: a model using information recorded up to 20 km (splits,
  conditions, field) ranks runners much better than a profile lookup (H1), and adding history features improves
  ranking by +0.028 and +0.024 (H2). R3 (without the two whole-field inputs: 0.122 and 0.043) and D37b only show
  that these conclusions do not depend on those inputs. A model using only the runner's own splits up to 20 km,
  sex and age performs about as well as the full model (post-hoc ablation, D37c); H2 holds without the 2020
  results (D37a, post hoc).
- **In plain words** (D33, post hoc): ranking the evaluated finishers by score and flagging the top 10 %, the
  flagged group contains about **23 % of the Smyth walls** and **32 % of the abrupt late slowdowns relative to peers** (`wall_v2`),
  against 10 % by chance (25 % and 35 % with history). With the thresholds frozen in advance (pre-specified, D32),
  the flagged shares differ from 10 % (section 4). At this budget, most walls are outside the flagged group.
- **Ranking is not level.** M1 and M2 after Platt rank well but over-estimate the Smyth wall on the 2023–2026 test
  editions (O/E 0.91–0.92 on all runners), and predict about twice too many Smyth walls on Berlin 2025, warmer
  than any training race (O/E 0.45–0.53). For `wall_v2`, M2 after Platt kept the right overall level (O/E 1.04).
- **A label check did not replicate:** on the test editions, `wall_v2` is as heat-related as the Smyth wall, and
  no single edition carries this (D34, post hoc). Hills (H7 V2 with D34, post hoc): on Boston 30–35 km the onset
  ratio is 0.98 (training) and 1.03 (test) for `wall_v2`, 1.26 and 1.44 for `wall_smyth30` — close to 1 for the
  peer-relative wall, clearly above 1 for the classic definition, on the hill segments checked.
- **M1 and M2 flag mostly the same runners** (82–84 % of their top 10 % in common; D34, post hoc) **but rely on
  different inputs**; feature importance describes the fitted models, not the causes of the wall.
- **Robust, with one caveat on the level (section 8).** The conclusions survive all 19 pre-specified variations.
  The models rank runners well in every subgroup examined (D36, post hoc). Calibration by age: 18 of 32 cells
  fail the plan's rule, 0 of 32 exceed the post-hoc relative thresholds (D36 addendum). Each race's average risk
  level departs from the overall test level (M2 and M2-H after Platt, 25 test editions), so quoting percentages
  for a race would at least require checking calibration on its recent editions.
""")
md(r"""
## Glossary

| Term | Meaning |
|---|---|
| **Edition** | One race in one year (e.g. Berlin 2025). |
| **Race result** | One finisher in one edition. A count over several editions counts race results, not people: one person who finished several editions counts once per edition (D38). |
| **Training / validation / test** | Years used to fit and tune the models (≤ 2019, tuning by GroupKFold over editions), to recalibrate them, set thresholds and check for leakage (2021–2022), and to judge them in one frozen evaluation, replayed once for determinism (2023–2026). |
| **Frozen model** | A model whose files and settings were fixed and fingerprinted before the test years were opened. |
| **Prevalence** | Share of runners who hit the wall. |
| **`wall_smyth30`** | At least one 5 km segment after 30 km run ≥ 25 % slower than the 5–20 km pace (Smyth, 2021). |
| **`wall_v2`** | A sudden, sustained slowdown starting between 25 and 40 km, ≥ 25 % worse than runners of similar speed in the same race. |
| **B0, B1, B2** | Baselines: average rate; runner profile and race; drift between 5–10 and 15–20 km alone. |
| **M1 / M1-H** | Logistic regression on information recorded up to 20 km / plus the runner's earlier marathons. |
| **M2 / M2-H** | LightGBM (many small decision trees) on the same information / plus history. |
| **Logistic regression** | A model that adds up the effects of the variables on the log-odds of an event. |
| **PR-AUC** | Area under the precision–recall curve (average precision); a random score gets the prevalence. |
| **ROC-AUC** | Probability that a runner who hit the wall gets a higher risk than one who did not; a tie counts as half (0.5 = chance). |
| **Calibration** | Agreement between predicted risks and observed frequencies (the *level*). |
| **O/E** | Observed walls divided by expected walls (sum of predicted risks); 1 = right level, < 1 = risk over-estimated. |
| **Calibration slope / intercept** | Logit-scale summary of calibration: ideal slope 1, ideal intercept 0. |
| **Platt scaling** | A monotone correction of predicted risks fitted on the validation years. |
| **Cluster bootstrap** | Resampling whole editions to measure uncertainty. |
| **95 % confidence interval (CI)** | The middle 95 % of the bootstrap results: the range of plausible values. |
| **Holm correction** | An adjustment of p-values when several tests are run together, to limit false alarms. |
| **Top 10 % capture** | Share of all walls found among the 10 % of runners with the highest predicted risk (chance = 10 %). |
| **D33** | The decision, taken after seeing the results, to also report the top 10 % of test scores. |
| **Spearman's ρ** | A correlation based on ranks, from −1 to 1. |
| **Leave-one-out** | Recomputing a result once per edition, each time without that edition, to see whether one edition drives it. |
| **D34** | Descriptive follow-ups decided after seeing the results (heat by edition, hills, overlap of flagged runners). |
| **Net benefit / decision curve** | Walls correctly flagged minus false alarms weighted by their cost, across thresholds. |
| **SHAP** | A method that splits a prediction into contributions of each variable. |
| **Exploratory** | Analysed without a pre-set hypothesis or correction: describes, does not prove. |
| **Robustness analysis** | The same comparison redone after changing one choice (a variable, a race, a definition) to see whether the conclusion depends on it. |
| **R1–R9, D35** | The pre-specified robustness variations of the analysis plan (§8); D35 fixed their exact settings before training. |
| **Monotone constraint** | A rule forcing a model's risk to only rise (never fall) when one variable rises. |
| **D36** | Subgroup analyses (sex, age band, speed decile, race) decided after seeing the results; descriptive. |
| **Lift over chance** | PR-AUC divided by the prevalence: how many times better than a random ranking (1 = chance). |
| **D37** | Three checks decided after the independent review (H2 without 2020, H2 without the whole-field inputs, reduced model for H1); post hoc. |
| **Retrospective analysis** | Scores computed after the race, with inputs (the whole field's 20 km splits) that are not all known when a given runner passes 20 km. |
| **Residual intercept / slope ratio** | A subgroup's calibration intercept minus, and slope divided by, the model's values on all test runners (D36 addendum). |

*Source of every table: `outputs/tables/test_*.csv` (written by `python -m wall.evaluate_test` and
`python -m wall.evaluate_d33` and `python -m wall.evaluate_d34`; report `research/modelling/test_report.md`);
robustness and subgroups: `outputs/tables/rob_*.csv` and `test_d36_*.csv` (`python -m wall.evaluate_robustness`,
`wall.subgroups`, `wall.calibration_d36`; report `research/modelling/robustness_report.md`). Data: Pace Notes release, A. Kam,
CC BY 4.0, DOI 10.6084/m9.figshare.34858428.v3. Smyth, B. (2021), PLOS ONE 16(5): e0251513.*
""")

out = root / "notebooks" / "02_results.ipynb"
problems = write_notebook(cells, out, execute="--execute" in sys.argv[1:])
print(out, len(cells), "cells", "| check_notebook:", problems or "clean")
sys.exit(1 if problems else 0)
