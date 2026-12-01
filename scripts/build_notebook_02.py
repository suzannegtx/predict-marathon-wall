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

**The question.** At the 20 km mark of a marathon, can we estimate each runner's risk of a severe slowdown after
30 km ("hitting the wall")? Notebook `00_feasibility` checked the data and the definitions; notebook
`01_validation` trained the models and checked them on 2021–2022. This notebook gives the **final answer**: the
frozen models are judged, once, on races they have never seen.

**The data.** Results with 5 km split times from the Pace Notes public release (A. Kam, licence CC BY 4.0,
DOI [10.6084/m9.figshare.34858428.v3](https://doi.org/10.6084/m9.figshare.34858428.v3)). The **test years** are
2023–2026: 25 editions of eight large city marathons, **784,267 finishers** (New York 2026 is left out because its
start temperature is missing). We also check the models on **18 editions of 11 other races** (315,356 finishers).

**What you will see.**
1. The test set, and the rules of this single evaluation.
2. Two different questions: *ranking* runners and predicting the right *level* of risk.
3. The four pre-registered tests and their verdicts.
4. What the gain means in plain words: how many walls the "top 10 % at risk" contain.
5. The level of risk: calibration, and what happens on days hotter than any training race.
6. Other results, explored without a pre-set hypothesis (flexible model, other races, decision curves).
7. What the models rely on — and why that must be read with care.
8. Limits, conclusion and glossary.

**How to read it.** Each section starts with what we do and why. Each table or figure is followed by a box
*"What this shows"*: what the result means, and what it does not allow us to conclude. Technical terms are defined
at first use and collected in a glossary at the end.

**Ground rules.** Every model was frozen (git tag `p06-models-frozen`, file fingerprints in a manifest) before a
single test row was read, and the test set was scored **once**, by one deterministic program run twice with
identical results. The study is **predictive, not causal**: a high risk for some runners does not show that
running differently would change the outcome, and nothing here is training or pacing advice. Only aggregates are
shown: no individual runner, groups of fewer than 10 runners hidden. The notebook only reads tables already
computed (`outputs/tables/test_*.csv`), so it runs in seconds.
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
              "wall_v2": "wall_v2 (sudden collapse vs peers)"}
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
> **What this shows.** 24.7 % of the 784,267 test finishers hit the Smyth wall and 4.0 % the stricter `wall_v2`.
> The Smyth rate is **lower than in the training years (31.4 %) and in validation (31.8 %)**; the `wall_v2` rate is
> the same as before (3.9–4.0 %). One test runner in three (261,100) has an earlier marathon in the data. These
> are finishers only: runners who collapsed and dropped out are not in the data, so these rates are not the
> rate of the wall among starters.
""")

# ------------------------------------------------------------------ 2. ranking vs level
md(r"""
## 2. Two different questions: ranking runners, and the level of risk

A risk model can be right in two different ways, and the rest of the notebook keeps them apart.

1. **Ranking: who is more at risk than whom?** If we sort runners by predicted risk at 20 km, do those who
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
- **H1 — do race-day splits help?** Does **M1** (a *logistic regression*: a model that adds up the effects of
  the variables on the log-odds of a wall) using the first 20 km of the race rank runners better than **B1**, a
  baseline that only knows who the runner is (sex, age band, speed group of the field) and the race?
- **H2 — does a runner's past help?** Among runners with an earlier marathon, does **M1-H** (M1 plus history:
  earlier finishes and earlier walls) rank better than M1?

**How.** For each test, the difference in PR-AUC (Δ) between the two models. Its uncertainty comes from a
**cluster bootstrap**: 2,000 times, we draw 25 editions at random with replacement and recompute both models on
the same draw; the middle 95 % of the 2,000 differences is the **95 % confidence interval** (CI). The p-value is
twice the share of draws where the difference is zero or negative. Four tests run together raise the chance of a
false alarm, so the p-values are corrected by the **Holm** method. A test is *supported* when the corrected
p-value is below 0.05 and Δ is positive.

**What we expect.** If the splits carry information, H1 should show a clear gain; history is a smaller piece of
information, so H2 should show a smaller gain, if any.
""")
md("We read the confirmatory table written by `wall.evaluate_test` and keep the columns of the verdict.")
code(r"""
conf = table("test_confirmatory")
v = conf.assign(**{
    "Comparison": conf.model + " vs " + conf.reference,
    "95 % CI": [f"[{a:.3f}, {b:.3f}]" for a, b in zip(conf.delta_pr_ci_low, conf.delta_pr_ci_high)],
    "Holm p": ["< 0.001" if p == 0 else f"{p:.3f}" for p in conf.p_holm],   # 0 = no draw with Δ <= 0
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
ax.set_title("Pre-registered tests on the test years 2023–2026 (all four supported after Holm correction)",
             fontsize=11, loc="left")
fig.tight_layout()
""")
md(r"""
> **What this shows.** **All four tests are supported.** Race-day splits beat the runner's profile by a wide
> margin: PR-AUC 0.470 vs 0.351 for `wall_smyth30` (Δ +0.119, 95 % CI 0.076 to 0.175) and 0.110 vs 0.065 for
> `wall_v2` (Δ +0.045, 0.037 to 0.053). History adds a small but consistent gain among runners with an earlier
> marathon: +0.028 (0.018 to 0.043) and +0.024 (0.020 to 0.029). In none of the 2,000 draws was any of the four
> differences zero or negative. Measured against chance, M1's PR-AUC is **1.9 times** the prevalence for
> `wall_smyth30` and **2.75 times** for `wall_v2`: useful, far from certain. These tests are about *ranking*;
> they say nothing about the level of risk (section 5), and they do not show *why* some runners hit the wall.
""")

# ------------------------------------------------------------------ 4. effect sizes
md(r"""
## 4. The gain in plain words: what the "top 10 % at risk" contain

A difference in PR-AUC is hard to picture. A simpler question: **if we flag the 10 % of runners with the highest
predicted risk at 20 km, what share of all the walls do they contain?** By chance, 10 %.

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
fig.suptitle("Walls captured by the 10 % of test runners with the highest predicted risk (D33, post-hoc; 95 % bootstrap intervals)",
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
> 16 % and 17 %: at equal effort, the race-day splits add **+6.7 points** for `wall_smyth30` (95 % CI 3.7 to 10.3)
> and **+14.7 points** for `wall_v2` (12.4 to 16.8). With history, the top 10 % contain 25 % and 35 % of the
> walls (+1.3 and +4.8 points over M1). The flexible LightGBM models do a little better still (24–27 % and
> 31–36 %). Drift alone at 20 km (B2) captures 20 % and 14 %. This D33 analysis was chosen after seeing the
> results; it is descriptive and does not replace the pre-registered tests. Even the best model leaves 64 % to
> 77 % of the walls outside its top 10 %: most walls are not foreseeable at 20 km from these data.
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
fig.suptitle("Calibration on the test years 2023–2026 (each point: one tenth of the 784,267 runners)", fontsize=11)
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
> ranking and level are different qualities. The peer-relative label `wall_v2`, which compares each runner with
> runners of the same race, kept a stable level across years; the absolute Smyth label did not.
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
> **What this shows.** Inside the training range, the models' level does not drift with temperature: ρ ≈ 0 for M1
> and M2 before Platt (0.15 for M2 after Platt, not significant), whereas the average-rate model B0, which
> ignores conditions, has ρ = 0.49 (`wall_smyth30`) and 0.59 (`wall_v2`): warm days have more walls, and the
> models account for it. **Beyond the range, they fail**: on Berlin 2025 they predict about **twice too many**
> Smyth walls (O/E 0.45 for M1, 0.53 for M2 after Platt) and about 30–40 % too many `wall_v2` (O/E 0.71–0.78). The two hot
> external editions show the same pattern (O/E 0.46–0.62 for `wall_smyth30`). One edition per case is far too
> little to say why; the safe reading is that **the models should not be trusted on days warmer than those they
> learnt from**. Whether runners adapt their pace on very hot days cannot be told from these data.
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
> comparing runners with their peers removes most of the heat effect is not confirmed on the test years. With 25
> editions, it is reported as such, not as a new finding.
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
25–35 km, New York 20–25 km and 35–40 km) than on the same stretch of flat races. An absolute definition should be
fooled by hills (a slow uphill segment looks like a wall); a definition relative to peers on the same course
should not. The ratio compares the share of walls starting on the climb with the mean share on that segment in
flat races (1 = no hill effect). Marine Corps, the third hilly course, has no test edition.
""")
md("We read the training-vs-test comparison (written by `wall.evaluate_d34`, D34).")
code(r"""
table("test_d34_course")
""")
md(r"""
> **What this shows.** The hill pattern replicates. For the absolute labels, walls start more often on Boston's
> 30–35 km climb than on the same stretch of flat races (`wall_smyth30` ratio 1.26 in training, 1.44 in test) and
> on New York's 20–25 km bridge (`wall_smyth20` 2.90 and 3.11). For `wall_v2`, which compares runners with peers on
> the same course, the ratios stay close to or below 1 in both periods (0.74–0.98 in training, 0.79–1.03 in test). On New York's
> 35–40 km stretch every label is below 1 in both periods. The
> only "not replicated" line, `wall_v2` on Boston 30–35 km, goes from 0.98 to 1.03: both values mean "no hill
> effect", so the rule flags it but the substance is unchanged. "not applicable" marks segments where the label cannot start.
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
> `wall_smyth30` it adds +0.021 (just above the 0.02 line, 95 % CI 0.007 to 0.029) and +0.033 with history. Most
> of the predictive information is captured by the simpler, more transparent model.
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
fig.suptitle("Decision curves on the test years, all runners", fontsize=11)
fig.tight_layout()
""")
md("We summarise each curve: thresholds where the model beats both default strategies, and where it beats B1.")
code(r"""
decision_summary(dc)
""")
md(r"""
> **What this shows.** M2 beats both default strategies at every threshold of the grid (5–60 % for
> `wall_smyth30`, 1–20 % for `wall_v2`), and M1 at almost every one; the profile baseline B1 is useful only on a
> narrow range. This says the scores could support a flag *if* flagging had some benefit; it does not say what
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

> **What the whole section shows.** The two models rank runners about equally well (PR-AUC 0.470 vs 0.491 for
> `wall_smyth30`, 0.110 vs 0.115 for `wall_v2`) and flag mostly the same runners, but they **do not tell the same
> story**. For `wall_smyth30` the block rankings
> barely agree (ρ = 0.20): demographics come first for M1, pacing for M2. For `wall_v2` they agree more (ρ =
> 0.70, demographics first for both), yet 5 of 11 continuous variables change direction between the models,
> among them the 5–10 km and 15–20 km paces. The variables are strongly linked to each other (four paces of the
> same runner), so a model can lean on one or another and predict as well. **The models agree on *who* is at risk
> more than on *why***. These numbers describe what each model uses; they are not causes, and they must not be
> read as "running the second 5 km slower would lower your risk".
""")

# ------------------------------------------------------------------ 8. limits, conclusion
md(r"""
## 8. Limits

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
- **Prediction is not prevention.** Observational data: nothing here shows that changing pace, training or
  anything else would change the outcome.
""")
md(r"""
## Conclusion

- **Can you see the wall coming at 20 km?** Partly. All four pre-registered tests are supported: race-day splits
  rank runners much better than their profile (H1), and an earlier marathon adds a little (H2).
- **In plain words:** the 10 % of runners judged most at risk at 20 km contain about **23 % of the Smyth walls**
  and **32 % of the sudden collapses** (`wall_v2`), against 10 % by chance (25 % and 35 % with history). Most walls remain
  unforeseeable from these data.
- **Ranking is not level.** The models rank well but over-estimate the Smyth wall in 2023–2026 (about 8–9 % fewer
  walls than predicted), and fail on days hotter than any training race (about twice too many predicted in Berlin
  2025). The peer-relative label kept a stable level over time.
- **A label check did not replicate:** on the test editions, `wall_v2` is as heat-related as the Smyth wall, and
  no single edition carries this. The hill check did replicate: `wall_v2` is not fooled by climbs.
- **Two equally good models flag mostly the same runners (82–84 % of their top 10 % in common) but explain them
  differently**; feature importance is not an explanation of the wall.
- Robustness analyses (pre-registered variations of the sample and of the models) come next.
""")
md(r"""
## Glossary

| Term | Meaning |
|---|---|
| **Edition** | One race in one year (e.g. Berlin 2025). |
| **Training / validation / test** | Years used to fit the models (≤ 2019), to recalibrate and check them (2021–2022), and to judge them once (2023–2026). |
| **Frozen model** | A model whose files and settings were fixed and fingerprinted before the test years were opened. |
| **Prevalence** | Share of runners who hit the wall. |
| **`wall_smyth30`** | At least one 5 km segment after 30 km run ≥ 25 % slower than the 5–20 km pace (Smyth, 2021). |
| **`wall_v2`** | A sudden, sustained slowdown starting between 25 and 40 km, ≥ 25 % worse than runners of similar speed in the same race. |
| **B0, B1, B2** | Baselines: average rate; runner profile and race; drift between 5–10 and 15–20 km alone. |
| **M1 / M1-H** | Logistic regression on what is known at 20 km / plus the runner's earlier marathons. |
| **M2 / M2-H** | LightGBM (many small decision trees) on the same information / plus history. |
| **Logistic regression** | A model that adds up the effects of the variables on the log-odds of an event. |
| **PR-AUC** | Area under the precision–recall curve (average precision); a random score gets the prevalence. |
| **ROC-AUC** | Probability that a runner who hit the wall gets a higher risk than one who did not (0.5 = chance). |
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

*Source of every table: `outputs/tables/test_*.csv` (written by `python -m wall.evaluate_test` and
`python -m wall.evaluate_d33` and `python -m wall.evaluate_d34`; report `research/modelling/test_report.md`). Data: Pace Notes release, A. Kam,
CC BY 4.0, DOI 10.6084/m9.figshare.34858428.v3. Smyth, B. (2021), PLOS ONE 16(5): e0251513.*
""")

out = root / "notebooks" / "02_results.ipynb"
problems = write_notebook(cells, out, execute="--execute" in sys.argv[1:])
print(out, len(cells), "cells", "| check_notebook:", problems or "clean")
sys.exit(1 if problems else 0)
