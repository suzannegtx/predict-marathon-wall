"""Builds notebooks/01_validation.ipynb from the cells below.

Usage (from the repository root, with the package installed):
    python scripts/build_notebook_01.py              # write the cells only
    python scripts/build_notebook_01.py --execute    # write, run in place, then check the saved outputs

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
# Can we predict hitting the marathon wall? — 01. Training and validation of the models

*Beyond the Numbers — Project 06*

*Wording updated on 2026-12-01 after the independent review; no number changed.*

**The question.** Using information recorded up to 20 km, evaluated retrospectively on finishers, can we
estimate each runner's risk of a severe late slowdown ("hitting the wall")? The previous notebook (`00_feasibility`) checked that the data and the definitions
are sound. This one shows the models we trained and how they behave on years they did not see during training.

**The data.** Results with 5 km split times of nine large marathons from the Pace Notes public release
(A. Kam, licence CC BY 4.0, DOI [10.6084/m9.figshare.34858428.v3](https://doi.org/10.6084/m9.figshare.34858428.v3)).
The models were **trained on races up to 2019** and are **checked here on the 2021 and 2022 editions** (the
*validation* years: 14 editions, 279,117 race results). The 2023–2026 editions, the *test* years, are still locked:
they will be opened after the models are frozen, in one frozen evaluation replayed once for determinism, in a
separate notebook.

**What you will see.**
1. How the data are split, and why.
2. The models, from the simplest baseline to gradient-boosted trees, and why we compare them.
3. The metrics, and what a "30 % risk" means.
4. A safety check against data leakage.
5. How well each model ranks runners (precision–recall and ROC curves).
6. Whether the predicted risks match the observed frequencies (calibration), before and after a correction
   called Platt scaling.
7. The "top 10 % risk" thresholds, how a coach could use them, and what they capture.
8. Whether the models transfer to a race they never saw (leave-one-race-out).
9. The computing time of each model.

**How to read it.** Each section starts with what we do and why. Each table or figure is followed by a box
*"What this shows"*: what the result means, and what it does not allow us to conclude. Technical terms are defined
at first use and collected in a glossary at the end.

**Ground rules.** The validation results describe the models; they are **not the final verdict**: the
pre-registered tests (H1, H2) will be run on the test years in one frozen evaluation, replayed once for
determinism. Only aggregates are shown: no individual runner,
groups of fewer than 10 runners hidden. The notebook only reads tables already computed by
`python -m wall.run_validation` (`outputs/tables/`), so it runs in seconds.
""")

md(r"""
## Setup

We load the plotting library and `table()` from `src/wall/nb.py`, which reads one aggregated table of
`outputs/tables/`. Each model keeps the same colour in every figure; the line style separates the baselines
(dashed or dotted) from the models, and the models with history (solid) from those without (dashed).
""")
code(r"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from wall.nb import table              # reads one aggregated CSV of outputs/tables/
from wall.config import project_path   # resolves paths inside the repository

BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919"
STYLE = {  # model -> (colour, line style, label in legends)
    "B1": (GREY, "--", "B1 demographic baseline"),
    "B2": (AQUA, ":", "B2 drift alone"),
    "M1": (BLUE, "-", "M1 logistic regression"),
    "M2": (ORANGE, "-", "M2 LightGBM"),
    "M1-H": (BLUE, "-", "M1-H logistic + history"),
    "M2-H": (ORANGE, "-", "M2-H LightGBM + history"),
}
LABEL_NAME = {"wall_smyth30": "wall_smyth30 (Smyth wall after 30 km)",
              "wall_v2": "wall_v2 (abrupt late slowdown relative to peers)"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "font.size": 10})
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
""")

# ------------------------------------------------------------------ 1. split
md(r"""
## 1. How the data are split, and why

**Three periods.** A model is only useful if it works on races that have not happened yet. So we split by
**time**: the models learn from editions up to 2019 (*training*, where their settings are also chosen), are checked and recalibrated on 2021–2022
(*validation*), and will be judged on 2023–2026 (*test*) in one frozen evaluation, replayed once for determinism. 2020 had almost no mass races.

**Why not a random split?** In a random split, runners of the same race would sit on both sides: the model
could learn that day's weather or course from some runners and "predict" the others. That would flatter the
model. Splitting by edition (one race in one year) and by year avoids this. Inside the training years, model
settings are chosen by *GroupKFold*: the training editions are divided into 5 groups, and the runners of each
group are predicted by a model fitted on the runners of the other 4. An analogy: to judge a weather forecaster,
you test them on days they have not seen, not on random hours of days they already know.

**A limit of these folds.** The history variables (earlier marathons of a runner, including whether they hit the
wall there) were built once, before the editions were split into folds. So a runner in a fitting fold can carry,
as history, the outcome of an earlier race that belongs to a held-out edition. These are strictly earlier
results, but it means the held-out editions are not fully isolated from the fit. The effect on the choice of
settings is probably small (it only concerns the history models and the previous-wall variables), and there is
none on the test years: 2023–2026 outcomes never enter any fit, and the test years are judged separately.

**Data leakage and the guard.** *Data leakage* means using, by mistake, information that would not be available
at prediction time (here: anything after 20 km). Every input variable declares the kilometre at which it becomes
known, and an automated test fails if any is beyond 20 km. The test years are locked by code
(`src/wall/guard.py`): the loader refuses to return them until the models are frozen with a git tag and their
file fingerprints match a manifest.

**What we expect.** A validation sample of 14 editions; about a third of the runners meet the Smyth wall, about
4 % the stricter `wall_v2`.
""")
md("We read the number of validation runners and walls from the metrics table (the B0 rows carry the counts).")
code(r"""
m = table("validation_metrics")
counts = (m[(m.model == "B0")][["label", "population", "n", "positives", "prevalence"]]
          .rename(columns={"label": "Label", "population": "Runners", "n": "Runners (n)",
                           "positives": "Walls", "prevalence": "Prevalence"}))
counts["Runners"] = counts["Runners"].map({"all": "all validation runners",
                                           "history": "with an earlier linked marathon"})
counts
""")
md(r"""
> **What this shows.** The validation years hold 279,117 race results. 31.8 % hit the Smyth wall and 3.9 % the stricter
> `wall_v2`, close to the training rates (31.4 % and 3.9 %). 91,401 of them (33 %) have an earlier marathon
> linked to them in the data, which is what the "history" models need. These are finishers only: runners who
> collapsed and dropped out are not in the data.
""")

# ------------------------------------------------------------------ 2. models
md(r"""
## 2. The models, and why we compare them

We compare a ladder of models, from "no information" to flexible machine learning. Each step answers a question:
*does this extra information or flexibility improve the prediction?* All models use only information recorded up
to 20 km or known before the start (split paces, sex, age band, race, start temperature), plus two summaries of
the whole field's first 20 km (the runner's rank and the field's median drift). Those are computed after the
race, and every model is evaluated on finishers: the evaluation is retrospective, not a live prediction at the
20 km crossing.

| Model | What it does | Why it is here |
|---|---|---|
| **B0** prevalence | Gives every runner the same risk: the training wall rate. | The floor: what you know without looking at the runner. |
| **B1** demographic baseline | Looks up the training wall rate of runners of the same sex, age band and 20 km time decile within their race. | What a simple table of "people like you" gives, without any pacing detail. |
| **B2** drift | Uses the slowdown between 5–10 km and 15–20 km directly as a risk score. No fitting. | The rule of thumb a runner can apply on the course: "am I already slowing down?" |
| **M1** logistic regression | Adds up the effects of each variable on the log-odds of a wall; smooth curves (*natural splines*) let a variable have a non-straight effect. A small penalty keeps the effects from over-fitting. | Transparent and well understood: each effect can be read. |
| **M1-H** | M1 plus the runner's history (best and previous marathon times, earlier walls, number of earlier marathons). | Does knowing the runner's past help? (H2) |
| **M2** LightGBM | Gradient-boosted decision trees: hundreds of small trees, each correcting the errors of the previous ones. Captures interactions without being told. | Does a flexible model beat the transparent one? (H3) |
| **M2-H** | M2 plus history. | Same question with history. |
| **M3** quantile LightGBM | Predicts the slowdown after 30 km itself (the severity *S*), as quantiles: the 50 %, 75 %, 90 % and 95 % levels. | A full picture of how bad the slowdown could be, not just yes/no. |

**How the settings were chosen (on training years only).** For M1, the penalty strength C was chosen among
{0.01, 0.1, 1, 10} by GroupKFold. For M2, 20 random combinations of tree settings were tried, each with
*early stopping* (stop adding trees when the held-out error stops improving), and the best combination was refitted
on all training runners. The table below shows the result.
""")
md("We read the selected settings of M1 / M1-H (penalty C) and of M2 / M2-H / M3 (tree settings and number of trees).")
code(r"""
s1 = table("model_selection_m1")
s1 = s1[s1.selected][["model", "label", "C", "cv_mean_log_loss", "n_rows"]]
s1.columns = ["Model", "Label", "Selected C", "Held-out log loss (mean of 5 folds)", "Training runners"]
s1
""")
code(r"""
s2 = table("model_selection_lgb")[["model", "label", "num_leaves", "min_child_samples", "feature_fraction",
                                     "lambda_l2", "n_trees", "cv_log_loss_selected", "cv_log_loss_worst", "n_rows"]]
s2.columns = ["Model", "Label", "Leaves per tree", "Min. runners per leaf", "Share of features per tree",
              "L2 penalty", "Trees", "Held-out log loss (best config)", "Held-out log loss (worst config)",
              "Training runners"]
s2
""")
md(r"""
> **What this shows.** The choice of settings matters very little: for M1 the four penalties differ by less than
> 0.0003 in log loss, and for M2 the best and worst of 20 configurations differ by 0.0015 at most. With about two
> million training runners, the models are limited by the information recorded up to 20 km, not by their
> settings. This does not say which model is better on new years. That is the next sections.
""")

# ------------------------------------------------------------------ 3. metrics
md(r"""
## 3. How we measure a prediction

A model gives each runner a risk between 0 and 1. We judge it on two separate qualities.

**Ranking (discrimination): are the runners who hit the wall given higher risks?**
- **PR-AUC** (area under the precision–recall curve). Sort runners from highest to lowest risk and walk down the
  list. *Recall* is the share of all walls found so far; *precision* is the share of walls among the runners
  flagged so far. PR-AUC averages the precision over all recall levels. A score that ranks at random gets, on average, the
  **prevalence** (the chance benchmark; a poor ranking can fall slightly below it) (e.g. 0.039 for `wall_v2`), a perfect one gets 1. It focuses on the walls, which is why it suits
  rare events: with 4 % of walls, a model can look good on other metrics just by ranking the 96 % of non-walls
  well. **Always read it next to the prevalence.**
- **ROC-AUC**: the probability that a randomly chosen runner who hit the wall gets a higher risk than one who did
  not (0.5 = coin toss, 1 = perfect).

**Honesty of the numbers (calibration): does "30 % risk" mean 30 %?** Among all runners given a risk of about
30 %, about 30 % should hit the wall. We measure it with:
- **calibration slope**: 1 is ideal; below 1 the predictions are too extreme (too spread), above 1 too timid;
- **calibration intercept**: 0 is ideal; below 0 the risks are too high on average, above 0 too low;
- **O/E**: observed walls divided by expected walls (sum of the risks); 1 is ideal.
The plan calls a calibration "acceptable" when the slope is between 0.8 and 1.2 and |intercept| < 0.1.

**Overall error.** The **Brier score** (mean squared difference between risk and outcome) and the **log loss**
(which punishes confident mistakes heavily) combine ranking and calibration; lower is better.
""")

# ------------------------------------------------------------------ 4. leakage
md(r"""
## 4. Safety check: the leakage alarm

**What we check.** At 20 km, predicting a collapse after 30 km is genuinely hard. If a model scored almost
perfectly, the most likely explanation would be a leak, not genius. The plan fixed an alarm before any predictive
performance was measured on the real labels: **a validation PR-AUC above 0.90 or a ROC-AUC above 0.95, for any model, stops everything until an audit.**

**What we expect.** Values well below the thresholds.
""")
md("We list the highest PR-AUC and ROC-AUC on validation over every model scored, including the threshold-surface models (H5).")
code(r"""
h5 = table("validation_h5_alarm")
allm = pd.concat([m[["model", "label", "population", "stage", "prevalence", "pr_auc", "roc_auc", "leakage_alarm"]],
                  h5.assign(population="all", stage="raw")[["model", "label", "population", "stage", "prevalence",
                                                           "pr_auc", "roc_auc", "leakage_alarm"]]],
                 ignore_index=True)
print(f"models x labels checked: {len(allm)}; alarms: {int(allm.leakage_alarm.sum())}")
print("thresholds of the plan: PR-AUC > 0.90 or ROC-AUC > 0.95")
allm.sort_values("pr_auc", ascending=False).head(5)
""")
md(r"""
> **What this shows.** No model triggers the alarm. The highest PR-AUC (0.874) belongs to a threshold-surface
> variant where 69 % of runners count as "walls" (a 10 % slowdown over 5 km). A PR-AUC can never be lower than the
> prevalence, so a high value there is expected. The highest ROC-AUC is 0.775. The absence of an alarm does not
> prove there is no leak. The feature-availability test and the locked test years are the other two safeguards.
""")

# ------------------------------------------------------------------ 5. ranking
md(r"""
## 5. Ranking: precision–recall and ROC curves

**What we do.** For each label, we draw the precision–recall curve and the ROC curve of the baselines B1 and B2
and of the models M1 and M2 on all validation runners. A curve higher up (PR) or further to the top-left (ROC) is
better. The dashed horizontal line on the PR panel is the prevalence: the precision of a random guess.

**Why.** The confirmatory test H1 asks whether M1 ranks better than the demographic baseline B1. Here we preview
the answer on validation years. The verdict will come from the test years.

**What we expect.** Models above baselines, and a much lower PR curve for `wall_v2`, which is rarer.
""")
md("We read the down-sampled curve points (each point aggregates every runner above a risk threshold; points with fewer than 10 flagged runners were dropped when the table was made).")
code(r"""
curves = table("validation_curves")
prev = m[(m.model == "B0") & (m.population == "all")].set_index("label")["prevalence"]

def pick(model, label, population):
    stage = {"B2": "score", "M2": "platt", "M2-H": "platt"}.get(model, "raw")
    c = curves[(curves.model == model) & (curves.label == label) & (curves.population == population)
               & (curves.stage == stage)]
    return c.sort_values("flagged")

fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
for i, lab in enumerate(["wall_smyth30", "wall_v2"]):
    for mod in ["B1", "B2", "M1", "M2"]:
        c, (col, ls, name) = pick(mod, lab, "all"), STYLE[mod]
        axes[i, 0].plot(c.recall, c.precision, color=col, ls=ls, lw=2, label=name)
        axes[i, 1].plot(c.fpr, c.tpr, color=col, ls=ls, lw=2, label=name)
    axes[i, 0].axhline(prev[lab], color=INK, ls="--", lw=0.8, label=f"random guess (prevalence {prev[lab]:.3f})")
    axes[i, 1].plot([0, 1], [0, 1], color=INK, ls="--", lw=0.8, label="random guess")
    axes[i, 0].set(title=f"Precision–recall, {LABEL_NAME[lab]}", xlabel="Recall (share of walls found)",
                   ylabel="Precision (share of flagged runners who hit the wall)", xlim=(0, 1),
                   ylim=(0, 1 if lab == "wall_smyth30" else 0.65))
    axes[i, 1].set(title=f"ROC, {LABEL_NAME[lab]}", xlabel="False-positive rate (share of non-walls flagged)",
                   ylabel="True-positive rate (= recall)", xlim=(0, 1), ylim=(0, 1))
    axes[i, 0].legend(loc="upper right", fontsize=8)
axes[0, 1].legend(loc="lower right", fontsize=8)
fig.suptitle("Ranking finishers using information up to 20 km — validation editions 2021–2022 (279,117 race results)",
             fontsize=11)
fig.tight_layout()
""")
md("We put the numbers behind the curves in one table per label (all validation runners).")
code(r"""
keep = ["model", "stage", "prevalence", "pr_auc", "roc_auc", "brier", "log_loss",
        "calibration_slope", "calibration_intercept", "observed_expected"]
show = m[(m.population == "all") & m.model.isin(["B0", "B1", "B2", "M1", "M2"])]
for lab in ["wall_smyth30", "wall_v2"]:
    print(LABEL_NAME[lab])
    display(show[show.label == lab][keep].set_index(["model", "stage"]))
""")
md(r"""
> **What this shows.** For `wall_smyth30`, M1 reaches a PR-AUC of 0.554 and M2 0.580, against 0.423 for the
> demographic baseline B1, 0.484 for drift alone (B2), and 0.318 for a random guess. For `wall_v2`, the models
> reach about 0.105, 2.7 times the prevalence of 0.039, against 0.065 for B1. Drift alone (B2, 0.046) is close
> to useless for it, because `wall_v2` already compares each runner with peers who ran the first 20 km alike.
> M2's lead over M1 is small: 0.025 and 0.002. This is one validation period; it is not the H1 or H3 test,
> and it says nothing about *why* some runners collapse.
""")

md(r"""
### The same comparison for runners with a marathon history

**What we do.** For the 91,401 validation race results with an earlier linked marathon, we compare the cold-start
models (M1, M2: dashed) with the models that also know the runner's past (M1-H, M2-H: solid).

**Why.** This previews H2: does history improve the prediction for the same runners?
""")
md("We draw the precision–recall curves of the four models on runners with history.")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
prev_h = m[(m.model == "B0") & (m.population == "history")].set_index("label")["prevalence"]
for ax, lab in zip(axes, ["wall_smyth30", "wall_v2"]):
    for mod, ls in [("M1", "--"), ("M2", "--"), ("M1-H", "-"), ("M2-H", "-")]:
        c, (col, _, name) = pick(mod, lab, "history"), STYLE[mod]
        if mod in ("M1", "M2"):
            name = name + " (no history)"
        ax.plot(c.recall, c.precision, color=col, ls=ls, lw=2, label=name)
    ax.axhline(prev_h[lab], color=INK, ls="--", lw=0.8, label=f"random guess (prevalence {prev_h[lab]:.3f})")
    ax.set(title=LABEL_NAME[lab], xlabel="Recall (share of walls found)", ylabel="Precision", xlim=(0, 1),
           ylim=(0, 1 if lab == "wall_smyth30" else 0.55))
    ax.legend(loc="upper right", fontsize=8)
fig.suptitle("Precision–recall with and without history — validation finishers with an earlier marathon (91,401 race results)",
             fontsize=11)
fig.tight_layout()
""")
code(r"""
hist = m[(m.population == "history") & m.model.isin(["M1", "M1-H", "M2", "M2-H"])
         & m.stage.isin(["raw", "platt"])]
hist = hist[~((hist.model == "M2-H") & (hist.stage == "raw"))]
hist.pivot_table(index="model", columns="label", values="pr_auc").loc[["M1", "M1-H", "M2", "M2-H"]]
""")
md(r"""
> **What this shows.** History helps a little: on the same runners, the PR-AUC rises from 0.532 (M1) to 0.550
> (M1-H) for `wall_smyth30`, and from 0.086 to 0.103 for `wall_v2`. That is a relative gain of about 20 % on the
> rarer label. With LightGBM, the gains are similar (0.554 → 0.583 and 0.088 → 0.110). These are validation
> numbers without confidence intervals: H2 will be tested on the test years with an edition bootstrap.
""")

# ------------------------------------------------------------------ 6. calibration
md(r"""
## 6. Does "30 % risk" mean 30 %? Calibration, before and after Platt scaling

**What we do.** We sort validation runners into ten equal groups by predicted risk, and plot the average
predicted risk of each group against the share who actually hit the wall. A perfectly calibrated model sits on
the diagonal.

**Platt scaling.** The tree model M2 is known to produce risks that can be slightly too extreme. The plan
corrects M2 and M2-H (not M1, M1-H or B1) with *Platt scaling*: a small logistic regression on validation runners
that maps the model's risk *p* to `1 / (1 + exp(−(a + b · logit p)))`. It is a monotone correction: it changes
the *values* of the risks, never their *order*, so PR-AUC and ROC-AUC are unchanged. Because the correction is
fitted on the validation runners, checking it on the same runners would be circular (it would be perfect by
construction). So the "after Platt" curves below are **cross-edition**: each validation edition is corrected
with parameters fitted on the 13 others. This cross-edition check is an extra diagnostic, not part of the
pre-registered plan. The official correction, frozen with the models and applied to the test years, is the
one fitted on all validation editions.

**What we expect.** M2 a little too spread before Platt, close to the diagonal after.
""")
md("We read the binned calibration table and draw M1, M2 before Platt and M2 after Platt (cross-edition), for both labels.")
code(r"""
bins = table("validation_calibration_bins")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
series = [("M1", "raw", BLUE, "-", "o", "M1 (not recalibrated)"),
          ("M2", "raw", ORANGE, "--", "s", "M2 before Platt"),
          ("M2", "platt_cross_edition", ORANGE, "-", "o", "M2 after Platt (cross-edition)")]
for ax, lab in zip(axes, ["wall_smyth30", "wall_v2"]):
    b = bins[(bins.label == lab) & (bins.population == "all")]
    top = max(b.mean_predicted.max(), b.observed_rate.max()) * 1.05
    ax.plot([0, top], [0, top], color=INK, ls="--", lw=0.8)
    ax.annotate("perfect calibration", (top * 0.97, top * 0.97), ha="right", va="top", fontsize=8, rotation=0)
    for mod, stage, col, ls, mk, name in series:
        x = b[(b.model == mod) & (b.stage == stage)]
        ax.plot(x.mean_predicted, x.observed_rate, color=col, ls=ls, marker=mk, ms=8, lw=2, label=name,
                markeredgecolor="white", markeredgewidth=2)
    ax.set(title=LABEL_NAME[lab], xlabel="Mean predicted risk (tenths of runners)",
           ylabel="Observed share who hit the wall", xlim=(0, top), ylim=(0, top))
axes[0].legend(loc="upper left", fontsize=8)
fig.suptitle("Calibration on validation editions 2021–2022 (each point: one tenth of the finishers, about 27,900)",
             fontsize=11)
fig.tight_layout()
""")
md("We list the calibration slope, intercept and O/E of the models, before and after Platt (the in-sample 'platt' rows are 1, 0 and 1 by construction).")
code(r"""
cal = m[m.population.isin(["all", "history"]) & m.model.isin(["B1", "M1", "M1-H", "M2", "M2-H"])]
cal = cal[~((cal.model == "M2") & (cal.population == "history"))]
cal[["model", "label", "population", "stage", "calibration_slope", "calibration_intercept",
     "observed_expected"]].set_index(["label", "model", "population", "stage"]).sort_index()
""")
code(r"""
platt = table("validation_platt")
platt.columns = ["Model", "Label", "a (intercept)", "b (slope on logit p)"]
platt
""")
md(r"""
> **What this shows.** For `wall_smyth30`, M2 before Platt is too spread (slope 0.78). After the cross-edition
> Platt correction, the slope is 0.86 and the intercept −0.05, inside the plan's "acceptable" band. M1, which
> the plan does not recalibrate, is clearly mis-calibrated on these years for `wall_smyth30`: slope 0.68,
> intercept −0.26, O/E 0.88. Its risks are too high and too spread, M1-H likewise. For `wall_v2`, every model is
> close to the diagonal (slopes 0.91–1.02). A plausible reason for `wall_smyth30` is that its rate depends on the
> race day (weather, course), which shifts from year to year (see section 8). Calibration does not affect the
> PR-AUC comparisons of H1 and H2.
""")

# ------------------------------------------------------------------ 7. thresholds
md(r"""
## 7. Flagging the 10 % most at-risk runners

**What we do.** A coach or a race organiser might act only on the runners with the highest risk at 20 km. The
plan fixes, on validation years, the risk threshold above which 10 % of runners are flagged, for each model.
These thresholds are frozen with the models and applied as such to the test years. We report the share of all
walls that the flagged 10 % contain (*walls captured*) and the share of flagged runners who hit the wall
(*precision*).

**What we expect.** A random 10 % would capture 10 % of the walls; better models capture more.
""")
md("We read the thresholds and plot the share of walls captured by the top 10 % for each model.")
code(r"""
th = table("validation_thresholds")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, lab in zip(axes, ["wall_smyth30", "wall_v2"]):
    x = th[(th.label == lab) & (th.population == "all")]
    names = [STYLE[mo][2] for mo in x.model]
    ax.barh(names, x.walls_captured * 100, color=[STYLE[mo][0] for mo in x.model], height=0.6)
    ax.axvline(10, color=INK, ls="--", lw=0.8)
    ax.set_ylim(len(x) - 0.2, -0.6)
    ax.annotate("random 10 %", (10.5, len(x) - 0.3), fontsize=8, color=INK)
    for yv, v in enumerate(x.walls_captured * 100):
        ax.annotate(f"{v:.1f} %", (v + 0.5, yv), va="center", fontsize=8, color=INK)
    ax.set(title=LABEL_NAME[lab], xlabel="Share of all walls among the flagged 10 % (%)", xlim=(0, 40))
    ax.grid(axis="y", visible=False)
fig.suptitle("Walls captured by flagging the top 10 % predicted risk — validation, all finishers", fontsize=11)
fig.tight_layout()
""")
code(r"""
th[["model", "label", "population", "stage", "threshold", "flagged_share", "walls_captured",
    "precision_flagged"]].set_index(["label", "population", "model"]).sort_index()
""")
md(r"""
> **What this shows.** Flagging the 10 % riskiest runners with M2 captures 21.9 % of `wall_smyth30` walls, with
> 69 % of the flagged runners hitting the wall. For `wall_v2` it captures 30.6 % of walls, but only 12 % of
> flagged runners collapse. Warnings at 20 km would mostly go to runners who finish fine, which matters for any
> practical use. B1 flags slightly more than 10 % because many runners share the same table value. The thresholds
> were computed for all runners and for runners with history. Decision D31: when M1 and M1-H are compared (H2),
> both use the thresholds of runners with history; the H1 comparison uses the thresholds of all runners.
""")

# ------------------------------------------------------------------ 7b. warm editions + M3
md(r"""
### Two warm editions, and the severity model M3

**Warm editions.** The training years never saw a start temperature above 19.1 °C. Two validation editions
are warmer: Chicago 2021 (20.7 °C) and New York 2022 (19.9 °C). The plan reports them separately, because a
tree model cannot extrapolate beyond what it has seen.
""")
md("We read the list of warm editions and the metrics of M1 and M2 on them.")
code(r"""
display(table("validation_temperature_outside_range"))
m[m.population == "temp_outside_training"][["model", "label", "stage", "n", "prevalence", "pr_auc", "roc_auc",
                                             "calibration_slope", "observed_expected"]]
""")
md(r"""
> **What this shows.** On these two warm editions, 43 % of runners met the Smyth wall, against 32 % over all
> validation years. Yet both models over-predicted it: O/E of 0.68 for M1 and 0.84 for M2 (O/E < 1 means fewer
> walls observed than predicted). Both editions are warmer than any training edition, so the models had no data
> at these temperatures. Two editions are too few to measure a temperature effect. The plan studies it on the
> test years (H4a).
>
> *Correction 2026-11-30: an earlier version said "under-predicted", which contradicts O/E = observed / expected.*
""")
md(r"""
**M3, the severity model.** Instead of a yes/no wall, M3 predicts levels of the slowdown after 30 km (*S*, the
pace from 30 km to the finish relative to the 5–20 km pace, minus 1): the level that half of comparable runners
stay below (τ = 0.50), then 75 %, 90 % and 95 %. We check the *coverage*: the share of runners whose actual
slowdown is below the predicted level should be close to τ. The *pinball loss* is the error measure of quantile
models (lower is better).
""")
code(r"""
table("validation_m3").rename(columns={"tau": "Quantile level τ", "n": "Runners", "pinball": "Pinball loss",
                                       "coverage": "Observed share below the predicted level",
                                       "crossing_share": "Share with crossing quantiles"})
""")
md(r"""
> **What this shows.** The predicted levels hold on new years: 53 % of runners stay below the predicted median
> (target 50 %), and 94.5 % stay below the 95 % level. Crossing quantiles (a 90 % level below the 75 % level) are almost absent: a share of
> 0.000004 of the 279,117 race results, consistent with a single runner before sorting. M3 describes a range of plausible slowdowns for comparable runners, not one runner's fate.
""")

# ------------------------------------------------------------------ 8. LORO
md(r"""
## 8. Does a model transfer to a race it has never seen? (leave-one-race-out)

**What we do.** Inside the training years only, we hold out one of the nine races in turn, refit M1 and M2 on the
other eight (without the race variable), and predict the held-out race. We then compare the predicted and observed
number of walls (O/E) in each held-out race.

**Why.** A model used on a new marathon cannot know its course or its usual weather. Hypothesis H4b expects the
peer-normalised label `wall_v2` to transfer better than `wall_smyth30`, because it compares each runner with
others of the same race day. We summarise transfer by the spread of log O/E across races: 0 would mean that
every race is predicted at the right level.

**What we expect.** Similar ranking quality across races; levels off by race, more so for `wall_smyth30`.
""")
md("We plot O/E per held-out race on a log scale (1 = right level), for both labels and both models.")
code(r"""
lr = table("loro_by_race")
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
races = sorted(lr.held_out_race.unique())
for ax, lab in zip(axes, ["wall_smyth30", "wall_v2"]):
    for k, (mod, col, mk) in enumerate([("M1 (LORO)", BLUE, "o"), ("M2 (LORO)", ORANGE, "s")]):
        x = lr[(lr.label == lab) & (lr.model == mod)].set_index("held_out_race").loc[races]
        ax.scatter(x.observed_expected, np.arange(len(races)) + (k - 0.5) * 0.25, color=col, marker=mk, s=60,
                   edgecolor="white", linewidth=2, label=mod.replace(" (LORO)", ""), zorder=3)
    ax.axvline(1, color=INK, ls="--", lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 0.7, 1, 1.4, 2])
    ax.set_xticklabels(["0.5", "0.7", "1", "1.4", "2"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set(title=LABEL_NAME[lab], xlabel="Observed / expected walls (log scale)\n"
           "< 1: too many predicted;  > 1: too few")
    ax.set_yticks(range(len(races)))
    ax.set_yticklabels(races)
    ax.grid(axis="y", visible=False)
axes[0].legend(loc="lower right", fontsize=8)
fig.suptitle("Leave-one-race-out, training years only: predicted vs observed walls in the held-out race",
             fontsize=11)
fig.tight_layout()
""")
code(r"""
ld = table("loro_dispersion")
ld.columns = ["Model", "Label", "Races", "SD of log O/E", "Min log O/E", "Max log O/E",
              "Races with acceptable calibration"]
ld
""")
md(r"""
> **What this shows.** Ranking transfers to an unseen race: ROC-AUC 0.66–0.77, about the same as within races.
> The level does not. Leaving out Boston, M1 predicts too few Smyth walls (O/E 1.8). Leaving out Hamburg, too many
> (O/E 0.68). As H4b expected, the spread of log O/E is smaller for `wall_v2` than for `wall_smyth30` with M1
> (0.27 vs 0.38), and by less with M2 (0.28 vs 0.30), and no race reaches an "acceptable" calibration for
> `wall_smyth30`. This is exploratory (no test attached) and uses training years only. It warns that a risk
> transferred to a new race should be read as a ranking, not as an exact probability.
""")

# ------------------------------------------------------------------ 9. compute
md(r"""
## 9. How long did it take?

**What we do.** All models were trained in one background run on a laptop (10 threads, below-normal priority so
the computer stayed usable), in 573 resumable tasks. We compare the actual computing time of each group of
tasks with the estimate made before the run.
""")
md("We read the compute table and draw actual vs estimated minutes per group.")
code(r"""
comp = table("training_compute")
wall = json.loads(project_path("outputs", "tables", "training_wallclock.json").read_text())
fig, ax = plt.subplots(figsize=(9, 4))
y = np.arange(len(comp))
ax.barh(y - 0.2, comp.compute_seconds / 60, height=0.38, color=BLUE, label="actual")
ax.barh(y + 0.2, comp.estimated_seconds / 60, height=0.38, color=GREY, label="estimated before the run")
ax.set_yticks(y)
ax.set_yticklabels(comp.group)
ax.invert_yaxis()
ax.grid(axis="y", visible=False)
ax.set(xlabel="Computing time (minutes)", title=f"Training time per group of tasks — total "
       f"{wall['compute_seconds'] / 3600:.1f} h of computing over {wall['tasks']} tasks "
       f"({wall['wall_seconds'] / 3600:.1f} h wall-clock)")
ax.legend(loc="lower right")
fig.tight_layout()
""")
md(r"""
> **What this shows.** Training took 4.4 hours. Most of it went to the random search of M2 (2.0 h: 20 settings ×
> 5 folds × 2 labels), then to M1 (0.6 h), whose penalty search barely changed the model. The run took about 60 % of the
> estimated time; the gain came from the tree models (M2, M2-H, M3), whose early stopping ended sooner than in the
> benchmark. Validation scoring takes about a
> minute.
""")

# ------------------------------------------------------------------ conclusion
md(r"""
## What we can and cannot say at this stage

**We can say** that, on two years the models never saw:
- the models rank runners clearly better than a demographic table and than drift alone, for both definitions of
  the wall;
- the flexible model (M2) adds little over the transparent one (M1);
- knowing a runner's marathon history adds a little;
- after Platt scaling, M2's risks are close to the observed frequencies, while M1's risks for the Smyth wall are
  too high and too spread on these years;
- the safety alarm for leakage did not trigger.

**We cannot say yet** whether these differences are real or due to chance. The pre-registered tests (H1, H2)
will be run on the 2023–2026 editions in one frozen evaluation (replayed once for determinism), with uncertainty measured by resampling whole editions (*cluster
bootstrap*). Explanations of individual predictions (SHAP values) will also come with the test evaluation.

**Limits throughout.** Finishers only (runners who dropped out are not observed); split times every 5 km (onset
and abruptness are coarse); predictive associations, not causes; the 25 % slowdown thresholds are conventions.
""")

md(r"""
## Glossary

| Term | Meaning |
|---|---|
| **Edition** | One race in one year (e.g. Chicago 2021). The unit used to split the data. |
| **Race result** | One finisher in one edition. A count over several editions counts race results, not people: one person who finished several editions counts once per edition (D38). |
| **Training / validation / test** | Years used to fit and tune the models (≤ 2019, tuning by GroupKFold over editions), to recalibrate them, set thresholds and check for leakage (2021–2022), and to judge them in one frozen evaluation, replayed once for determinism (2023–2026). |
| **GroupKFold** | Cross-validation where whole editions are held out together as target rows, so a model is never scored on the runners of an edition it was fitted on (earlier outcomes from a held-out edition can still enter the history variables of the fitting fold). |
| **Data leakage** | Using, by mistake, information not available at prediction time (here, anything after 20 km). |
| **Prevalence** | Share of runners who hit the wall. |
| **`wall_smyth30`** | At least 5 km after 30 km run ≥ 25 % slower than the 5–20 km pace (Smyth, 2021). |
| **`wall_v2`** | A sustained, abrupt slowdown without recovery, ≥ 25 % relative to peers, starting between 25 and 40 km. |
| **Logistic regression** | A model that adds up the effects of the variables on the log-odds of an event. |
| **Natural spline** | A smooth curve made of pieces, used to let a variable have a non-straight effect. |
| **Penalty (C)** | A brake on the size of the effects to avoid over-fitting; smaller C = stronger brake. |
| **LightGBM** | A gradient-boosting library: many small decision trees, each correcting the previous ones. |
| **Early stopping** | Stop adding trees when the error on held-out data stops improving. |
| **Quantile (τ)** | The level below which a share τ of outcomes falls (τ = 0.5: the median). |
| **Pinball loss** | Error measure of a quantile prediction. |
| **Precision / recall** | Share of flagged runners who hit the wall / share of all walls that were flagged. |
| **PR-AUC** | Area under the precision–recall curve; a random score gets the prevalence on average (the chance benchmark). |
| **ROC-AUC** | Probability that a runner who hit the wall gets a higher risk than one who did not; a tie counts as half (0.5 = chance). |
| **Brier score** | Mean squared difference between predicted risk and outcome (0/1). |
| **Log loss** | Average penalty that grows steeply for confident wrong predictions. |
| **Calibration** | Agreement between predicted risks and observed frequencies. |
| **Calibration slope / intercept** | Logit-scale summary of calibration: ideal slope 1, ideal intercept 0. |
| **O/E** | Observed walls divided by expected walls (sum of predicted risks); 1 = right level. |
| **Platt scaling** | A monotone correction of predicted risks fitted on validation data. |
| **Leave-one-race-out** | Train on eight races, predict the ninth. |
| **Cluster bootstrap** | Resampling whole editions to measure uncertainty. |
| **SHAP** | A method that splits a prediction into contributions of each variable. |

*Source of every table: `outputs/tables/` (written by `python -m wall.run_validation`; report
`research/modelling/validation_report.md`). Data: Pace Notes release, A. Kam, CC BY 4.0,
DOI 10.6084/m9.figshare.34858428.v3. Smyth, B. (2021), PLOS ONE 16(5): e0251513.*
""")

out = root / "notebooks" / "01_validation.ipynb"
problems = write_notebook(cells, out, execute="--execute" in sys.argv[1:])
print(out, len(cells), "cells", "| check_notebook:", problems or "clean")
sys.exit(1 if problems else 0)
