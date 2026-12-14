"""Builds notebooks/00_feasibility.ipynb from the cells below.

Usage (from the repository root, with the package installed):
    python scripts/build_notebook_00.py              # write the cells only
    python scripts/build_notebook_00.py --execute    # write, run in place, then check the saved outputs

The notebook reads aggregated tables of outputs/tables/ and, for one histogram, the training-period label rows
through the guard (wall.guard); it never reads test rows. Created on 2026-12-01 from the notebook as it stood
(commit 82f7025 and earlier), so that its wording can be maintained like notebooks 01 and 02.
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
# Can we predict hitting the marathon wall? — 00. The feasibility study

*Beyond the Numbers — Project 06*

*Wording updated on 2026-12-01 after the independent review; no number changed.*

**The question.** Around 30 km, some marathon runners slow down sharply: they "hit the wall". This project asks
whether, **using information recorded up to 20 km, evaluated retrospectively on finishers**, we can rank runners
by their risk of such a late collapse, and whether those rankings hold on races and years the model has never
seen. It is not a live prediction at the 20 km crossing: the evaluation is made after the race, on finishers.

**What this notebook is.** Before training any model, we ran a *feasibility study*: a set of checks (named F1 to
F15) that the data, the definitions of "the wall" and the evaluation design are sound. This notebook lets you
read the results of those checks. It answers no research question yet: no model performance appears here.

**The data.** Race results with 5 km split times from the Pace Notes public release
(`pace-notes-marathon-half-20261113-1113`, A. Kam, licence CC BY 4.0,
DOI [10.6084/m9.figshare.34858428.v3](https://doi.org/10.6084/m9.figshare.34858428.v3)). We use nine large
marathons (Amsterdam, Berlin, Boston, Chicago, Eindhoven, Hamburg, Marine Corps, New York, Rotterdam), and only
runners with all eight split times (5, 10, …, 40 km).

**How to read it.** Each section starts with a short explanation of what we check and why, then shows a table or
a figure, followed by a box *"What this shows"* that says what the result means — and what it does not allow us to
conclude. Technical terms are defined at first use and collected in a glossary at the end.

**Ground rules visible throughout.**
- Everything about the walls themselves (how often they happen, who hits them) uses **training years only
  (2019 and before)**. For the later years, kept aside to test the models, we only show counts of races and
  runners, fixed before any predictive performance was measured.
- Only **aggregates** are shown: no individual runner, no names, no bib numbers; any group of fewer than 10
  runners is hidden.
- The notebook only *reads* tables already produced by the feasibility scripts (`outputs/tables/`), so it runs in
  seconds; the one exception (section 6) reads a single training-only column to draw a histogram.
""")

md(r"""
## Setup

We load the plotting library and the project's small notebook helpers from `src/wall/nb.py`:
`table()` reads an aggregated table, `small_cells()` hides groups of fewer than 10 runners, and
`training_only()` keeps the training period of tables that cover several periods.
""")

code(r"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

from wall.nb import table, small_cells, training_only   # thin readers of outputs/tables

# One consistent look: thin marks, recessive axes, a fixed colour per role
BLUE, ORANGE, AQUA, GREY, INK = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": "#666666",
                     "ytick.color": "#666666", "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "font.size": 10})
pd.set_option("display.float_format", lambda v: f"{v:,.3f}")
""")

md(r"""
## 1. The data are the ones we think they are (F1: parity with the earlier pipeline)

**What we check.** This project reuses the cleaning rules of an earlier pipeline by the same author (they decide
which rows are kept, which runners have usable splits). The code was copied unchanged. If the copy works, we must
get *exactly* the same rows.

**Why it matters.** Every later number rests on this sample. A silent difference in cleaning would make results
impossible to compare across projects.

**What we expect.** Identical row keys and columns: 3,425,343 rows in 131 race editions (an *edition* is one race
in one year, e.g. Berlin 2018), of which 118 editions have all eight split times for at least 90 % of their
runners (rule D16).
""")

code(r"""
# Rows per race after cleaning, all years pooled (data-quality counts only)
f1 = table("f1_core_by_race")
f1.columns = ["Race", "Editions", "Rows after cleaning", "Editions with full splits", "Runners with full splits"]
f1.loc[len(f1)] = ["All nine races", *f1.iloc[:, 1:].sum()]
f1
""")

md(r"""
> **What this shows.** The copied code reproduces the earlier pipeline exactly: 3,425,343 rows and 131 editions, with
> all 83 columns identical row by row (feasibility note `F1_data_cleaning.md`). 118 editions keep 3,131,735 race results
> with all eight splits. **What it does not show:** that the source data are free of errors — only that both
> projects clean them in the same way.
""")

md(r"""
### The three periods: train, validate, test

**What we do.** We split the editions by **year**, never by runner: models learn on editions up to 2019
(*training*); their settings (the penalty C of the logistic models, the configurations of the tree models) are
chosen inside these training years, by cross-validation over groups of editions (*GroupKFold*: each group of
editions is predicted by a model fitted on the others). The 2021–2022 editions (*validation*; 2020 had no usable
edition) serve only to recalibrate the tree models (Platt scaling), to set the "top 10 %" thresholds and to run
the leakage alarm. The models are then judged on 2023–2026 (*test*), in one frozen evaluation replayed once for
determinism.

**Why by year and not at random.** A random split would put runners of the same race day in both the learning and
the judging sets. The model would then partly "recognise" the day (its weather, its course) instead of predicting
a new race — like revising for an exam with the answer sheet of the same exam. Splitting by edition and by year
mimics the real use: predicting next year's race from past races.

The table below gives the sizes fixed in the frozen analysis plan (§9) before any predictive performance was measured. For the
later periods it gives only counts of editions and runners (no wall counts for test editions).
""")

code(r"""
# Sample sizes frozen in the analysis plan (section 9)
s9 = table("plan_section9_counts")
s9.columns = ["Sample", "Editions", "Runners", "Walls (wall_smyth30)", "Walls (wall_v2)"]
s9 = s9.astype({c: "Int64" for c in s9.columns[3:]})   # walls not counted for test editions (plan §9)
s9
""")

md(r"""
> **What this shows.** Close to 2.0 million training race results in 78 editions, 279,117 validation race results
> and 784,267 test race results (a person who finished several editions counts once per edition). The number of walls is shown only where the plan allows it (training and validation).
> **Limit:** the model sample counts only runners who **finished** with all splits recorded; runners who stopped
> after 20 km are not in the data (check F2), so every result is about finishers.
""")

md(r"""
## 2. What counts as "hitting the wall"? Two definitions

There is no single physiological measurement of the wall in race results, so we define it from split times. We
use two complementary definitions, fixed before modelling and **never chosen by how well a model predicts them**.

**`wall_smyth30` — the reference definition (Smyth, 2021).** Take the runner's own average pace between 5 and
20 km as their baseline (the first 5 km are skipped because of start congestion). A runner hits the wall if, after
30 km, they run at least 5 km at a pace **25 % slower** than that baseline. Example: a runner at 5:00 min/km who
runs 5 km after 30 km at 6:15 min/km or slower.

**`wall_v2` — a wall relative to similar runners (peer normalisation).** Some slowdowns are not personal: a hill
at 32 km or heat at midday slows many runners. So we compare each runner with their *peers*: runners of the **same
race, same year**, who reached 20 km at about the same time (same tenth of the field). A runner hits `wall_v2` if,
from a segment between 25 and 40 km onwards, they become **25 % slower than their peers** (relative to how they ran
compared with those peers before 20 km), the slowdown starts abruptly, and they do not recover before the finish.

*Analogy:* `wall_smyth30` is like judging a student's grade drop on a hard exam in absolute terms; `wall_v2`
judges it against classmates who had similar grades and sat the same exam.

**Why two.** The first is the established reference and allows comparison with the literature. The second divides
each pace by the peer median, which removes, by construction, a slowdown that all peers share in the same
proportion; how far that goes for hills and heat is an empirical question, checked in sections 5 and 7 (for heat,
the training-period pattern did not replicate on the test years). The 25 % threshold is a convention (Smyth's),
not a natural boundary — section 6 shows why.
""")

md(r"""
## 3. How often do walls happen, and for whom? (F3, training years)

**What we check.** The share of runners who hit the wall (*prevalence*) for each definition, by race, by sex and
by speed group at 20 km.

**Why.** It tells us how rare the event is (rare events need specific metrics later), and whether the definitions
behave sensibly: walls should differ between courses for the absolute definition, much less for the peer-relative
one.

**What we expect.** About one runner in three for `wall_smyth30`, a few percent for `wall_v2`.
""")

code(r"""
# Overall prevalence on training editions (rows before the model-sample rules D24 / D29)
prev = table("f3_prevalence_pooled_train")[["label", "n", "positives", "prevalence"]]
prev.columns = ["Definition", "Runners", "Walls", "Share of runners"]
prev
""")

md(r"""
> **What this shows.** 31.4 % of training runners meet `wall_smyth30`, and 3.9 % meet `wall_v2`. Two descriptive
> variants are listed for completeness: `wall_rel` (5.1 %, a simpler peer-relative version) and `wall_felt30`
> (70.9 %, a mild "felt" slowdown threshold, too common to be a collapse; it is not modelled). **Not shown:** these
> shares describe 2019 and earlier; later years can differ (the plan records a lower `wall_smyth30` share in test
> years, which models will have to cope with).
""")

md(r"""
We now draw the share of walls by race for the two main definitions, side by side.
""")

code(r"""
# Prevalence by race, both main definitions, on one shared axis (share of runners)
r = table("f3_prevalence_by_race_train").sort_values("wall_smyth30")
y = np.arange(len(r))
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.barh(y + 0.2, r["wall_smyth30"] * 100, height=0.38, color=BLUE, label="wall_smyth30 (absolute)")
ax.barh(y - 0.2, r["wall_v2"] * 100, height=0.38, color=ORANGE, label="wall_v2 (relative to peers)")
ax.set_yticks(y, r["race"])
ax.set_xlabel("Finishers hitting the wall (%)")
ax.set_title("Share of finishers hitting the wall, by race — training editions (≤ 2019)", loc="left", fontsize=11)
ax.legend(loc="lower right")
for yi, v in zip(y, r["wall_smyth30"] * 100):
    ax.text(v + 0.5, yi + 0.2, f"{v:.0f}", va="center", fontsize=8, color="#666666")
plt.tight_layout(); plt.show()
""")

md(r"""
> **What this shows.** With the absolute definition, the share varies almost threefold between races, from 17 %
> (Hamburg) to 44 % (Marine Corps). With the peer-relative definition it stays between 3.0 % and 4.4 %. Much of the
> race-to-race difference in absolute walls is associated with the race (course, day, field), and the
> peer-relative definition varies much less between races on these training editions. **Not a conclusion:** this does not say which races are "harder" for an individual, only how the
> two definitions react to race conditions.
""")

md(r"""
Next, the same shares by sex and by speed at 20 km (deciles: the field of each edition cut into ten equal groups, 0 = fastest).
""")

code(r"""
# Prevalence by sex and by within-edition t20 decile (training editions)
sex = table("f3_prevalence_by_sex_train")[["sex", "n", "wall_smyth30", "wall_v2"]]
dec = table("f3_prevalence_by_t20_decile_train")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1, 2.2]})
for ax, lab, col in [(axes[1], "wall_smyth30", BLUE), (axes[1], "wall_v2", ORANGE)]:
    ax.plot(dec["t20_decile"], dec[lab] * 100, color=col, lw=2, marker="o", ms=5, label=lab)
axes[1].set_xticks(range(10), [f"{d}" for d in range(10)])
axes[1].set_xlabel("Speed group at 20 km (decile within the edition, 0 = fastest)")
axes[1].set_ylabel("Runners hitting the wall (%)")
axes[1].legend(); axes[1].set_ylim(0, 40)
xs = np.arange(2)
axes[0].bar(xs - 0.2, sex["wall_smyth30"] * 100, 0.38, color=BLUE, label="wall_smyth30")
axes[0].bar(xs + 0.2, sex["wall_v2"] * 100, 0.38, color=ORANGE, label="wall_v2")
axes[0].set_xticks(xs, ["Women", "Men"]); axes[0].set_ylabel("Runners hitting the wall (%)")
axes[0].legend(fontsize=8)
fig.suptitle("Who hits the wall? Training editions (≤ 2019)", x=0.01, ha="left", fontsize=11)
plt.tight_layout(); plt.show()
sex.rename(columns={"sex": "Sex", "n": "Runners"})
""")

md(r"""
> **What this shows.** Men hit the wall more often than women under both definitions (35.8 % vs 23.3 % for
> `wall_smyth30`; 5.3 % vs 1.4 % for `wall_v2`). The two definitions **disagree on speed**: absolute walls become
> more common among slower runners (23 % in the fastest tenth, 35–36 % in deciles 6 to 8, 29 % in the slowest
> tenth), while
> peer-relative walls become *rarer* (5.7 % → 1.2 %), mostly because slower runners' peers also slow down more, so
> a runner must fade a lot to stand out. **Not a conclusion:** these are associations in finishers; they do not
> say that being a man or being slow *causes* a wall.
""")

md(r"""
## 4. A consistency check with the literature (H0)

**What we check.** Smyth (2021) reports that 28 % of men and 17 % of women hit the wall. These figures come from
his runners with several marathons (2.18 million race results of 718,000 runners), not from his full release
(4.18 million race results, 270 races, 2005–2019). His definition counts slowdowns from 20 km onwards, our
`wall_smyth20`. We recompute the
same definition in our sample.

**Why.** If our numbers went in the opposite direction, we would suspect a coding error. We expect the same
direction; the level may differ because the samples differ (different races and years, only runners with full
splits, and his figures are for returning runners only).
""")

code(r"""
# wall_smyth20 by sex, pooled and with each race weighted equally, vs Smyth (2021)
h0 = table("f3_h0_train").query("label == 'wall_smyth20'")[["sex", "n", "prevalence", "published_smyth2021"]]
eq = table("f3_h0_equal_race_weight_train")[["sex", "prevalence_equal_race_weight"]]
ret = (table("f3_h0_returning_train").query("definition == 'returning_core' and group == 'returning'")
       [["sex", "prevalence"]].rename(columns={"prevalence": "returning_runners"}))
h0 = h0.merge(eq, on="sex").merge(ret, on="sex")
h0.columns = ["Sex", "Runners", "This sample", "Smyth (2021)", "Races weighted equally", "Returning runners only"]
h0
""")

md(r"""
> **What this shows.** Same direction as Smyth: men 36.5 %, women 24.7 % — but about 8 points higher for both
> sexes. Part of the gap comes from the mix of races (weighting the nine races equally gives 35.4 % and 20.9 %) and
> part from experience (runners who appear in an earlier marathon of the release: 34.2 % and 23.1 %). The male >
> female direction holds in every one of the nine races. **Not a conclusion:** the remaining gap is described, not
> explained; our sample is not a random sample of all marathon runners.
""")

md(r"""
## 5. Does comparing with peers remove course effects? (F4, F7)

**What we check, first (F4).** Peer groups must be large enough for their median pace to be stable. We required at
least 200 runners per group; the median group has about 2,500 runners.

**Then (F7 and validity check V2).** Three courses have well-known difficult stretches: Boston (hills between 25
and 35 km), New York (bridges, 20–25 km and the climb into Central Park, 35–40 km) and Marine Corps (a final climb
to the finish). With an absolute definition, those stretches should show "too many" large slowdowns compared with
flat races. With the peer-relative measure they should not, because every runner on that stretch faces the same
hill.

**How to read the figure.** For each difficult stretch, the bar is the share of runners slowing down strongly on
that stretch, **divided by** the same share on the same stretch averaged over the flat races. A ratio of 1 means
"no more than on a flat course".
""")

code(r"""
# Peer-group sizes (runners per group, distribution over training editions)
table("f4_peer_group_sizes_train").rename(columns={"count": "Editions"}).round(0).astype(int)
""")

md(r"""
Now the hilly-stretch ratios, absolute slowdown vs slowdown relative to peers.
""")

code(r"""
# Large slowdowns on known hilly stretches relative to flat races (ratio, 1 = like a flat course)
ex = table("f6_v2_exceedance_train")
ex["stretch"] = ex["race"] + " " + ex["segment"].str.replace("_", "–").str.replace("F", "finish") + " km"
piv = ex.pivot(index="stretch", columns="measure", values="ratio")
y = np.arange(len(piv))
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.barh(y + 0.2, piv["absolute s >= 0.25"], 0.38, color=BLUE, label="Absolute: ≥ 25 % slower than own baseline")
ax.barh(y - 0.2, piv["field-normalised D >= delta"], 0.38, color=ORANGE, label="Relative: ≥ 25 % slower than expected relative to peers (D ≥ 0.25)")
ax.axvline(1, color=INK, lw=1, ls="--")
ax.set_yticks(y, piv.index); ax.set_xlabel("Share of strong slowdowns vs flat races (ratio)")
ax.set_title("Hilly stretches: share of strong segment slowdowns vs flat races (not wall onsets) — training editions",
             loc="left", fontsize=10.5)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8, frameon=False)
plt.tight_layout(); plt.show()
piv.round(2)
""")

md(r"""
> **What this shows.** With the absolute measure, hilly stretches show 1.2 to 3.5 times more strong slowdowns
> than flat courses (New York 20–25 km: 3.5; Marine Corps finish: 2.2). Relative to peers, the ratios fall to
> 0.74–1.58, closer to 1: on the hill stretches checked, strong peer-relative slowdowns are much less
> over-represented than absolute ones (New York 20–25 km keeps a ratio of 1.6, on a stretch before 25 km where
> `wall_v2` cannot start anyway). These are ratios of shares on a few stretches, without an interval; they do not
> show that peer normalisation removes every course effect. On the test years, the onset check gave the same
> picture (notebook 02, section 5.3). Peer groups are large
> (smallest 201 runners) and their medians stable (half-sample differences: median 0.19 %, 99th percentile 2.1 %).
> **Not a conclusion:** a stretch that is hard for everyone is invisible to `wall_v2` *by design*; that is a choice,
> not a discovery.
""")

md(r"""
## 6. Is there a natural boundary between "fading" and "collapsing"? (F5)

**The idea.** If late-race slowdowns came from two kinds of runners — those who fade normally and those who
collapse — the distribution of late slowdown would show two bumps. A *mixture model* tries to describe the
distribution as the sum of two bell curves (two "populations"); where one curve takes over from the other, we would
have a data-driven threshold instead of the conventional 25 %.

**What we plot.** For every training runner, their late slowdown relative to peers between 30 and 40 km,
*M*, on a log scale (log(1 + M); 0 = as fast as expected from peers). The grey histogram is the data; the two
curves are the two components of the fitted mixture.

**What would support two populations.** Two separate bumps. What we see instead decides how `wall_v2` is defined.

This cell reads a single column (late excess slowdown) for **training rows only**, through the project's guarded
loader `wall.guard.load_labelled_rows` (which refuses test rows), and draws only the histogram.
""")

code(r"""
# Histogram of log(1 + M), training editions only, with the fitted two-component mixture (F5 table)
from wall.guard import load_labelled_rows
x = np.log1p(load_labelled_rows(["train"], ["late_excess"])["late_excess"].dropna().to_numpy())
fit = table("f5_mixture_train").iloc[0]
lo, hi = np.quantile(x, [0.0005, 0.9995]); grid = np.linspace(lo, hi, 600)
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(x[(x >= lo) & (x <= hi)], bins=200, density=True, color="#d9d9d9", label=f"Training finishers (n = {len(x):,})")
comp = {k: fit[f"weight_{k}"] * norm.pdf(grid, fit[f"mean_{k}"], fit[f"sd_{k}"]) for k in ("low", "high")}
ax.plot(grid, comp["low"], color=BLUE, lw=2, label="Component 1 (bulk)")
ax.plot(grid, comp["high"], color=ORANGE, lw=2, label="Component 2 (fits the right tail)")
ax.plot(grid, comp["low"] + comp["high"], color=INK, lw=1, ls=":", label="Sum of the two components")
ax.axvline(np.log1p(0.25), color=INK, lw=1, ls="--")
ax.axvline(np.log1p(fit["delta"]), color=GREY, lw=1, ls=":",
           label=f"2-component crossing (δ = {fit['delta']:.3f}): not used (D25)")
ax.annotate("threshold used: δ = 0.25 (D25)", (np.log1p(0.25), ax.get_ylim()[1] * 0.85), xytext=(5, 0),
            textcoords="offset points", fontsize=9)
ax.set_xlabel("log(1 + M): late slowdown 30–40 km relative to peers (0 = as expected)")
ax.set_ylabel("Density")
ax.set_title("One bump, a long right tail — training editions (≤ 2019)", loc="left", fontsize=11)
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
del x   # the row-level column is not kept in the notebook
""")

code(r"""
# Model comparison: BIC for 2 vs 3 components (lower is better) and the 2-component crossing point
pd.DataFrame({"2 components": [fit["bic_2"], fit["delta"]], "3 components": [fit["bic_3"], np.nan]},
             index=["BIC", "Threshold δ where the components cross"])
""")

md(r"""
> **What this shows.** The distribution has **a single bump** with a long tail of large slowdowns. The two curves
> do not describe two groups; they only split one skewed shape. A third component fits better (lower BIC by
> about 12,000) but then gives no boundary at all. Conclusion of the feasibility study (decision D25): the data show
> no natural line between fading and collapsing — **at the population level, among finishers and with split
> times every 5 km, late slowdown relative to peers is a continuum** (one bump). `wall_v2` therefore keeps the
> conventional threshold δ = 0.25 (25 % slower than peers), and the analysis also reports a grid of thresholds
> (section 8). **Not a conclusion:** this does not show that the wall is gradual for an individual runner, nor
> that there is no physiological "wall": collapses at different kilometres, the 5 km resolution and the missing
> withdrawals can blur two groups into one curve.
""")

md(r"""
## 7. Do the definitions behave like a real wall? (F6: validity checks V1–V6)

A definition built from split times could capture something else (a stop at a toilet, an injury, a course quirk).
So, before modelling, each definition went through six descriptive checks on training editions. None of them uses
model performance.

| Check | Question | What a sensible wall definition should show |
|---|---|---|
| V1 | Where do walls start? | Mostly after ~28 km |
| V2 | Course artefacts | No excess of walls on known hills (section 5) |
| V3 | Heat | Absolute walls more frequent on warm days; peer-relative ones need not be |
| V4 | Repeatability | Someone who walled in one race is more likely to wall in their next race |
| V5 | Time cost | A wall costs real minutes compared with similar runners |
| V6 | Ability | How the share changes with speed (section 3) |
""")

code(r"""
# V1: where walls start (share of walls by onset segment)
v1 = table("f6_v1_onset_train").query("label in ['wall_smyth20', 'wall_smyth30', 'wall_v2']")
v1[["label", "positives", "share_onset_20", "share_onset_25", "share_onset_30", "share_onset_35", "note"]].rename(columns={
    "label": "Definition", "positives": "Walls", "share_onset_20": "Starts 20–25 km", "share_onset_25": "Starts 25–30 km",
    "share_onset_30": "Starts 30–35 km", "share_onset_35": "Starts 35–40 km", "note": "Note"})
""")

md(r"""
> **What this shows (V1).** For `wall_v2`, 79 % of walls start after 30 km and the rest between 25 and 30 km (the
> earliest onset the definition allows). For Smyth's definition counted from 20 km, 72 % start after 30 km: walls
> concentrate late, as expected. **Limit:** onsets are only known to the nearest 5 km segment.
""")

md(r"""
V3, heat: share of walls by start temperature band, and the correlation across editions.
""")

code(r"""
# V3: prevalence by start-temperature band, and Spearman correlation across the 78 training editions
v3 = table("f6_v3_heat_bands_train").set_index("temp_band").loc[["<10", "10-15", "15-20"]]
rho = table("f6_v3_heat_edition_rho_train").set_index("label").loc[["wall_smyth30", "wall_v2"]]
fig, ax = plt.subplots(figsize=(6.5, 3.4))
xs = np.arange(3)
ax.bar(xs - 0.2, v3["wall_smyth30"] * 100, 0.38, color=BLUE, label=f"wall_smyth30 (ρ = {rho.loc['wall_smyth30', 'spearman_rho']:.2f})")
ax.bar(xs + 0.2, v3["wall_v2"] * 100, 0.38, color=ORANGE, label=f"wall_v2 (ρ = {rho.loc['wall_v2', 'spearman_rho']:.2f})")
ax.set_xticks(xs, ["below 10 °C", "10–15 °C", "15–20 °C"]); ax.set_xlabel("Temperature at the start (°C)")
ax.set_ylabel("Finishers hitting the wall (%)")
ax.set_title("Heat and walls — training editions only; not replicated on the test years (ρ = 0.58 for wall_v2)",
             loc="left", fontsize=10); ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
v3[["runners", "editions"]]
""")

md(r"""
> **What this shows (V3).** Absolute walls rise with heat: 29 % below 10 °C, 45 % between 15 and 20 °C (correlation
> across editions ρ = 0.45). The peer-relative wall barely moves on these training editions (3.9 % → 4.3 %,
> ρ = 0.12, not significant), as expected if heat slows a runner's peers too. **This did not replicate on the
> test years:** on the 25 test editions `wall_v2` is as heat-related as the absolute walls (ρ = 0.58; notebook
> 02, section 5.2). **Not a conclusion:** only 7 training editions started above 15 °C, and none above 19.1 °C,
> so what happens on hotter days is not observed in training.
""")

md(r"""
V4 and V5: does a wall repeat, and what does it cost?
""")

code(r"""
# V4: odds of a wall in the runner's next race, given a wall (or not) in this one
v4 = table("f6_v4_repeatability_train").query("label in ['wall_smyth30', 'wall_v2']")
v4.columns = ["Definition", "Pairs of consecutive races", "P(wall next | wall now)", "P(wall next | no wall now)",
              "Odds ratio", "95% CI low", "95% CI high"]
v4
""")

code(r"""
# V5: minutes lost compared with the finish expected from 20 km time and peers' fade (percentiles)
v5 = table("f6_v5_time_cost_train").query("label in ['wall_smyth30', 'wall_v2']")
v5.assign(positive=v5["positive"].map({True: "wall", False: "no wall"})).rename(
    columns={"label": "Definition", "positive": "Group", "runners": "Runners"})   # percentiles of minutes lost
""")

md(r"""
> **What this shows (V4, V5).** Walls repeat: a runner who hits `wall_v2` has a 15.0 % chance of hitting it again
> in their next observed race, against 3.0 % for others (odds ratio 5.8). A `wall_v2` costs a median of 32 minutes
> against similar runners (`wall_smyth30`: 15 minutes). This is what we expect if the label captures something
> real about the runner, not random noise. **Not a conclusion:** repetition may reflect habits (pacing style),
> health or how races are chosen; the data cannot tell which.
""")

md(r"""
## 8. How much does the threshold matter? The δ grid

Because the 25 % threshold is a convention (section 6), the analysis plan also refits the simple model for other
thresholds δ of `wall_v2` (and, for the absolute definition, a grid of thresholds and durations: the *threshold
surface*). Here are the shares of runners for each δ.
""")

code(r"""
# wall_v2 prevalence for each threshold delta (gamma = delta / 2), overall and in the fastest / slowest tenth
g = table("f5_delta_grid_train")
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(g["delta"] * 100, g["prevalence"] * 100, color=ORANGE, lw=2, marker="o", ms=6, label="All finishers")
ax.plot(g["delta"] * 100, g["decile0"] * 100, color=BLUE, lw=1.5, marker="o", ms=5, label="Fastest tenth at 20 km")
ax.plot(g["delta"] * 100, g["decile9"] * 100, color=AQUA, lw=1.5, marker="o", ms=5, label="Slowest tenth at 20 km")
ax.set_xlabel("Threshold δ: % slower than peers"); ax.set_ylabel("Finishers hitting wall_v2 (%)")
ax.set_title("The share of walls depends strongly on the threshold — training", loc="left", fontsize=11)
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
g.rename(columns={"delta": "δ", "gamma": "γ (abruptness)", "prevalence": "Share", "positives": "Walls",
                  "decile0": "Share, fastest tenth", "decile9": "Share, slowest tenth"})
""")

md(r"""
> **What this shows.** Moving the threshold from 10 % to 30 % slower than peers divides the share of walls by about
> seven (16.7 % → 2.5 %). Whatever the threshold, the fastest runners are more often flagged than the slowest.
> Results will therefore be reported for each δ, so that no conclusion rests on one arbitrary line.
""")

md(r"""
## 9. Enough data in each part of the design? (F8, F9, F10)

**F8 — splits.** For each race, there must be enough walls in training to learn from, and enough in each race for
the *leave-one-race-out* check (train on eight races, test on the ninth, to see whether predictions transfer to a
new course). We required at least 100 walls per race.

**F9 — history.** One model also uses a runner's earlier marathons in the release (best time, previous wall…).
We count how many runners have at least one strictly earlier marathon linked to them with high confidence.

**F10 — weather.** Every edition needs a start temperature (from a weather model).

Following the plan, the tables below show **training editions only**; the later periods appear in the sample-size
table of section 1.
""")

code(r"""
# F8 and F9 on training editions: editions, runners, walls and history coverage by race
f8 = training_only(table("f8_split_counts")).query("race != 'ALL'")
f9 = training_only(table("f9_history_coverage")).query("race != 'ALL'")
t = f8.merge(f9[["race", "with_history", "with_history_share"]], on="race")
t = small_cells(t, ["runners", "wall_smyth30_positives", "wall_v2_positives", "with_history"])
t[["race", "editions", "runners", "wall_smyth30_positives", "wall_v2_positives", "with_history", "with_history_share"]].rename(
    columns={"race": "Race", "editions": "Editions", "runners": "Runners", "wall_smyth30_positives": "Walls (smyth30)",
             "wall_v2_positives": "Walls (v2)", "with_history": "Runners with history", "with_history_share": "Share with history"})
""")

code(r"""
# F10: start temperature coverage and range, training editions
table("f10_temperature_coverage").query("period == 'train'").rename(columns={
    "editions": "Editions", "with_temp": "With start temperature", "temp_min": "Min (°C)",
    "temp_median": "Median (°C)", "temp_max": "Max (°C)"}).drop(columns="period")
""")

md(r"""
> **What this shows.** Every race has far more than 100 walls in training (smallest: Eindhoven, 367 `wall_v2`
> walls), so leave-one-race-out is viable for all nine races. A quarter of training runners (24.4 %) have an
> earlier marathon in the release — but only 9–14 % in the Dutch races, so the history model rests mostly on the
> big US and German races. All 78 training editions have a start temperature, between 0.0 and 19.1 °C.
> **Limits:** history only counts marathons present in this release (earlier races elsewhere are invisible); one
> test edition (New York 2026) has no temperature and is excluded from the main test set; later editions can be
> warmer than anything seen in training (the plan flags them).
""")

md(r"""
## 10. Are runners with full splits representative? (F12: selection)

**What we check.** We keep only runners with all eight split times. If those were mostly fast runners, results
would not apply to the whole field. For each training edition we compare the finish times of the kept runners
with those of all finishers (median gap in minutes, and the *Kolmogorov–Smirnov distance* KS, the largest gap
between the two cumulative distributions: 0 = identical, 1 = completely different).
""")

code(r"""
# F12 on training editions: kept runners (all splits) vs all finishers, distribution over the 78 editions
f12 = table("f12_selection_by_period_pooled").query("period == 'train' and comparison == 'full_usable_vs_finisher'")
f12[["editions", "gap_min", "gap_median", "gap_max", "ks_median", "ks_max", "editions_abs_gap_gt_5min"]].rename(columns={
    "editions": "Editions", "gap_min": "Gap min (min)", "gap_median": "Gap median (min)", "gap_max": "Gap max (min)",
    "ks_median": "KS median", "ks_max": "KS max", "editions_abs_gap_gt_5min": "Editions with |gap| > 5 min"})
""")

md(r"""
> **What this shows.** A check of finish times: in every training edition, kept runners finish within 1.7
> minutes (median gap −0.1 min) of all finishers, and the KS distance never exceeds 0.023. On finish times, the
> sample with full splits looks like the finishers of each edition. **Not shown:** that the two groups are alike
> on everything else (similar finish times leave room for differences in other variables), nor the
> representativeness of *starters* — runners who did not finish are absent from the release (F2), which is why
> all results are conditional on finishing.
""")

md(r"""
## 11. Does the pipeline cheat? (F11, F13: leakage checks)

**Data leakage** happens when a model is fed, by mistake, information it would not have at prediction time — here,
anything measured after 20 km (a 25 km split, the finish time). A leaking model looks brilliant in testing and is
useless in a real race. Two safeguards were tested:

- **F11, the feature registry.** Every model input declares the kilometre at which it becomes known; the code
  refuses any input known after 20 km. We deliberately injected the finish time: the pipeline stopped with an error
  before fitting anything.
- **F13, the permuted-label test.** We shuffled the wall labels at random and ran the whole pipeline (features,
  folds by edition, models). With shuffled labels nothing can be predicted, so the *PR-AUC* (a score explained in
  the glossary; for useless predictions it equals the share of walls) must equal the prevalence. Any excess would
  reveal a leak.
""")

code(r"""
# F13: PR-AUC on permuted labels vs prevalence (training editions, 5 folds by edition)
f13 = table("f13_permuted_label_smoke_train")
f13[["prevalence", "pr_auc_permuted", "gap"]] = f13[["prevalence", "pr_auc_permuted", "gap"]].map(lambda v: f"{v:.4f}")
f13[["label", "model", "features", "rows", "prevalence", "pr_auc_permuted", "gap", "passes"]].rename(columns={
    "label": "Definition", "model": "Model", "features": "Features", "rows": "Runners", "prevalence": "Share of walls",
    "pr_auc_permuted": "PR-AUC, shuffled labels", "gap": "Gap", "passes": "Passes"})
""")

md(r"""
> **What this shows.** In all six runs, the PR-AUC with shuffled labels is within 0.0006 of the share of walls:
> the pipeline extracts no signal from shuffled labels. This is a **smoke test**: it would catch a gross leak in
> the folds or the code path, but not a feature that carries outcome information, since shuffling the labels also
> removes that information. That case is covered by the feature provenance audit (F11: every input declares when
> it becomes known, and nothing after 20 km is accepted). **Not shown:** how well the real models predict — that is
> the next notebook, on validation editions, and then the test.
""")

md(r"""
## 12. Verdict and what comes next

All go criteria passed (F1, F3, F8, F11, F13). One planned part was dropped: the data contain almost no runners
who stopped after 20 km (22 rows, in 4 of 131 editions), so the study is about **finishers** (decision D22). The mixture
check (F5) showed that, at the population level, among finishers and with split times every 5 km, late slowdown
is a continuum, so `wall_v2` uses the conventional 25 % threshold, with a
grid of thresholds reported alongside (D25).

The analysis plan was then frozen in the repository (git tag `p06-analysis-plan-v1`) before any predictive
performance was measured on the real labels (the technical checks F13 and F14 used shuffled labels or only timed the fits).
The models are being trained on training editions; validation editions are used only to recalibrate and to
check for leakage; the test editions stay locked by code until the models are frozen.

**Limits to keep in mind for everything that follows.**
- Finishers only: collapses that end in a withdrawal are not observed.
- Split times every 5 km: the onset and abruptness of a wall are measured coarsely.
- Associations, not causes: no result here says *why* a runner hits the wall.
- The 25 % thresholds are conventions, so results are shown for a range of thresholds.
""")

md(r"""
## Glossary

| Term | Meaning |
|---|---|
| **Edition** | One race in one year (e.g. Chicago 2017). The unit used to split the data. |
| **Race result** | One finisher in one edition. A count over several editions counts race results, not people: one person who finished several editions counts once per edition (D38). |
| **Split time** | The time recorded at 5, 10, …, 40 km. |
| **Base pace** | The runner's average pace between 5 and 20 km. |
| **`wall_smyth30`** | At least 5 km after 30 km run ≥ 25 % slower than the base pace (Smyth, 2021). |
| **`wall_v2`** | A sustained, abrupt slowdown without recovery, ≥ 25 % relative to peers, starting between 25 and 40 km. |
| **Peers / peer normalisation** | Runners of the same edition who reached 20 km at about the same time; dividing by their median pace removes, by construction, a slowdown they all share in the same proportion. |
| **Prevalence** | The share of runners who hit the wall. |
| **Decile** | One tenth of a group, ordered (here by 20 km time, 0 = fastest). |
| **Training / validation / test** | Years used to fit and tune the models (≤ 2019, tuning by GroupKFold over editions), to recalibrate them, set thresholds and check for leakage (2021–2022), and to judge them in one frozen evaluation (2023–2026). |
| **Leave-one-race-out** | Train on eight races and evaluate on the ninth, to see whether predictions transfer to an unseen course. |
| **Mixture model** | A model describing a distribution as a sum of bell curves, one per supposed sub-population. |
| **BIC** | Bayesian Information Criterion: a score that balances fit and complexity; lower is better. |
| **Spearman ρ** | A correlation based on ranks, from −1 to 1. |
| **Odds ratio** | How many times larger the odds of an event are in one group than in another (1 = no difference). |
| **Kolmogorov–Smirnov (KS) distance** | The largest gap between two cumulative distributions (0 = identical). |
| **Data leakage** | Using, by mistake, information not available at prediction time. |
| **PR-AUC** | Area under the precision–recall curve: how well risk scores rank walls above non-walls, focusing on the walls. A useless score gets the prevalence; a perfect one gets 1. Well suited to rare events. |
| **Permuted (shuffled) labels** | Labels randomly reassigned between runners, so that no real signal remains. |
| **Calibration** | Whether predicted risks match observed frequencies: among runners given 30 % risk, about 30 % should hit the wall. Used in the next notebooks. |

*Source of every table: `outputs/tables/` (feasibility scripts in `src/wall/`); notes in `research/feasibility/`.
Data: Pace Notes release, A. Kam, CC BY 4.0, DOI 10.6084/m9.figshare.34858428.v3. Smyth, B. (2021), PLOS ONE
16(5): e0251513.*
""")

out = root / "notebooks" / "00_feasibility.ipynb"
problems = write_notebook(cells, out, execute="--execute" in sys.argv[1:])
print(out, len(cells), "cells", "| check_notebook:", problems or "clean")
sys.exit(1 if problems else 0)
