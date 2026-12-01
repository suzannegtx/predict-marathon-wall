"""D36 calibration breakdown (session 4): added after seeing the test results, purely descriptive.

Reads two aggregated tables only (no model is fitted or scored, no per-runner data is read):
outputs/tables/test_d36_subgroups.csv (calibration slope and intercept per subgroup cell) and
outputs/tables/test_metrics.csv (calibration of the same model on the whole test population).

Per reported cell:
- `slope_outside` / `intercept_outside`: the plan v1 rule (slope 0.8-1.2, |intercept| < 0.1) is broken on
  the slope / on the intercept;
- `global_*`: calibration of the same model x label on its whole test population (M1 and M1-H raw, as the
  main models; M2 and M2-H after Platt, as scored in D36);
- `delta_intercept` = cell intercept - global intercept and `slope_ratio` = cell slope / global slope: what
  is left once the global offset is removed. A cell has an `own_miscalibration` when |delta_intercept| >= 0.1
  or the slope ratio is outside 0.8-1.2 (the plan's thresholds applied to the residual). This is a first-order
  reading on the logit scale (calibration-in-the-large is not exactly additive across groups), not a test.

Outputs: outputs/tables/test_d36_calibration.csv (one row per cell) and
outputs/tables/test_d36_calibration_summary.csv (one row per model x label).

Usage:
    python -m wall.calibration_d36
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from wall.config import project_path

STATUS = "subgroup analysis added after seeing the test results (D36), descriptive"
STAGE = {"M1": "raw", "M1-H": "raw", "M2": "platt", "M2-H": "platt"}
POPULATION = {"M1": "all", "M2": "all", "M1-H": "history", "M2-H": "history"}
SLOPE_RANGE = (0.8, 1.2)
INTERCEPT_LIMIT = 0.1


def global_calibration(metrics: pd.DataFrame) -> pd.DataFrame:
    """Whole-population test calibration of each D36 model x label, at the stage scored in D36."""
    rows = []
    for model, stage in STAGE.items():
        m = metrics[(metrics["model"] == model) & (metrics["stage"] == stage)
                    & (metrics["population"] == POPULATION[model])]
        for r in m.itertuples():
            rows.append(dict(label=r.label, model=model, stage=stage, global_runners=int(r.n),
                             global_slope=r.calibration_slope, global_intercept=r.calibration_intercept,
                             global_observed_expected=r.observed_expected))
    out = pd.DataFrame(rows)
    if out.duplicated(["label", "model"]).any():
        raise RuntimeError("more than one global calibration row per model x label")
    return out


def outside(slope, intercept) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(slope, float)
    i = np.asarray(intercept, float)
    return (s < SLOPE_RANGE[0]) | (s > SLOPE_RANGE[1]), np.abs(i) >= INTERCEPT_LIMIT


def breakdown(sub: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """One row per reported (non-suppressed) subgroup cell, with the rule flags and the residual flags."""
    s = sub[~sub["suppressed"].astype(bool)].copy()
    g = global_calibration(metrics)
    s = s.merge(g, on=["label", "model"], how="left", validate="many_to_one")
    if s["global_slope"].isna().any():
        raise RuntimeError("a subgroup cell has no global calibration row")
    s["slope_outside"], s["intercept_outside"] = outside(s["calibration_slope"], s["calibration_intercept"])
    s["outside_rule"] = s["slope_outside"] | s["intercept_outside"]
    gs, gi = outside(s["global_slope"], s["global_intercept"])
    s["global_outside_rule"] = gs | gi
    s["delta_intercept"] = s["calibration_intercept"] - s["global_intercept"]
    s["slope_ratio"] = s["calibration_slope"] / s["global_slope"]
    rs, ri = outside(s["slope_ratio"], s["delta_intercept"])
    s["own_slope"], s["own_intercept"] = rs, ri
    s["own_miscalibration"] = rs | ri
    s["status"] = STATUS
    keep = ["label", "model", "stage", "population", "dimension", "level", "runners", "walls", "prevalence",
            "calibration_slope", "calibration_intercept", "observed_expected", "slope_outside",
            "intercept_outside", "outside_rule", "global_slope", "global_intercept", "global_observed_expected",
            "global_outside_rule", "delta_intercept", "slope_ratio", "own_slope", "own_intercept",
            "own_miscalibration", "status"]
    return s[keep].reset_index(drop=True)


def summary(cells: pd.DataFrame) -> pd.DataFrame:
    """Counts per model x label: outside the rule (slope only, intercept only, both) and own miscalibration."""
    rows = []
    for (label, model), d in cells.groupby(["label", "model"], sort=True):
        so, io = d["slope_outside"], d["intercept_outside"]
        rows.append(dict(label=label, model=model, stage=d["stage"].iloc[0], cells=len(d),
                         outside_rule=int(d["outside_rule"].sum()), slope_only=int((so & ~io).sum()),
                         intercept_only=int((io & ~so).sum()), both=int((so & io).sum()),
                         global_slope=d["global_slope"].iloc[0], global_intercept=d["global_intercept"].iloc[0],
                         global_observed_expected=d["global_observed_expected"].iloc[0],
                         global_outside_rule=bool(d["global_outside_rule"].iloc[0]),
                         own_miscalibration=int(d["own_miscalibration"].sum()),
                         own_slope=int(d["own_slope"].sum()), own_intercept=int(d["own_intercept"].sum())))
    out = pd.DataFrame(rows)
    out["status"] = STATUS
    return out


RECALIBRATED = ("M2", "M2-H")


def by_dimension(cells: pd.DataFrame) -> pd.DataFrame:
    """Per subgroup dimension: cells, cells outside the rule, cells with an own miscalibration (all models, and
    the Platt-recalibrated M2 / M2-H only)."""
    rec = cells["model"].isin(RECALIBRATED)
    g = cells.assign(own_recal=cells["own_miscalibration"] & rec, cells_recal=rec).groupby("dimension", sort=True)
    return pd.DataFrame({"cells": g.size(), "outside_rule": g["outside_rule"].sum(),
                         "own_miscalibration": g["own_miscalibration"].sum(), "cells_m2": g["cells_recal"].sum(),
                         "own_miscalibration_m2": g["own_recal"].sum()}).astype(int).reset_index()


def remaining(cells: pd.DataFrame) -> pd.DataFrame:
    """Cells still miscalibrated once M1 (not recalibrated) and the global offset are set aside: M2 / M2-H cells
    with an own miscalibration."""
    r = cells[cells["model"].isin(RECALIBRATED) & cells["own_miscalibration"]]
    return r.sort_values(["dimension", "level", "label", "model"]).reset_index(drop=True)


def main() -> int:
    t = project_path("outputs", "tables")
    cells = breakdown(pd.read_csv(t / "test_d36_subgroups.csv"), pd.read_csv(t / "test_metrics.csv"))
    summ = summary(cells)
    cells.to_csv(t / "test_d36_calibration.csv", index=False)
    summ.to_csv(t / "test_d36_calibration_summary.csv", index=False)
    print(f"test_d36_calibration.csv: {len(cells)} cells, {int(cells['outside_rule'].sum())} outside the rule, "
          f"{int(cells['own_miscalibration'].sum())} with an own miscalibration")
    return 0


if __name__ == "__main__":
    sys.exit(main())
