"""Baselines of analysis plan v1 §5.

- B0: training prevalence.
- B1: demographic baseline, training prevalence by sex x within-edition t20 decile x
  `age_band_common`; cells with < 100 training runners fall back to sex x decile (and, if that cell
  were also empty, to B0).
- B2: drift (pace 15-20 / pace 5-10) used directly as a risk score (no fit, no threshold).

The t20 decile is computed within edition on the model's rows (0 = fastest), as in F3 / V6.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_CELL_B1 = 100
B1_KEYS = ["sex", "t20_decile", "age_band_common"]


def edition_decile(frame: pd.DataFrame) -> pd.Series:
    """Within-edition decile of t20 (0 = fastest), same rule as F3."""
    r = frame.groupby(["race", "year"], observed=True)["t20_s"].transform(
        lambda s: pd.qcut(s.rank(method="average"), 10, labels=False))
    return r.astype(int).rename("t20_decile")


def _keys(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"sex": frame["sex"].astype(str).to_numpy(),
                         "t20_decile": edition_decile(frame).to_numpy(),
                         "age_band_common": frame["age_band_common"].astype(str).to_numpy()})


class B0:
    def fit(self, y):
        self.prevalence_ = float(np.mean(y))
        return self

    def predict(self, n: int) -> np.ndarray:
        return np.full(n, self.prevalence_)


class B1:
    def fit(self, frame: pd.DataFrame, y):
        k = _keys(frame).assign(y=np.asarray(y, dtype="float64"))
        self.prevalence_ = float(k["y"].mean())
        full = k.groupby(B1_KEYS)["y"].agg(["mean", "size"]).reset_index()
        self.full_ = full[full["size"] >= MIN_CELL_B1]
        self.fallback_ = k.groupby(["sex", "t20_decile"])["y"].agg(["mean", "size"]).reset_index()
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        k = _keys(frame)
        p = k.merge(self.full_[[*B1_KEYS, "mean"]], on=B1_KEYS, how="left")["mean"]
        fb = k.merge(self.fallback_[["sex", "t20_decile", "mean"]], on=["sex", "t20_decile"], how="left")["mean"]
        return p.fillna(fb).fillna(self.prevalence_).to_numpy()

    @classmethod
    def from_table(cls, table: pd.DataFrame, prevalence: float) -> "B1":
        """Rebuilds a fitted B1 from its saved lookup table (models/b1_<label>.csv) and the B0
        prevalence, so that validation and test scores come from the frozen files."""
        b = cls()
        b.prevalence_ = float(prevalence)
        t = table.copy()
        t["t20_decile"] = t["t20_decile"].astype(int)
        for c in ("sex", "age_band_common"):
            t[c] = t[c].astype(str)
        b.full_ = t[t["level"] == "sex_decile_age"].drop(columns="level").reset_index(drop=True)
        b.fallback_ = (t[t["level"] == "sex_decile"].drop(columns=["level", "age_band_common"])
                       .reset_index(drop=True))
        return b

    def table(self) -> pd.DataFrame:
        """Lookup table (cells >= 100 runners only, plus the fallback level): aggregates only."""
        a = self.full_.assign(level="sex_decile_age")
        b = self.fallback_.assign(level="sex_decile", age_band_common="(any)")
        return pd.concat([a, b], ignore_index=True)


class B1Var:
    """B1 with configurable cells (robustness, D35): `keys` and `fallback` among sex, t20_decile and
    age_band_common; the t20 decile is within edition (B1 rule) or, with `fixed=True`, cut at the deciles of
    t20 over all training rows (R3, no field context). Saved as JSON (aggregates of cells >= 100 runners)."""

    def __init__(self, keys=("sex", "t20_decile", "age_band_common"), fallback=("sex", "t20_decile"),
                 fixed: bool = False):
        self.keys, self.fallback, self.fixed = list(keys), list(fallback), bool(fixed)
        self.cuts_: list[float] | None = None

    def _frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.fixed:
            dec = np.searchsorted(np.asarray(self.cuts_), frame["t20_s"].to_numpy("float64"), side="right")
        else:
            dec = edition_decile(frame).to_numpy()
        out = pd.DataFrame({"t20_decile": dec.astype(int)})
        for c in ("sex", "age_band_common"):
            if c in self.keys or c in self.fallback:
                out[c] = frame[c].astype(str).to_numpy()
        return out

    def fit(self, frame: pd.DataFrame, y):
        if self.fixed:
            self.cuts_ = [float(v) for v in np.quantile(frame["t20_s"].to_numpy("float64"), np.arange(1, 10) / 10)]
        k = self._frame(frame).assign(y=np.asarray(y, dtype="float64"))
        self.prevalence_ = float(k["y"].mean())
        full = k.groupby(self.keys)["y"].agg(["mean", "size"]).reset_index()
        self.full_ = full[full["size"] >= MIN_CELL_B1].reset_index(drop=True)
        self.fallback_ = k.groupby(self.fallback)["y"].agg(["mean", "size"]).reset_index()
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        k = self._frame(frame)
        p = k.merge(self.full_[[*self.keys, "mean"]], on=self.keys, how="left")["mean"]
        fb = k.merge(self.fallback_[[*self.fallback, "mean"]], on=self.fallback, how="left")["mean"]
        return p.fillna(fb).fillna(self.prevalence_).to_numpy()

    def to_json(self) -> dict:
        return dict(keys=self.keys, fallback=self.fallback, fixed=self.fixed, cuts=self.cuts_,
                    prevalence=self.prevalence_, full=self.full_.to_dict("records"),
                    fallback_cells=self.fallback_.to_dict("records"))

    @classmethod
    def from_json(cls, d: dict) -> "B1Var":
        b = cls(d["keys"], d["fallback"], d["fixed"])
        b.cuts_, b.prevalence_ = d["cuts"], float(d["prevalence"])
        b.full_ = pd.DataFrame(d["full"], columns=[*b.keys, "mean", "size"])
        b.fallback_ = pd.DataFrame(d["fallback_cells"], columns=[*b.fallback, "mean", "size"])
        for t, cols in ((b.full_, b.keys), (b.fallback_, b.fallback)):
            for c in cols:
                t[c] = t[c].astype(int) if c == "t20_decile" else t[c].astype(str)
        return b


def b2_score(frame: pd.DataFrame) -> np.ndarray:
    return frame["drift_15_20_vs_5_10"].to_numpy(dtype="float64")
