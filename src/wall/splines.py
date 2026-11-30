"""Natural cubic spline basis (M1, plan v1 §5).

A natural cubic spline is a smooth curve made of cubic pieces joined at knots, constrained to be a
straight line beyond the outer knots, so it does not swing wildly at the edges of the data. With K
knots it has K - 1 basis columns besides the intercept; 4 degrees of freedom = 5 knots.
Knots are placed at training quantiles (Harrell's default positions for 5 knots: 5, 27.5, 50, 72.5,
95 %), fitted inside each training fold like every other preprocessing step (protocol §7.2).
Basis: Hastie, Tibshirani & Friedman, The Elements of Statistical Learning, eq. 5.4-5.5.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

HARRELL_QUANTILES = {3: (0.10, 0.50, 0.90), 4: (0.05, 0.35, 0.65, 0.95),
                     5: (0.05, 0.275, 0.50, 0.725, 0.95)}


def ns_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Natural cubic spline basis (len(knots) - 1 columns, no intercept), first column = x."""
    x = np.asarray(x, dtype="float64")
    k = np.asarray(knots, dtype="float64")
    scale = (k[-1] - k[0]) ** 2 or 1.0         # keeps the cubic terms on the scale of x

    def d(j):
        return ((np.clip(x - k[j], 0, None) ** 3 - np.clip(x - k[-1], 0, None) ** 3) / (k[-1] - k[j]))

    cols = [x] + [(d(j) - d(len(k) - 2)) / scale for j in range(len(k) - 2)]
    return np.column_stack(cols)


class NaturalSpline(BaseEstimator, TransformerMixin):
    """Column-wise natural cubic splines with `df` degrees of freedom (df + 1 knots at quantiles)."""

    def __init__(self, df: int = 4):
        self.df = df

    def fit(self, X, y=None):
        X = np.asarray(X, dtype="float64")
        q = HARRELL_QUANTILES[self.df + 1]
        self.knots_ = [np.unique(np.nanquantile(X[:, j], q)) for j in range(X.shape[1])]
        for j, k in enumerate(self.knots_):
            if len(k) < 3:
                raise ValueError(f"column {j}: fewer than 3 distinct knots")
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype="float64")
        return np.hstack([ns_basis(X[:, j], k) for j, k in enumerate(self.knots_)])

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else [f"x{j}" for j in range(self.n_features_in_)]
        return np.array([f"{n}_ns{i}" for n, k in zip(names, self.knots_) for i in range(len(k) - 1)])
