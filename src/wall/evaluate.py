"""Evaluation helpers (protocol §9.2).

Feasibility stage: PR-AUC and the leakage alarm used by the F13 smoke test, on training editions
only. Calibration, Brier decomposition and the cluster bootstrap are built after the plan freeze.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score


def pr_auc(y, p) -> float:
    return float(average_precision_score(np.asarray(y, dtype=int), np.asarray(p, dtype=float)))


def permuted_label_ok(pr: float, prevalence: float, tol: float = 0.01) -> bool:
    """F13: with a permuted label, PR-AUC must be within `tol` of the prevalence."""
    return abs(pr - prevalence) <= tol
