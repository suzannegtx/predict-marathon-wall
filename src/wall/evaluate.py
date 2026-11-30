"""Evaluation helpers (protocol §9.2, analysis plan v1 §5-§7).

- PR-AUC (average precision), ROC-AUC, Brier score, log loss.
- Calibration slope and intercept on the logit scale: slope from logit-linear recalibration
  y ~ a + b * logit(p); intercept = calibration-in-the-large, y ~ a + offset(logit(p)).
  "Acceptable" (plan v1 §7, H4): slope 0.8-1.2 and |intercept| < 0.1.
- O/E: observed / expected positives (calibration-in-the-large ratio, H4).
- Leakage alarm (plan v1 §5): PR-AUC > 0.90 or ROC-AUC > 0.95.
"""
from __future__ import annotations

import numpy as np
import statsmodels.api as sm
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

EPS = 1e-12
ALARM_PR_AUC = 0.90
ALARM_ROC_AUC = 0.95


def pr_auc(y, p) -> float:
    return float(average_precision_score(np.asarray(y, dtype=int), np.asarray(p, dtype=float)))


def permuted_label_ok(pr: float, prevalence: float, tol: float = 0.01) -> bool:
    """F13: with a permuted label, PR-AUC must be within `tol` of the prevalence."""
    return abs(pr - prevalence) <= tol


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype="float64"), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


def calibration(y, p) -> dict[str, float]:
    """Calibration slope and intercept (logit scale) and O/E."""
    y = np.asarray(y, dtype="float64")
    lp = logit(p)
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    intercept = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return dict(calibration_slope=float(slope), calibration_intercept=float(intercept),
                observed_expected=float(y.sum() / np.asarray(p, dtype="float64").sum()))


def calibration_ok(slope: float, intercept: float) -> bool:
    return 0.8 <= slope <= 1.2 and abs(intercept) < 0.1


def metrics(y, p, with_calibration: bool = True) -> dict[str, float]:
    """Standard metric set for a probability (or risk score when with_calibration=False)."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype="float64")
    out = dict(n=int(len(y)), positives=int(y.sum()), prevalence=float(y.mean()),
               pr_auc=pr_auc(y, p), roc_auc=float(roc_auc_score(y, p)))
    if with_calibration:
        pc = np.clip(p, EPS, 1 - EPS)
        out.update(brier=float(brier_score_loss(y, pc)), log_loss=float(log_loss(y, pc, labels=[0, 1])),
                   **calibration(y, pc))
    return out


def leakage_alarm(pr: float, roc: float) -> bool:
    return pr > ALARM_PR_AUC or roc > ALARM_ROC_AUC


def pinball(y, q, tau: float) -> float:
    """Quantile (pinball) loss."""
    d = np.asarray(y, dtype="float64") - np.asarray(q, dtype="float64")
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


def exceedance_probability(quantiles: np.ndarray, taus, s: float) -> np.ndarray:
    """M3: P(S > s) from predicted quantiles (rows x taus) by monotone linear interpolation of the
    conditional CDF between quantiles; crossing quantiles are sorted first (D30b). Outside the
    predicted range the CDF is held at the first / last tau (conservative, no extrapolation)."""
    q = np.sort(np.asarray(quantiles, dtype="float64"), axis=1)
    t = np.asarray(taus, dtype="float64")
    cdf = np.array([np.interp(s, row, t, left=t[0], right=t[-1]) for row in q])
    return 1 - cdf
