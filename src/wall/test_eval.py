"""Helpers of the single test evaluation (session 3, analysis plan v1 §6-§7, D32).

- Edition bootstrap (D32a): resamples are counts of draws per edition; each runner enters a resample with
  the count of its edition as a sample weight, so every PR-AUC is sklearn's average_precision_score
  (D32 a-prime), the function used at validation (wall.evaluate.pr_auc).
- p-value, percentile CI, Holm correction.
- Net benefit (decision curves), vectorised M3 exceedance, drift bands of B2.
- Interpretation (D32j): blocks of features, M1 additive logit contributions and average marginal
  effects, M2 TreeSHAP block importance, agreement of the two.
Pure functions on arrays; no per-runner output leaves these helpers except through aggregates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from wall.ladder import M1_CAT, M1_LINEAR, M1_SPLINE

BLOCKS = {
    "pacing": ["pace_0_5", "pace_5_10", "pace_10_15", "pace_15_20", "drift_15_20_vs_5_10", "cv_pace_0_20"],
    "level": ["t20_s", "t20_pct_rank_edition_sex", "goal_gap_min"],
    "demographics": ["sex", "age_band_common"],
    "conditions_field": ["temp_c", "edition_median_drift"],
    "race": ["race"],
}
BLOCK_OF = {f: b for b, fs in BLOCKS.items() for f in fs}
INTERACTIONS = [("drift_15_20_vs_5_10", "temp_c"), ("sex", "t20_s")]
CONTINUOUS = M1_SPLINE + M1_LINEAR
DRIFT_BANDS = [-np.inf, 0.98, 1.00, 1.02, 1.05, 1.10, np.inf]
DRIFT_LABELS = ["< 0.98", "0.98-1.00", "1.00-1.02", "1.02-1.05", "1.05-1.10", ">= 1.10"]


# ---------------------------------------------------------------- bootstrap


def bootstrap_counts(n_editions: int, n_resamples: int, seed: int) -> np.ndarray:
    """(n_resamples x n_editions) number of draws of each edition, drawn with replacement."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_editions, size=(n_resamples, n_editions))
    return np.stack([np.bincount(d, minlength=n_editions) for d in draws])


def weighted_scores(y, p, w) -> tuple[float, float]:
    """(PR-AUC, ROC-AUC) with sample weights; rows of weight 0 are dropped first."""
    w = np.asarray(w, dtype="float64")
    k = w > 0
    y, p, w = np.asarray(y)[k].astype(int), np.asarray(p, dtype="float64")[k], w[k]
    return (float(average_precision_score(y, p, sample_weight=w)),
            float(roc_auc_score(y, p, sample_weight=w)))


def weighted_pr(y, p, w) -> float:
    """PR-AUC (sklearn average precision, D32 a-prime) with sample weights; rows of weight 0 dropped first."""
    w = np.asarray(w, dtype="float64")
    k = w > 0
    return float(average_precision_score(np.asarray(y)[k].astype(int), np.asarray(p, dtype="float64")[k],
                                         sample_weight=w[k]))


def weighted_capture(y, p, threshold: float, w) -> float:
    """Share of (weighted) walls among runners with score >= threshold."""
    y, w = np.asarray(y, dtype="float64"), np.asarray(w, dtype="float64")
    f = np.asarray(p, dtype="float64") >= threshold
    return float((w * y * f).sum() / (w * y).sum())


class TopShare:
    """D33: share of walls captured by the top `share` of (weighted) runners ranked by score.

    The score order is computed once; each call with new weights (bootstrap draws) costs two cumulative
    sums. Ties at the boundary are included fractionally, so exactly `share` of the weighted runners
    is flagged: this is the expected capture under random tie-breaking (B1 has few distinct values)."""

    def __init__(self, y, p, ed, share: float = 0.1):
        order = np.argsort(-np.asarray(p, dtype="float64"), kind="stable")
        s = np.asarray(p, dtype="float64")[order]
        self.y = np.asarray(y, dtype="float64")[order]
        self.ed = np.asarray(ed)[order]
        self.share = share
        new = np.r_[True, s[1:] != s[:-1]]
        starts = np.flatnonzero(new)
        ends = np.r_[starts[1:] - 1, len(s) - 1]
        block = np.cumsum(new) - 1
        self.start, self.end = starts[block], ends[block]

    def capture(self, w_edition=None) -> float:
        w = np.ones(len(self.y)) if w_edition is None else np.asarray(w_edition, dtype="float64")[self.ed]
        cw, cy = np.cumsum(w), np.cumsum(w * self.y)
        target = self.share * cw[-1]
        k = min(int(np.searchsorted(cw, target)), len(cw) - 1)
        a, b = self.start[k], self.end[k]
        w_above = cw[a - 1] if a > 0 else 0.0
        y_above = cy[a - 1] if a > 0 else 0.0
        w_blk, y_blk = cw[b] - w_above, cy[b] - y_above
        frac = (target - w_above) / w_blk if w_blk > 0 else 0.0
        return float((y_above + frac * y_blk) / cy[-1])


def top_overlap(p1, p2, share: float = 0.1) -> float:
    """D34c: share of the runners in model 1's top `share` who are also in model 2's top `share`
    (top k = round(share x n) runners by score, stable order). Chance level = share."""
    p1, p2 = np.asarray(p1, dtype="float64"), np.asarray(p2, dtype="float64")
    k = int(round(share * len(p1)))
    a = np.argsort(-p1, kind="stable")[:k]
    b = np.argsort(-p2, kind="stable")[:k]
    return float(len(np.intersect1d(a, b, assume_unique=True)) / k)


def edition_rates(t: pd.DataFrame, labels: list[str], edition_cols=("race", "year")) -> pd.DataFrame:
    """D34a: per edition, start temperature, number of runners and wall rate of each label."""
    g = t.groupby(list(edition_cols))
    out = g.agg(temp_c=("temp_c", "first"), runners=("temp_c", "size"), **{l: (l, "mean") for l in labels})
    return out.reset_index().dropna(subset=["temp_c"])


def rho_leave_one_out(eds: pd.DataFrame, label: str) -> pd.DataFrame:
    """D34a: Spearman rho (temperature vs wall rate) on all editions, then without each edition in turn."""
    from scipy.stats import spearmanr
    rows = [dict(left_out="none", spearman_rho=spearmanr(eds["temp_c"], eds[label])[0])]
    for i in range(len(eds)):
        e = eds.drop(index=eds.index[i])
        rows.append(dict(left_out=f"{eds['race'].iloc[i]} {eds['year'].iloc[i]}",
                         spearman_rho=spearmanr(e["temp_c"], e[label])[0]))
    return pd.DataFrame(rows).assign(label=label)


def course_replication(test: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """D34b: V2 ratio (share of onsets on a climb / mean share on the same segment in flat races), test vs
    training. Replicated = both ratios on the same side of 1; not applicable when no onset is possible
    on that segment for the label (ratio undefined in both periods)."""
    k = ["label", "race", "segment"]
    m = train.dropna(subset=["race"]).merge(test.dropna(subset=["race"]), on=k, suffixes=("_train", "_test"))
    ok = m.ratio_train.notna() & m.ratio_test.notna()
    m["replicated"] = np.where(ok, np.where((m.ratio_train > 1) == (m.ratio_test > 1), "yes", "no"), "not applicable")
    return m[[*k, "ratio_train", "ratio_test", "replicated"]]


def p_value(deltas) -> float:
    """D32a: 2 x share of resamples with delta <= 0, capped at 1."""
    d = np.asarray(deltas, dtype="float64")
    return float(min(1.0, 2 * np.mean(d <= 0)))


def percentile_ci(values, level: float = 0.95) -> tuple[float, float]:
    a = (1 - level) / 2
    lo, hi = np.quantile(np.asarray(values, dtype="float64"), [a, 1 - a])
    return float(lo), float(hi)


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvals, dtype="float64")
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------- decision curves, M3, B2


def net_benefit(y, p, thresholds) -> pd.DataFrame:
    """Net benefit of flagging runners with p >= t, and of flagging everyone, for each threshold t."""
    y = np.asarray(y, dtype="float64")
    p = np.asarray(p, dtype="float64")
    n, prev = len(y), y.mean()
    rows = []
    for t in thresholds:
        f = p >= t
        tp, fp = (y * f).sum(), ((1 - y) * f).sum()
        odds = t / (1 - t)
        rows.append(dict(threshold=float(t), net_benefit=float(tp / n - fp / n * odds),
                         treat_all=float(prev - (1 - prev) * odds), flagged_share=float(f.mean())))
    return pd.DataFrame(rows)


def exceedance(quantiles: np.ndarray, taus, s: float) -> np.ndarray:
    """Vectorised wall.evaluate.exceedance_probability: P(S > s) by monotone linear interpolation of
    the CDF between sorted quantiles, held at the first / last tau outside the predicted range."""
    q = np.sort(np.asarray(quantiles, dtype="float64"), axis=1)
    t = np.asarray(taus, dtype="float64")
    K = q.shape[1]
    k = (q <= s).sum(axis=1)
    cdf = np.where(k == 0, t[0], t[-1]).astype("float64")
    mid = (k > 0) & (k < K)
    j = k[mid] - 1
    r = np.arange(len(q))[mid]
    lo, hi = q[r, j], q[r, j + 1]
    cdf[mid] = t[j] + (s - lo) / (hi - lo) * (t[j + 1] - t[j])
    return 1 - cdf


def drift_band_table(drift, y, min_n: int = 10) -> pd.DataFrame:
    """Observed wall rate by drift band (B2 self-diagnosis); cells < min_n suppressed."""
    band = pd.cut(np.asarray(drift, dtype="float64"), DRIFT_BANDS, right=False, labels=DRIFT_LABELS)
    t = (pd.DataFrame({"band": band, "y": np.asarray(y, dtype="float64")})
         .groupby("band", observed=False)["y"].agg(["size", "sum"]).reset_index())
    t.columns = ["drift_band", "runners", "walls"]
    t["wall_rate"] = t["walls"] / t["runners"]
    small = (t["runners"] < min_n) | ((t["walls"] > 0) & (t["walls"] < min_n))
    t.loc[small, ["runners", "walls", "wall_rate"]] = np.nan
    return t


# ---------------------------------------------------------------- interpretation


def m1_column_features(pipe) -> list[tuple[str, ...]]:
    """Raw feature(s) behind each column of the fitted M1 design matrix (cold start, no history)."""
    prep = pipe[0]
    cols: list[tuple[str, ...]] = []
    for name, trans, feats in prep.transformers_:
        if name == "remainder":
            continue
        if name == "spline":
            names = trans["ns"].get_feature_names_out(list(feats))
            cols += [(n.rsplit("_ns", 1)[0],) for n in names]
        elif name == "linear":
            cols += [(f,) for f in feats]
        elif name == "cat":
            for i, f in enumerate(trans.feature_names_in_):
                drop = trans.drop_idx_ is not None and trans.drop_idx_[i] is not None
                cols += [(f,)] * (len(trans.categories_[i]) - int(drop))
        elif name == "inter":
            cols += list(INTERACTIONS)
        else:
            raise ValueError(f"unexpected M1 block {name!r} (history models are not interpreted here)")
    return cols


def m1_contributions(pipe, X: pd.DataFrame) -> pd.DataFrame:
    """Additive contributions to the logit of M1, per raw feature, relative to the sample mean of each
    design column; interaction columns split equally between their two features (D32j)."""
    Z = np.asarray(pipe[0].transform(X), dtype="float64")
    coef = pipe[-1].coef_[0]
    cols = m1_column_features(pipe)
    if len(cols) != Z.shape[1]:
        raise ValueError(f"design has {Z.shape[1]} columns, mapping has {len(cols)}")
    C = (Z - Z.mean(axis=0)) * coef
    feats = list(dict.fromkeys(f for c in cols for f in c))
    out = pd.DataFrame(0.0, index=range(len(X)), columns=feats)
    for j, fs in enumerate(cols):
        for f in fs:
            out[f] += C[:, j] / len(fs)
    return out


def block_importance(contrib: pd.DataFrame) -> pd.Series:
    """Mean |sum of the contributions of a block| over runners, per block."""
    out = {}
    for b, fs in BLOCKS.items():
        fs = [f for f in fs if f in contrib]
        if fs:
            out[b] = float(contrib[fs].sum(axis=1).abs().mean())
    return pd.Series(out)


def m1_ame(pipe, X: pd.DataFrame, cols: list[str], h_sd: float = 0.1) -> pd.DataFrame:
    """M1 average marginal effects on the probability scale: continuous features, central finite
    difference of +/- h_sd standard deviations, expressed per standard deviation; categorical features,
    mean change vs the reference (first) level."""
    from wall.ladder import m1_input
    rows = []
    for c in [c for c in CONTINUOUS if c in cols]:
        h = h_sd * float(X[c].std())
        up, dn = X.copy(), X.copy()
        up[c] = X[c] + h
        dn[c] = X[c] - h
        d = pipe.predict_proba(m1_input(up, cols))[:, 1] - pipe.predict_proba(m1_input(dn, cols))[:, 1]
        rows.append(dict(feature=c, level="per +1 SD", sd=float(X[c].std()), ame=float(d.mean() / (2 * h_sd))))
    enc = pipe[0].named_transformers_["cat"]
    for i, c in enumerate(enc.feature_names_in_):
        levels = list(enc.categories_[i])
        ref = levels[0]
        base = X.copy()
        base[c] = ref
        p0 = pipe.predict_proba(m1_input(base, cols))[:, 1]
        for lv in levels[1:]:
            alt = X.copy()
            alt[c] = lv
            d = pipe.predict_proba(m1_input(alt, cols))[:, 1] - p0
            rows.append(dict(feature=c, level=f"{lv} vs {ref}", sd=np.nan, ame=float(d.mean())))
    return pd.DataFrame(rows)


def shap_by_feature(contrib: np.ndarray, features: list[str]) -> pd.DataFrame:
    """LightGBM pred_contrib output (n x (F + 1), last column = expected value) as a frame."""
    return pd.DataFrame(np.asarray(contrib)[:, :len(features)], columns=features)


def agreement(m1_blocks: pd.Series, m2_blocks: pd.Series, m1_ame_df: pd.DataFrame,
              m2_shap: pd.DataFrame, X: pd.DataFrame) -> dict:
    """D32j: same story = rank agreement of the blocks, same top block, and same sign for each
    continuous feature (M1 average marginal effect vs Spearman(feature value, M2 SHAP value))."""
    common = m1_blocks.index.intersection(m2_blocks.index)
    rho = float(spearmanr(m1_blocks[common], m2_blocks[common])[0])
    signs = []
    for c in CONTINUOUS:
        if c not in m2_shap:
            continue
        a = m1_ame_df[(m1_ame_df.feature == c)]["ame"].iloc[0]
        r = float(spearmanr(X[c].to_numpy("float64"), m2_shap[c].to_numpy("float64"))[0])
        signs.append(dict(feature=c, m1_ame_per_sd=a, m2_spearman_value_shap=r,
                          same_sign=bool(np.sign(a) == np.sign(r))))
    s = pd.DataFrame(signs)
    return dict(block_rank_spearman=rho, top_block_m1=str(m1_blocks.idxmax()), top_block_m2=str(m2_blocks.idxmax()),
                same_top_block=bool(m1_blocks.idxmax() == m2_blocks.idxmax()),
                continuous_same_sign=int(s["same_sign"].sum()), continuous_features=int(len(s)), signs=s)
