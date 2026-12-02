"""Feasibility step 4: F5 (mixture threshold) and F6 (construct validity V1-V6), protocol §4.5, §4.7.

TRAINING editions only (D10, D21). Nothing here is fitted on, or reported for, validation or test
editions, and no model performance is computed. labels.yaml is never written here.

F5 (D17): one two-component Gaussian mixture on x = log(1 + M_i), pooled over training editions.
m* = the point between the two component means where the posterior of the upper ("collapse")
component equals 0.5; delta = exp(m*) - 1; gamma = gamma_factor * delta. BIC of 2 vs 3 components.
No crossing between the means or a degenerate fit -> delta = fallback_delta, flagged.
D25: the two-population assumption is not met (unimodal), so the mixture is a diagnostic only and
wall_v2 uses the frozen delta of labels.yaml (D17 fallback 0.25, gamma 0.125); no soft label.

F6 labels: wall_smyth30, wall_smyth20, wall_v2 (frozen delta), wall_rel, wall_felt30.

Outputs: outputs/tables/f5_*.csv, f6_*.csv (aggregates only). The mixture figure is drawn in notebook 00.

Usage:
    python -m wall.f5f6
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, spearmanr
from sklearn.mixture import GaussianMixture

from wall import labels as L
from wall.config import load_labels, project_path
from wall.data import EDITION, KEYS, load_base
from wall.f3 import prevalence

F6_LABELS = ["wall_smyth30", "wall_smyth20", "wall_v2", "wall_rel", "wall_felt30"]
# V2 course classes, final list (checkpoint 4; sources in research/feasibility/F5_F6_mixture_validity.md):
# climbs confirmed by the user, Marine Corps uphill finish confirmed by course sources; Rotterdam is not
# flat (Erasmus Bridge crossed again between the 25 and 30 km checkpoints).
HILLY_SEGMENTS = [("Boston", "25_30"), ("Boston", "30_35"), ("New York", "20_25"), ("New York", "35_40"),
                  ("Marine Corps", "40_F")]
FLAT_RACES = ["Amsterdam", "Berlin", "Chicago", "Eindhoven", "Hamburg"]
SEGMENT_OF_KM = {20: "20_25", 25: "25_30", 30: "30_35", 35: "35_40", 40: "40_F"}


# ------------------------------------------------------------------------------------------ F5
def fit_mixture(m: pd.Series, labels: dict | None = None, seed: int = 0) -> dict:
    """D17 mixture on log(1 + M). Returns parameters, m*, delta, gamma, BIC and flags."""
    labels = labels or load_labels()
    mx, w = labels["mixture"], labels["wall_v2"]
    x = np.log1p(m.dropna().to_numpy(dtype="float64")).reshape(-1, 1)
    fits = {k: GaussianMixture(k, random_state=seed, n_init=3).fit(x) for k in mx["report_bic_components"]}
    g = fits[mx["n_components"]]
    mu, sd, wt = g.means_.ravel(), np.sqrt(g.covariances_.ravel()), g.weights_.ravel()
    lo, hi = np.argsort(mu)

    def post_hi(v: float) -> float:
        a = wt[hi] * norm.pdf(v, mu[hi], sd[hi])
        b = wt[lo] * norm.pdf(v, mu[lo], sd[lo])
        return a / (a + b) - mx["posterior_threshold"]

    flag = None
    if min(wt) < 0.005 or not g.converged_:
        flag = "degenerate fit"
    elif np.sign(post_hi(mu[lo])) == np.sign(post_hi(mu[hi])):
        flag = "no crossing between the means"
    m_star = brentq(post_hi, mu[lo], mu[hi]) if flag is None else np.nan
    delta = float(np.expm1(m_star)) if flag is None else float(mx["fallback_delta"])
    return dict(n=len(x), mean_low=mu[lo], sd_low=sd[lo], weight_low=wt[lo],
                mean_high=mu[hi], sd_high=sd[hi], weight_high=wt[hi], m_star=m_star,
                delta=delta, gamma=w["gamma_factor"] * delta, flag=flag or "",
                **{f"bic_{k}": f.bic(x) for k, f in fits.items()}, _model=g, _hi=hi, _x=x)


def three_component(x: np.ndarray, seed: int = 0) -> pd.DataFrame:
    """§4.5 sensitivity: three-component mixture. Components sorted by mean; for the top component,
    the point between its mean and the middle mean where its posterior = 0.5 (delta_top)."""
    g = GaussianMixture(3, random_state=seed, n_init=3).fit(x)
    mu, sd, wt = g.means_.ravel(), np.sqrt(g.covariances_.ravel()), g.weights_.ravel()
    o = np.argsort(mu)

    def post_top(v: float) -> float:
        dens = wt * norm.pdf(v, mu, sd)
        return dens[o[2]] / dens.sum() - 0.5

    a, b = mu[o[1]], mu[o[2]]
    m = brentq(post_top, a, b) if np.sign(post_top(a)) != np.sign(post_top(b)) else np.nan
    row = {f"{k}_{i}": v for i, j in enumerate(o) for k, v in
           [("mean", mu[j]), ("sd", sd[j]), ("weight", wt[j])]}
    return pd.DataFrame([dict(**row, m_star_top=m, delta_top=np.expm1(m))]).round(5)


def mixture_figure(fit: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = fit["_x"].ravel()
    lo_q, hi_q = np.quantile(x, [0.0005, 0.9995])
    grid = np.linspace(lo_q, hi_q, 600)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    ax.hist(x[(x >= lo_q) & (x <= hi_q)], bins=200, density=True, color="#d9d9d9", edgecolor="none",
            label="Training runners")
    for name, c in [("low", "#257de0"), ("high", "#f47230")]:
        ax.plot(grid, fit[f"weight_{name}"] * norm.pdf(grid, fit[f"mean_{name}"], fit[f"sd_{name}"]),
                color=c, lw=2, label={"low": "Normal fade component", "high": "Collapse component"}[name])
    if np.isfinite(fit["m_star"]):
        ax.axvline(fit["m_star"], color="#191919", lw=1, ls="--")
        ax.annotate(f"posterior 0.5: δ = {fit['delta']:.3f}", (fit["m_star"], ax.get_ylim()[1] * 0.9),
                    xytext=(6, 0), textcoords="offset points", color="#191919", fontsize=9)
    ax.set_xlabel("log(1 + M), late excess slowdown 30–40 km vs peers")
    ax.set_ylabel("Density")
    ax.set_title("F5 — two-component mixture, training editions (≤ 2019)", loc="left", fontsize=11)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def decomposition(train: pd.DataFrame, d: pd.DataFrame, deltas: dict[str, float],
                  labels: dict | None = None) -> pd.DataFrame:
    """wall_v2 criteria added one by one, by t20 decile, for each delta (gamma = gamma_factor * delta)."""
    labels = labels or load_labels()
    out = []
    for name, delta in deltas.items():
        st = L.wall_v2_steps(d, delta, labels=labels)
        st["t20_decile"] = train["t20_decile"].to_numpy()
        g = st.groupby("t20_decile")[["step1_magnitude", "step2_no_recovery", "step3_abrupt"]].mean()
        allr = st[["step1_magnitude", "step2_no_recovery", "step3_abrupt"]].mean().rename("all")
        g = pd.concat([g, allr.to_frame().T])
        g["kept_by_recovery"] = g["step2_no_recovery"] / g["step1_magnitude"]
        g["kept_by_abrupt"] = g["step3_abrupt"] / g["step2_no_recovery"]
        out.append(g.reset_index(names="t20_decile").assign(delta_set=name, delta=delta,
                                                            gamma=labels["wall_v2"]["gamma_factor"] * delta))
    return pd.concat(out, ignore_index=True).round(4)


# ------------------------------------------------------------------------------------------ F6
def onset_for(train: pd.DataFrame, label: str) -> pd.Series:
    """Onset km of each positive: label-specific where defined, else NaN."""
    if label == "wall_smyth20":
        return train["onset_smyth20"]
    if label == "wall_smyth30":
        return train["onset_smyth30"]
    if label == "wall_v2":
        return train["onset_v2"]
    if label == "wall_felt30":
        return train["onset_felt30"]
    return pd.Series(np.nan, index=train.index)


def felt30_onset(train: pd.DataFrame, labels: dict) -> pd.Series:
    """First candidate segment (30-35, then 35-40) meeting the wall_felt30 rule; NaN if none."""
    f = labels["wall_felt30"]
    full = [c for c in train.columns if c.startswith("pace_") and not c.endswith("_F")]
    out = pd.Series(np.nan, index=train.index)
    for k in sorted(f["candidate_segments_km"], reverse=True):
        c = f"pace_{SEGMENT_OF_KM[k]}"
        ref = train[[x for x in full if x != c]].mean(axis=1)
        out = out.mask(train[c] / ref - 1 >= f["threshold"] - L.TIE_EPS, k)
    return out


def v1_onset(train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lab in F6_LABELS:
        pos = train[train[lab].fillna(False).astype(bool)]
        on = onset_for(pos, lab)
        if on.isna().all():
            rows.append(dict(label=lab, positives=len(pos), note="no onset by construction"))
            continue
        vc = on.value_counts(normalize=True).sort_index()
        rows.append(dict(label=lab, positives=len(pos), share_onset_ge_30=float((on >= 30).mean()),
                         **{f"share_onset_{int(k)}": v for k, v in vc.items()},
                         note="onset domain restricted by the definition" if lab != "wall_smyth20" else ""))
    return pd.DataFrame(rows).round(4)


def v2_course(train: pd.DataFrame, hilly=None, flat=None) -> pd.DataFrame:
    """Share of positives whose onset is on a known climb, vs the mean share on the same segment in
    flat races (ratio 1 = no course artefact). `hilly` / `flat` default to the F6 lists (H7 on test
    editions passes the lists restricted to the races present, D32k)."""
    hilly = HILLY_SEGMENTS if hilly is None else hilly
    flat = FLAT_RACES if flat is None else flat
    rows = []
    for lab in F6_LABELS:
        pos = train[train[lab].fillna(False).astype(bool)].copy()
        pos["onset"] = onset_for(pos, lab).map(SEGMENT_OF_KM)
        if pos["onset"].isna().all():
            rows.append(dict(label=lab, note="no onset by construction"))
            continue
        share = pos.groupby("race")["onset"].value_counts(normalize=True)
        for race, seg in hilly:
            h = share.get((race, seg), 0.0)
            fm = np.mean([share.get((r, seg), 0.0) for r in flat])
            rows.append(dict(label=lab, race=race, segment=seg, share_hilly=h, share_flat_mean=fm,
                             ratio=h / fm if fm > 0 else np.nan))
    return pd.DataFrame(rows).round(4)


def v2_exceedance(train: pd.DataFrame, delta: float, labels: dict, hilly=None, flat=None) -> pd.DataFrame:
    """Segment-level V2 complement (works for every segment, including 40-finish where no wall can
    start): share of runners above the label's per-segment threshold on a climb vs the mean share on
    the same segment in flat races. Absolute: s >= Smyth threshold; field-normalised: D >= delta."""
    thr = labels["smyth"]["slowdown_threshold"]
    hilly = HILLY_SEGMENTS if hilly is None else hilly
    flat = FLAT_RACES if flat is None else flat
    rows = []
    for measure, prefix, cut in [("absolute s >= 0.25", "s", thr), ("field-normalised D >= delta", "D", delta)]:
        for race, seg in hilly:
            x = train[f"{prefix}_{seg}"] >= cut - L.TIE_EPS
            share = x.groupby(train["race"]).mean()
            fm = share[flat].mean()
            rows.append(dict(measure=measure, race=race, segment=seg, share_hilly=share[race],
                             share_flat_mean=fm, ratio=share[race] / fm))
    return pd.DataFrame(rows).round(4)


def delta_grid(d: pd.DataFrame, train: pd.DataFrame, labels: dict) -> pd.DataFrame:
    """D25 robustness grid: wall_v2 prevalence for each delta (gamma = gamma_factor * delta), pooled and
    for t20 deciles 0 and 9."""
    rows = []
    for dl in labels["wall_v2"]["delta_grid"]:
        w = L.wall_v2(d, dl, labels["wall_v2"]["gamma_factor"] * dl, labels)["wall_v2"].astype("float")
        dec = w.groupby(train["t20_decile"].to_numpy()).mean()
        rows.append(dict(delta=dl, gamma=labels["wall_v2"]["gamma_factor"] * dl, prevalence=w.mean(),
                         positives=int(w.sum()), decile0=dec.loc[0], decile9=dec.loc[9]))
    return pd.DataFrame(rows).round(4)


def v3_heat(train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    bands = pd.cut(train["temp_c"], [-np.inf, 10, 15, 20, np.inf], right=False,
                   labels=["<10", "10-15", "15-20", ">=20"])
    p = prevalence(train.assign(temp_band=bands.astype("string")), ["temp_band"], F6_LABELS)
    wide = p.pivot(index="temp_band", columns="label", values="prevalence")[F6_LABELS]
    eds = train.groupby(EDITION).agg(temp_c=("temp_c", "first"), **{l: (l, "mean") for l in F6_LABELS})
    eds = eds.dropna(subset=["temp_c"])
    rho = pd.DataFrame([dict(label=l, editions=len(eds), spearman_rho=spearmanr(eds["temp_c"], eds[l])[0],
                             p_value=spearmanr(eds["temp_c"], eds[l])[1]) for l in F6_LABELS]).round(4)
    tb = train.assign(temp_band=bands.astype("string"), ed=train["race"] + train["year"].astype(str))
    n = tb.groupby("temp_band").agg(runners=("ed", "size"), editions=("ed", "nunique"))
    return {"f6_v3_heat_bands_train": wide.join(n).reset_index().round(4), "f6_v3_heat_edition_rho_train": rho}


def v4_repeatability(train: pd.DataFrame) -> pd.DataFrame:
    """Odds ratio of a wall in the runner's next training edition given a wall in the current one
    (main links only, consecutive pairs of a person's editions in the training pacing sample)."""
    t = train[train["link_main"].astype(bool) & train["person_id"].notna()]
    t = t.sort_values(["person_id", "race_date", "year"])
    rows = []
    for lab in F6_LABELS:
        cur = t[lab].astype("float")
        nxt = t.groupby("person_id")[lab].shift(-1).astype("float")
        ok = cur.notna() & nxt.notna()
        a = int(((cur == 1) & (nxt == 1))[ok].sum()); b = int(((cur == 1) & (nxt == 0))[ok].sum())
        c = int(((cur == 0) & (nxt == 1))[ok].sum()); d = int(((cur == 0) & (nxt == 0))[ok].sum())
        orr = (a * d) / (b * c) if min(a, b, c, d) > 0 else np.nan
        se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d) if min(a, b, c, d) > 0 else np.nan
        rows.append(dict(label=lab, pairs=int(ok.sum()), p_next_given_wall=a / (a + b) if a + b else np.nan,
                         p_next_given_no_wall=c / (c + d) if c + d else np.nan, odds_ratio=orr,
                         or_ci_low=np.exp(np.log(orr) - 1.96 * se), or_ci_high=np.exp(np.log(orr) + 1.96 * se)))
    return pd.DataFrame(rows).round(4)


def v5_time_cost(train: pd.DataFrame, labels: dict) -> pd.DataFrame:
    """Minutes lost after 20 km vs the peer counterfactual: expected (finish - t20) = own base pace x
    22.195 km x the peers' median fade factor F = ((finish - t20) / 22.195) / base pace."""
    km = labels["geometry"]["finish_km"] - 20
    b = train["pace_5_10"] / (1 + train["s_5_10"])
    fade = (train["finish_s"] - train["split_20km_s"]) / km / b
    peer_f = fade.groupby([train["race"], train["year"], train["peer_group"]]).transform("median")
    cost = ((train["finish_s"] - train["split_20km_s"]) - b * km * peer_f) / 60
    rows = []
    for lab in F6_LABELS:
        for val, g in cost.groupby(train[lab]):
            q = g.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
            rows.append(dict(label=lab, positive=bool(val), runners=len(g), p10=q[0.1], p25=q[0.25],
                             median=q[0.5], p75=q[0.75], p90=q[0.9]))
    return pd.DataFrame(rows).round(2)


def v6_ability(train: pd.DataFrame) -> pd.DataFrame:
    p = prevalence(train, ["t20_decile"], F6_LABELS)
    w = p.pivot(index="t20_decile", columns="label", values="prevalence")[F6_LABELS]
    ratio = (w.loc[9] / w.loc[0]).rename("ratio_d9_d0")
    return pd.concat([w, ratio.to_frame().T]).reset_index(names="t20_decile").round(4)


# ------------------------------------------------------------------------------------------ run
def load_train(labels: dict) -> pd.DataFrame:
    lab = pd.read_parquet(project_path("data", "labels", "labels_core.parquet"))
    lab = lab[lab["period"] == "train"].reset_index(drop=True)
    base = load_base("core", [*KEYS, "person_id", "link_main", "temp_c", "race_date"])
    return lab.merge(base, on=KEYS, how="left", validate="one_to_one")


def run(labels: dict | None = None) -> dict[str, pd.DataFrame]:
    labels = labels or load_labels()
    train = load_train(labels)
    d = train[[c for c in train.columns if c.startswith("D_")]]
    fit = fit_mixture(train["late_excess"], labels)
    # The mixture figure is no longer written to outputs/figures/ (removed after the visual review of
    # 2026-12-01); the reference figure is the one of notebook 00 (section 6). mixture_figure() stays available.
    pub ={k: v for k, v in fit.items() if not k.startswith("_")}
    out = {"f5_mixture_train": pd.DataFrame([pub]).round(5)}
    out["f5_mixture3_sensitivity_train"] = three_component(fit["_x"])
    delta, gamma = labels["wall_v2"]["delta"], labels["wall_v2"]["gamma"]      # frozen (D25)
    out["f5_decomposition_by_t20_decile_train"] = decomposition(
        train, d, {"mixture_diagnostic": fit["delta"], "frozen_d25": delta}, labels)
    out["f5_delta_grid_train"] = delta_grid(d, train, labels)
    sens = []
    for f in labels["wall_v2"]["gamma_sensitivity_factors"]:
        w = L.wall_v2(d, delta, f * delta, labels)["wall_v2"]
        sens.append(dict(gamma_factor=f, gamma=f * delta, prevalence=float(w.mean())))
    out["f5_gamma_sensitivity_train"] = pd.DataFrame(sens).round(4)
    # labels at the frozen delta, for F6
    v2 = L.wall_v2(d, delta, gamma, labels)
    train["wall_v2"], train["onset_v2"] = v2["wall_v2"], v2["onset_v2"]
    train["typology"] = L.typology(d, train["wall_v2"], delta, labels)
    train["onset_felt30"] = felt30_onset(train, labels)
    ty = train["typology"].value_counts(normalize=True).rename("share").reset_index()
    out["f5_typology_frozen_train"] = ty.round(4)
    out["f6_prevalence_frozen_train"] = prevalence(train.assign(all="train"), ["all"], F6_LABELS).drop(
        columns=["all", "provisional_delta"])
    out["f6_v1_onset_train"] = v1_onset(train)
    out["f6_v2_course_train"] = v2_course(train)
    out["f6_v2_exceedance_train"] = v2_exceedance(train, delta, labels)
    out.update(v3_heat(train))
    out["f6_v4_repeatability_train"] = v4_repeatability(train)
    out["f6_v5_time_cost_train"] = v5_time_cost(train, labels)
    out["f6_v6_ability_train"] = v6_ability(train)
    return out


def main() -> int:
    project_path("outputs", "figures").mkdir(parents=True, exist_ok=True)
    out = project_path("outputs", "tables")
    for name, t in run().items():
        t.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}: {len(t)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
