"""Robustness variants (session 4, D35) and subgroups (D36): transforms, baselines, guard, report helpers."""
import json

import numpy as np
import pandas as pd
import pytest

from wall import baselines as BL
from wall import features as FT
from wall import guard as G
from wall import labels as L
from wall import ladder as LD
from wall import robustness as RB
from wall import robustness_report as RR
from wall import subgroups as SG
from wall.run_robustness import build_manifest


def frame(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    f = pd.DataFrame({c: rng.normal(5, 1, n) for c in LD.M1_SPLINE + LD.M1_LINEAR})
    f["drift_15_20_vs_5_10"] = rng.normal(1.02, 0.04, n)
    f["t20_s"] = rng.normal(7000, 900, n)
    f["sex"] = rng.choice(["F", "M"], n)
    f["age_band_common"] = rng.choice(["<40", "40-49", "50-59"], n)
    f["race"] = rng.choice(["A", "B", "C"], n)
    f["year"] = rng.choice([2015, 2016], n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(3 * (f["drift_15_20_vs_5_10"] - 1.02) / 0.04 - 1)))).astype(int)
    return f, y


def test_main_feature_lists_unchanged_by_variant_feature():
    assert RB.RANK_ALL not in FT.cold_start_names() and RB.RANK_ALL not in FT.history_names()
    FT.check_columns([RB.RANK_ALL])
    assert LD.m1_columns() == LD.M1_SPLINE + LD.M1_LINEAR + LD.M1_CAT


@pytest.mark.parametrize("r", ["R1", "R2", "R3"])
def test_variant_m1_pipelines_fit(r):
    f, y = frame()
    f = RB.add_rank_all(f)
    cols = RB.columns(r, False)
    feats = LD.m1_columns(**cols)
    for d in cols["drop"]:
        assert d not in feats
    pipe = LD.m1_pipeline(1.0, **cols).fit(LD.m1_input(f, feats), y)
    p = pipe.predict_proba(LD.m1_input(f, feats))[:, 1]
    assert p.shape == (len(f),) and np.isfinite(p).all()
    used = pipe[0].transformers_[[n for n, *_ in pipe[0].transformers_].index("inter")][2]
    assert ("sex" in used) == (r != "R1") and ("temp_c" in used) == (r != "R2")


def test_lgb_columns_variant():
    c = LD.lgb_columns(drop=("sex", "t20_pct_rank_edition_sex"), extra=(RB.RANK_ALL,))
    assert "sex" not in c and c[-1] == RB.RANK_ALL and len(c) == len(FT.cold_start_names()) - 1


def test_add_rank_all():
    f = pd.DataFrame(dict(race=["A"] * 4 + ["B"] * 2, year=[1] * 6, t20_s=[4, 1, 3, 2, 9, 8],
                          sex=["M", "F", "M", "F", "M", "M"]))
    r = RB.add_rank_all(f)[RB.RANK_ALL].tolist()
    assert r == pytest.approx([1.0, 0.25, 0.75, 0.5, 1.0, 0.5])


def test_b1var_nosex_fixed_and_roundtrip():
    f, y = frame(6000)
    b = BL.B1Var(keys=("t20_decile", "age_band_common"), fallback=("t20_decile",)).fit(f, y)
    assert "sex" not in b.full_.columns
    b2 = BL.B1Var.from_json(json.loads(json.dumps(b.to_json())))
    assert np.allclose(b.predict(f), b2.predict(f))
    fx = BL.B1Var(fixed=True).fit(f, y)
    assert len(fx.cuts_) == 9
    g = f.copy()
    g["t20_s"] = 1e9                                    # beyond every training cut -> top decile
    assert (fx._frame(g)["t20_decile"] == 9).all()
    main = BL.B1().fit(f, y)
    assert np.allclose(BL.B1Var().fit(f, y).predict(f), main.predict(f))


def test_peer_groups_by_sex_and_gamma():
    rng = np.random.default_rng(3)
    n = 6000
    lab = pd.DataFrame(dict(race="A", year=2015, sex=rng.choice(["M", "F", "X"], n, p=[0.5, 0.45, 0.05]),
                            split_20km_s=rng.normal(7000, 800, n)))
    g = RB.peer_groups_by_sex(lab)
    assert g[lab.sex == "X"].isna().all()
    assert g[lab.sex == "F"].dropna().min() >= 100 and g[lab.sex == "M"].dropna().max() < 100
    d = pd.DataFrame(rng.normal(0.1, 0.2, (n, 9)), columns=[c.replace("pace_", "D_", 1) for c in RB.PACE_COLS])
    assert RB.wall_v2_gamma(d, 0.0625).equals(L.wall_v2(d, 0.25, 0.0625)["wall_v2"])


def test_model_list_and_names():
    ml = RB.model_list()
    assert len(ml) == 39 and len({m["file"] for m in ml}) == 39
    assert {m["r"] for m in ml} == {f"R{i}" for i in range(1, 9)}
    assert all(m["base_label"] == "wall_v2" for m in ml if m["label"] in RB.ROB_LABELS)


def test_robustness_guard(tmp_path, monkeypatch):
    with pytest.raises(G.TestAccessError):
        G.assert_robustness_access(tmp_path / "manifest.json", tag_check=lambda t: True)
    monkeypatch.setattr(G, "assert_test_access", lambda m=None, t=None: None)
    with pytest.raises(G.TestAccessError, match="p06-robustness-frozen"):
        G.assert_robustness_access(tmp_path / "manifest.json", tag_check=lambda t: t != G.ROBUSTNESS_TAG)
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "manifest.json").write_text(json.dumps({"models": [{"file": "a.txt", "sha256": G.sha256(tmp_path / "a.txt")}]}))
    G.assert_robustness_access(tmp_path / "manifest.json", tag_check=lambda t: True)
    (tmp_path / "a.txt").write_text("y")
    with pytest.raises(G.TestAccessError, match="hash mismatch"):
        G.assert_robustness_access(tmp_path / "manifest.json", tag_check=lambda t: True)


def test_build_manifest_refuses_unknown_files(tmp_path, monkeypatch):
    import wall.run_robustness as RR_
    monkeypatch.setattr(RR_, "git_head", lambda: "abc")
    models, tasks = tmp_path / "m", tmp_path / "t"
    models.mkdir(), tasks.mkdir()
    (models / "R2_m1_wall_v2.joblib").write_bytes(b"1")
    (tasks / "train__R2_m1_wall_v2.json").write_text(json.dumps(
        {"status": "done", "result": {"r": "R2", "model": "M1", "files": ["R2_m1_wall_v2.joblib"], "C": 10}}))
    out = build_manifest(models, tasks)
    m = json.loads((models / "manifest.json").read_text())
    assert out["models"] == 1 and m["models"][0]["C"] == 10 and len(m["models"][0]["sha256"]) == 64
    (models / "stray.txt").write_text("x")
    with pytest.raises(RuntimeError):
        build_manifest(models, tasks)


def test_subgroup_cell_stats_and_suppression():
    rng = np.random.default_rng(0)
    y = rng.binomial(1, 0.3, 2000)
    p = np.clip(0.3 + 0.2 * (y - 0.3) + rng.normal(0, 0.1, 2000), 0.01, 0.99)
    ed = rng.integers(0, 5, 2000)
    s = SG.cell_stats(y, p, ed, 30, 1)
    assert not s["suppressed"] and s["pr_ci_low"] <= s["pr_auc"] <= s["pr_ci_high"] + 0.05
    assert s["pr_over_prevalence"] == pytest.approx(s["pr_auc"] / y.mean())
    y2 = np.r_[np.ones(5), np.zeros(100)].astype(int)
    assert SG.cell_stats(y2, np.linspace(0, 1, 105), np.zeros(105, int), 10, 1)["suppressed"]


def test_d36_calibration_breakdown():
    from wall import calibration_d36 as CD
    metrics = pd.DataFrame(dict(model=["M1", "M1", "M2"], stage=["raw", "raw", "platt"],
                                population=["all", "history", "all"], label=["wall_v2"] * 3, n=[100, 50, 100],
                                calibration_slope=[1.0, 0.5, 1.0], calibration_intercept=[-0.15, 0.0, 0.0],
                                observed_expected=[0.9, 1.0, 1.0]))
    sub = pd.DataFrame(dict(label="wall_v2", model=["M1", "M1", "M2", "M2"], population="all", dimension="sex",
                            level=["F", "M", "F", "M"], runners=50, walls=10, prevalence=0.2,
                            suppressed=[False, False, False, True], calibration_slope=[1.0, 0.7, 1.0, 1.0],
                            calibration_intercept=[-0.16, -0.15, 0.12, 0.0], observed_expected=1.0))
    c = CD.breakdown(sub, metrics)
    assert len(c) == 3                                           # suppressed cell dropped
    m1f, m1m, m2f = c.iloc[0], c.iloc[1], c.iloc[2]
    assert m1f.outside_rule and m1f.intercept_outside and not m1f.own_miscalibration   # inherits the global offset
    assert m1m.slope_outside and m1m.own_slope and not m1m.own_intercept
    assert m2f.intercept_outside and m2f.own_intercept and not m2f.global_outside_rule
    s = CD.summary(c).set_index("model")
    assert s.loc["M1", "both"] == 1 and s.loc["M1", "intercept_only"] == 1 and s.loc["M2", "own_miscalibration"] == 1
    d = CD.by_dimension(c).iloc[0]
    assert (d.cells, d.outside_rule, d.own_miscalibration, d.cells_m2, d.own_miscalibration_m2) == (3, 3, 2, 1, 1)
    r = CD.remaining(c)
    assert list(r.model) == ["M2"] and list(r.level) == ["F"]


def test_report_synthesis_and_flag():
    conf = pd.DataFrame(dict(test=["H1-a", "H1-b", "H2-a", "H2-b"], delta_pr=[0.1, 0.04, 0.03, 0.02],
                             delta_pr_ci_low=[0.05] * 4, delta_pr_ci_high=[0.2] * 4))
    comp = pd.DataFrame(dict(r=["R6", "R2"], family=["H1", "H1"], label=[RB.R6_LABEL, "wall_smyth30"],
                             population=["main test"] * 2, model=["R6 M1", "R2 M1"], reference=["R6 B1", "main B1"],
                             delta_pr=[0.03, -0.01], delta_pr_ci_low=[0.02, -0.02], delta_pr_ci_high=[0.04, 0.01],
                             delta_cap=[0.1, 0.0], delta_cap_ci_low=[0.05, -0.01], delta_cap_ci_high=[0.12, 0.01],
                             conclusion_holds=[True, False]))
    s = RR.synthesis(comp, conf)
    assert list(s["conclusion holds"]) == ["yes", "no"]
    assert s.iloc[0]["main result (Δ PR-AUC, 95 % CI)"].startswith("H1-b")
    assert RR.calibration_flag(1.0, 0.0) == "" and RR.calibration_flag(0.6, 0.0) != ""
