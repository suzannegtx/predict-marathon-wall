"""D37 post-hoc checks (decided after the independent review): specs, history transforms, guard."""
import json

import numpy as np
import pandas as pd
import pytest

from wall import guard as G
from wall import ladder as LD
from wall import posthoc as PH


def test_model_list_and_columns():
    ml = PH.model_list()
    assert len(ml) == 6 and len({m["file"] for m in ml}) == 6
    assert {(m["p"], m["model"]) for m in ml} == {("P2a", "M1-H"), ("P2b", "M1-H"), ("P2c", "M1")}
    abl = LD.m1_columns(**PH.columns("P2c"))
    assert abl == ["pace_0_5", "pace_5_10", "pace_10_15", "pace_15_20", "drift_15_20_vs_5_10", "cv_pace_0_20",
                   "t20_s", "sex", "age_band_common"]
    rt = LD.m1_columns(history=True, **PH.columns("P2b"))
    assert not set(PH.FIELD_CONTEXT) & set(rt) and "hist_n_earlier" in rt
    assert LD.m1_columns(history=True, **PH.columns("P2a")) == LD.m1_columns(history=True)


def test_ablation_pipeline_fits():
    rng = np.random.default_rng(0)
    n = 2000
    f = pd.DataFrame({c: rng.normal(5, 1, n) for c in LD.M1_SPLINE + LD.M1_LINEAR})
    f["sex"] = rng.choice(["F", "M"], n)
    f["age_band_common"] = rng.choice(["<40", "40-49"], n)
    f["race"] = rng.choice(["A", "B"], n)
    y = (rng.random(n) < 0.3).astype(int)
    cols = PH.columns("P2c")
    feats = LD.m1_columns(**cols)
    pipe = LD.m1_pipeline(1.0, **cols).fit(LD.m1_input(f, feats), y)
    assert np.isfinite(pipe.predict_proba(LD.m1_input(f, feats))[:, 1]).all()


def test_replace_history_and_changes():
    keys = dict(source_db=["a"] * 4, id=[1, 2, 3, 4])
    frame = pd.DataFrame({**keys, "x": [1, 2, 3, 4], "hist_n_earlier": [0, 1, 2, 1], "has_history": [False, True, True, True]})
    new = pd.DataFrame({**keys, "hist_n_earlier": [0, 0, 1, 1], "has_history": [False, False, True, True]})
    f = PH.replace_history(frame, new)
    assert list(f["has_history"]) == [False, False, True, True] and list(f["x"]) == [1, 2, 3, 4]
    c = PH.history_changes(frame, new)
    assert c == dict(rows=4, count_changed=2, lost_history=1, gained_history=0, history_before=3, history_after=2)


def test_posthoc_report_summary_pairs_main_result():
    from wall.posthoc_report import summary
    conf = pd.DataFrame(dict(test=["H1-a", "H1-b", "H2-a", "H2-b"], delta_pr=[0.119, 0.045, 0.028, 0.024],
                             delta_pr_ci_low=[0.07] * 4, delta_pr_ci_high=[0.2] * 4))
    comp = pd.DataFrame(dict(check=["P2c", "P2c"], label=["wall_v2", "wall_v2"], population=["main test"] * 2,
                             family=["H1", "rest of the information"], model=["P2c M1", "main M1"],
                             reference=["main B1", "P2c M1"], pr_model=[0.1, 0.11], pr_reference=[0.065, 0.1],
                             delta_pr=[0.035, 0.01], delta_pr_ci_low=[0.03, 0.005], delta_pr_ci_high=[0.04, 0.02],
                             delta_cap=[0.1, 0.02]))
    s = summary(comp, conf)
    assert s.iloc[0]["main result (Δ PR-AUC, 95 % CI)"].startswith("H1-b: 0.045")
    assert s.iloc[1]["main result (Δ PR-AUC, 95 % CI)"] == "—"


def test_push_skipped_with_wall_no_push(monkeypatch):
    import wall.run_robustness as RR
    calls = []
    monkeypatch.setattr(RR, "git", lambda *a: calls.append(a) or (0, "ok"))
    monkeypatch.setenv("WALL_PUSH", "1")                 # as set by --push (block D: no push by default)
    monkeypatch.setenv("WALL_NO_PUSH", "1")
    assert RR.push("origin", "tag")[0] == 1 and calls == []
    monkeypatch.delenv("WALL_NO_PUSH")
    assert RR.push("origin", "tag") == (0, "ok") and calls == [("push", "origin", "tag")]


def test_posthoc_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "assert_robustness_access", lambda *a, **k: None)
    with pytest.raises(G.TestAccessError, match="p06-posthoc-frozen"):
        G.assert_posthoc_access(tmp_path / "manifest.json", tag_check=lambda t: t != G.POSTHOC_TAG)
    (tmp_path / "a.joblib").write_text("x")
    (tmp_path / "manifest.json").write_text(json.dumps({"models": [{"file": "a.joblib",
                                                                     "sha256": G.sha256(tmp_path / "a.joblib")}]}))
    G.assert_posthoc_access(tmp_path / "manifest.json", tag_check=lambda t: True)
    (tmp_path / "a.joblib").write_text("y")
    with pytest.raises(G.TestAccessError, match="hash mismatch"):
        G.assert_posthoc_access(tmp_path / "manifest.json", tag_check=lambda t: True)
