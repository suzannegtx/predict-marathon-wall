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
