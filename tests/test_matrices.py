"""Model frames: surface / delta-grid names, float32 and training-fixed categories."""
import pandas as pd

from wall import features as FT
from wall import matrices as MX
from wall.config import load_labels


def test_surface_and_delta_names_follow_config():
    cfg = load_labels()
    assert len(MX.SURFACE) == len(cfg["threshold_surface"]["slowdown"]) * len(cfg["threshold_surface"]["sustained_km"])
    names = [MX.delta_name(d) for d in cfg["wall_v2"]["delta_grid"]]
    assert len(set(names)) == len(names) and MX.delta_name(0.25) == "wall_v2_d025"


def test_finalise_fixes_categories_on_training_rows():
    def f(races):
        d = {c: [1.0] * len(races) for c in FT.history_names() if FT.registry()[c].kind == "num"}
        d.update({c: ["a"] * len(races) for c in MX.CATEGORICAL})
        d["race"] = races
        return pd.DataFrame(d)
    out = MX.finalise({"train": f(["A", "B"]), "validation": f(["B", "Z"])})
    v = out["validation"]
    assert list(v["race"].cat.categories) == ["A", "B"]
    assert v["race"].isna().tolist() == [False, True]        # unseen level -> missing, never a new code
    assert v["pace_0_5"].dtype == "float32"


def test_load_frame_refuses_test_period():
    import pytest
    with pytest.raises(ValueError):
        MX.load_frame("test")
