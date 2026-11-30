"""F13 smoke test machinery on a synthetic training frame (no data needed)."""
import numpy as np
import pandas as pd

from wall import f13f14
from wall import features as FT


def toy(n_ed=10, per=60, seed=0):
    rng = np.random.default_rng(seed)
    n = n_ed * per
    reg = FT.registry()
    df = pd.DataFrame({"race": np.repeat([f"R{i % 3}" for i in range(n_ed)], per),
                       "year": np.repeat(2005 + np.arange(n_ed), per)})
    for name in FT.history_names():
        df[name] = rng.normal(size=n) if reg[name].kind == "num" else rng.choice(["a", "b"], n)
    for lab in f13f14.LABELS:
        df[lab] = rng.random(n) < 0.3
    return df


def test_permuted_smoke_runs_by_edition_folds_and_reports_prevalence():
    out = f13f14.permuted_smoke(toy(), n_splits=5)
    assert set(out["label"]) == set(f13f14.LABELS) and len(out) == 6
    assert (out["prevalence"].between(0.2, 0.4)).all()
    assert (out["pr_auc_permuted"].between(0, 1)).all()
