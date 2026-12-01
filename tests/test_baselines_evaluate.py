"""Baselines B0-B2, evaluation metrics, M3 exceedance and the training queue."""
import numpy as np
import pandas as pd

from wall import baselines as BL
from wall import evaluate as EV


def field(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"race": rng.choice(["A", "B"], n), "year": rng.choice([2018, 2019], n),
                         "sex": rng.choice(["F", "M"], n), "age_band_common": rng.choice(["<40", "40-49"], n),
                         "t20_s": rng.normal(6000, 800, n), "drift_15_20_vs_5_10": rng.normal(1.02, 0.05, n)})


def test_edition_decile_within_edition():
    f = field()
    d = BL.edition_decile(f)
    assert d.min() == 0 and d.max() == 9
    g = f.assign(d=d).groupby(["race", "year"])["d"].nunique()
    assert (g == 10).all()


def test_b1_from_saved_table(tmp_path):
    f = field()
    y = (f["t20_s"] > 6200).astype(int).to_numpy()
    b1 = BL.B1().fit(f, y)
    b1.table().to_csv(tmp_path / "b1.csv", index=False)
    b2 = BL.B1.from_table(pd.read_csv(tmp_path / "b1.csv"), b1.prevalence_)
    g = field(seed=1)
    assert np.allclose(b1.predict(g), b2.predict(g))


def test_b1_cells_and_fallback():
    f = field()
    y = (f["sex"] == "M").astype(int).to_numpy()
    b1 = BL.B1().fit(f, y)
    p = b1.predict(f)
    assert np.allclose(p[y == 1], 1) and np.allclose(p[y == 0], 0)
    assert (b1.full_["size"] >= BL.MIN_CELL_B1).all()
    small = f.iloc[:50]                     # cells < 100 in training -> sex x decile fallback
    b1s = BL.B1().fit(small, y[:50])
    assert len(b1s.full_) == 0 and np.isfinite(b1s.predict(small)).all()


def test_b0_and_b2():
    assert np.allclose(BL.B0().fit([0, 1, 1, 0]).predict(3), 0.5)
    assert np.array_equal(BL.b2_score(field()), field()["drift_15_20_vs_5_10"].to_numpy())


def test_calibration_of_perfectly_calibrated_probabilities():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.6, 200_000)
    y = rng.random(len(p)) < p
    c = EV.calibration(y, p)
    assert abs(c["calibration_slope"] - 1) < 0.03 and abs(c["calibration_intercept"]) < 0.02
    assert abs(c["observed_expected"] - 1) < 0.02
    assert EV.calibration_ok(c["calibration_slope"], c["calibration_intercept"])
    over = EV.calibration(y, np.clip(p * 1.5, 0, 0.99))
    assert over["observed_expected"] < 0.8 and over["calibration_intercept"] < -0.1


def test_leakage_alarm_thresholds():
    assert EV.leakage_alarm(0.91, 0.80) and EV.leakage_alarm(0.5, 0.96) and not EV.leakage_alarm(0.9, 0.95)


def test_exceedance_is_monotone_and_handles_crossing():
    q = np.array([[0.1, 0.2, 0.3, 0.4], [0.1, 0.3, 0.2, 0.4]])   # second row crosses
    taus = [0.5, 0.75, 0.9, 0.95]
    p = np.array([EV.exceedance_probability(q, taus, s) for s in (0.1, 0.2, 0.25, 0.4)])
    assert np.all(np.diff(p, axis=0) <= 1e-12)
    assert np.allclose(p[0], 0.5) and np.allclose(p[-1], 0.05)


def test_pinball():
    assert np.isclose(EV.pinball([1.0], [0.0], 0.9), 0.9) and np.isclose(EV.pinball([0.0], [1.0], 0.9), 0.1)


def test_training_queue_structure():
    import logging
    from wall import runctl as RC
    from wall import run_training as RT
    from wall.config import load_run

    class FakeCtx(RT.Context):
        def __init__(self, cfg):
            self.cfg = cfg

        def frame(self, name):
            return pd.DataFrame({"race": [f"R{i}" for i in range(9)]})
    cfg = load_run()
    tasks = RT.build_tasks(FakeCtx(cfg), RC.Runner.__new__(RC.Runner))
    ids = [t.id for t in tasks]
    assert len(ids) == len(set(ids))
    n_m2 = 2 * cfg["lightgbm"]["n_folds"] * cfg["lightgbm"]["n_random_configs"]
    assert sum(i.startswith("m2__") and "fold" in i for i in ids) == n_m2
    assert sum(i.startswith("m2h__") and "fold" in i for i in ids) == n_m2
    pos = {i: k for k, i in enumerate(ids)}
    for t in tasks:                                       # every dependency comes earlier in the queue
        assert all(pos[d] < pos[t.id] for d in t.depends_on)
    assert not any("test" in i or "validation" in i for i in ids)
