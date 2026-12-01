"""Test report helpers and the determinism check (D32 l)."""
import numpy as np
import pandas as pd

from wall import determinism as DT
from wall import test_report as TR


def test_fmt_p_and_shares():
    assert TR.fmt_p(0.0) == "< 0.001"
    assert TR.fmt_p(0.0123) == "0.012"
    assert TR.pct(0.1234) == "12.3 %"
    assert TR.pp(-0.1326) == "-13.3 pts" and TR.pp(0.09) == "+9.0 pts"


def test_confirmatory_table_verdicts():
    conf = pd.DataFrame(dict(test=["H1-a", "H2-a"], label=["l", "l"], population=["all", "history"],
                             model=["M1", "M1-H"], reference=["B1", "M1"], n=[100, 50], prevalence=[0.2, 0.2],
                             pr_model=[0.5, 0.3], pr_reference=[0.4, 0.31], delta_pr=[0.1, -0.01],
                             delta_pr_ci_low=[0.05, -0.03], delta_pr_ci_high=[0.15, 0.01], p_raw=[0.0, 0.6],
                             p_holm=[0.0, 0.6], supported=[True, False]))
    out = TR.confirmatory_table(conf)
    assert list(out.verdict) == ["supported", "not supported"]
    assert out["raw p"].iloc[0] == "< 0.001" and out["95 % CI"].iloc[1] == "[-0.030, 0.010]"


def test_decision_summary():
    th = [0.1, 0.2, 0.3]
    rows = []
    for m, nb in (("B1", [0.30, 0.05, -0.01]), ("M1", [0.32, 0.20, 0.10])):
        rows += [dict(threshold=x, net_benefit=v, treat_all=[0.31, 0.1, -0.1][i], model=m, label="l", population="all")
                 for i, (x, v) in enumerate(zip(th, nb))]
    s = TR.decision_summary(pd.DataFrame(rows)).set_index("model")
    assert s.loc["M1", "useful_points"] == 3 and s.loc["M1", "points_above_reference"] == 3
    assert s.loc["B1", "useful_points"] == 0 and pd.isna(s.loc["B1", "points_above_reference"])


def test_determinism_compare(tmp_path):
    a, b, pa, pb = (tmp_path / x for x in ("a", "b", "pa", "pb"))
    for d in (a, b, pa, pb):
        d.mkdir()
    for d in (a, b):
        (d / "test_x.csv").write_text("x\n1\n", encoding="utf-8")
    f = pd.DataFrame({"p": np.arange(5) / 10})
    f.to_parquet(pa / "test_core.parquet")
    f.to_parquet(pb / "test_core.parquet")
    assert DT.compare(a, b, pa, pb)["all_identical"]
    (b / "test_x.csv").write_text("x\n2\n", encoding="utf-8")
    r = DT.compare(a, b, pa, pb)
    assert not r["all_identical"] and r["identical_tables"] == 0
    (b / "test_x.csv").write_text("x\n1\n", encoding="utf-8")
    f.assign(p=f.p + 1e-12).to_parquet(pb / "test_core.parquet")
    assert not DT.compare(a, b, pa, pb)["all_identical"]
