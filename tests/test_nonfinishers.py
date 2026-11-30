"""F2 non-finisher classification on hand-built dropped rows."""
import pandas as pd

from wall import nonfinishers as nf
from wall.p01.build_base import SPLIT_COLS


def row(reason, splits, race="A", year=2015):
    r = {"race": race, "year": year, "drop_reason": reason}
    r.update({c: s for c, s in zip(SPLIT_COLS, splits + [None] * (8 - len(splits)))})
    return r


OK20 = ["00:25:00", "00:50:00", "01:15:00", "01:40:00"]


def test_classify_kinds_valid_t20_and_stop_location():
    df = pd.DataFrame([
        row("qa:no_finish_time", OK20 + ["02:05:00", "02:30:00"]),            # stopped after 30 km
        row("pending:sportstats_nonfinish_status", OK20),                     # stopped after 20 km
        row("qa:finish_equals_earlier_split", ["00:25:00", "00:00:00", "01:15:00", "01:40:00"]),  # placeholder ok
        row("qa:no_finish_time", ["00:25:00", "00:50:00", "01:15:00"]),       # no 20 km split
        row("qa:no_finish_time", ["00:25:00", "00:20:00", "01:15:00", "01:40:00"]),  # not increasing
        row("finish_out_of_bounds", OK20),                                    # not a non-finisher
        row("qa:no_finish_time", ["00:25:00", "00:50:00", "01:15:00", "00:00:00"]),  # placeholder t20
    ])
    c = nf.classify(df)
    assert c["valid_t20"].tolist() == [True, True, True, False, False, True, False]
    assert c["nonfinish_kind"].tolist()[:3] == ["no_finish", "published_dnf_dq", "finish_equals_split"]
    assert pd.isna(c["nonfinish_kind"].iloc[5])
    assert c["last_split_km"].tolist()[:3] == [30.0, 20.0, 20.0]
    rows = nf.nonfinisher_rows(c)
    assert len(rows) == 3
    assert nf.stop_location(rows).to_dict() == {20.0: 2, 30.0: 1}


def test_counts_by_edition_lists_every_edition():
    c = nf.classify(pd.DataFrame([row("qa:no_finish_time", OK20, year=2015)]))
    eds = pd.DataFrame({"race": ["A", "A"], "year": [2015, 2016]})
    out = nf.counts_by_edition(nf.nonfinisher_rows(c), eds)
    assert out["total"].tolist() == [1, 0]
