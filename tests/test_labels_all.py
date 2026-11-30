"""Protocol §4 labels beyond Smyth, on hand-built runners and small hand-built fields."""
import copy

import numpy as np
import pandas as pd
import pytest

from wall import labels as L
from wall.config import load_labels
from test_segments import runner

B = 300.0
EVEN = [B] * 9


def cfg(**peers):
    c = copy.deepcopy(load_labels())
    c["peers"].update(peers)
    return c


ONE_GROUP = cfg(quantile_options=[1], min_runners_per_group=1)


def field(target, n_peers=9, peer=EVEN, race="A", year=2015):
    """One edition: the target runner first, then n_peers identical peers."""
    rows = [runner(target)] + [runner(peer) for _ in range(n_peers)]
    df = pd.DataFrame(rows)
    df["race"], df["year"], df["pace_ok_full"] = race, year, True
    return df


def labelled(target, delta=0.1, gamma=0.1, **kw):
    out, eds = L.all_labels(field(target, **kw), ONE_GROUP, delta=delta, gamma=gamma)
    return out.iloc[0], eds


def test_even_pacer_has_no_wall_and_is_steady():
    r, _ = labelled(EVEN)
    assert not r.wall_smyth30 and not r.wall_smyth20 and not r.wall_v2 and not r.wall_rel
    assert not r.wall_felt30 and r.typology == "steady" and r.severity == pytest.approx(0)
    assert np.isnan(r.onset_v2) and np.isnan(r.onset_smyth20)


def test_progressive_fade_is_fade_not_collapse():
    # D rises by 0.05 per segment after 20 km: sustained, but no jump >= gamma = 0.1
    r, _ = labelled([B] * 4 + [315, 330, 345, 360, 375])
    assert r.D_35_40 == pytest.approx(0.20)
    assert not r.wall_v2 and r.typology == "progressive_fade"


def test_abrupt_collapse_at_30km():
    r, _ = labelled([B] * 6 + [420, 420, 420])
    assert r.wall_smyth30 and r.wall_smyth20 and r.onset_smyth30 == 30 and r.onset_smyth20 == 30
    assert r.wall_v2 and r.onset_v2 == 30 and r.typology == "collapse"
    assert r.wall_rel and r.wall_felt30
    assert r.severity == pytest.approx(0.4)
    assert r.late_excess == pytest.approx(0.4)


def test_collapse_with_recovery_at_finish_is_not_wall_v2():
    r, _ = labelled([B] * 6 + [420, 420, B])
    assert not r.wall_v2


def test_earliest_onset_wins():
    r, _ = labelled([B] * 5 + [360, 420, 420, 420], delta=0.1, gamma=0.1)
    assert r.wall_v2 and r.onset_v2 == 25


def test_hill_only_slowdown_is_absorbed_by_peers():
    hill = [B] * 6 + [1.3 * B] + [B] * 2           # everybody slows 30 % on 30-35
    r, _ = labelled(hill, peer=hill)
    assert r.wall_smyth30                           # absolute definition flags the hill
    assert r.D_30_35 == pytest.approx(0)
    assert not r.wall_v2 and not r.wall_rel and r.typology == "steady"


def test_stop_after_32km_gets_no_label():
    df = pd.DataFrame([runner([B] * 6 + [1.4 * B] * 3)])
    for c in ["split_35km_s", "split_40km_s", "finish_s"]:
        df[c] = np.nan
    df["pace_ok_full"] = False
    assert L.smyth_labels(df).isna().all(axis=None)
    assert L.wall_felt30(df).isna().all()


def test_wall_felt30_threshold():
    assert L.wall_felt30(pd.DataFrame([runner([B] * 6 + [B * 1.08] + [B] * 2)])).iloc[0]
    assert not L.wall_felt30(pd.DataFrame([runner([B] * 6 + [B * 1.07] + [B] * 2)])).iloc[0]
    # 40-finish is excluded on both sides: a slow finish stub alone does not count
    assert not L.wall_felt30(pd.DataFrame([runner([B] * 8 + [2 * B])])).iloc[0]


def test_threshold_surface_grid():
    s = L.threshold_surface(pd.DataFrame([runner([B] * 6 + [1.2 * B] * 3)]).assign(pace_ok_full=True))
    assert s.shape[1] == 12
    r = s.iloc[0]
    assert r.surf_s15_l5 and r.surf_s15_l10 and r.surf_s20_l10 and not r.surf_s25_l5


def edition(n, race="A", year=2015, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame([runner([B * f] * 9) for f in rng.uniform(0.8, 1.6, n)])
    df["race"], df["year"], df["pace_ok_full"] = race, year, True
    return df


def test_peer_groups_d18_largest_q_and_exclusion():
    df = pd.concat([edition(2000, "A"), edition(1000, "B"), edition(800, "C"), edition(450, "D")],
                   ignore_index=True)
    g, eds = L.peer_groups(df, load_labels())
    q = eds.set_index("race")["q"]
    assert q["A"] == 10 and q["B"] == 5 and q["C"] == 4 and pd.isna(q["D"])
    assert g[df.race == "D"].isna().all() and g[df.race == "A"].nunique() == 10
    # groups follow t20: the fastest decile is group 0
    a = df[df.race == "A"]
    assert g[a["split_20km_s"].idxmin()] == 0 and g[a["split_20km_s"].idxmax()] == 9


def test_peer_labels_na_when_edition_has_no_valid_q():
    out, _ = L.all_labels(edition(450), load_labels(), delta=0.25)
    assert out["wall_v2"].isna().all() and out["wall_rel"].isna().all()
    assert out["wall_smyth30"].notna().all()


def test_all_labels_requires_delta_until_frozen():
    c = load_labels()
    if c["wall_v2"]["delta"] is None:
        with pytest.raises(ValueError):
            L.all_labels(edition(10), c)
