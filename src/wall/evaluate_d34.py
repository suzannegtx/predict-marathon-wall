"""D34 (approved 2026-11-30, decided after seeing the test results): descriptive follow-ups, no model used
or refitted.

  a. H7 heat: for wall_v2 and wall_rel (wall_smyth30 alongside for reference), wall rate and start temperature
     per test edition (same frame and rules as the H7 pass, D32 k), Spearman rho without Berlin 2025 and
     leave-one-edition-out range;
  b. H7 course (V2): test ratio next to the training ratio (F6) for every label and climb segment present
     in the test (Marine Corps has no test edition), replicated = same side of 1;
  c. agreement between models: share of runners common to the top 10 % of M1 and M2 (all runners) and of
     M1-H and M2-H (runners with history), per label, from the saved per-runner predictions; chance = 10 %.

Outputs (aggregates only): outputs/tables/test_d34_heat_editions.csv, test_d34_heat_loo.csv,
test_d34_course.csv, test_d34_top10_overlap.csv.

Usage:
    python -m wall.evaluate_d34
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from wall import f5f6 as F6
from wall import guard as G
from wall import labels as L
from wall import runctl as RC
from wall import test_eval as TE
from wall.config import load_labels, load_run, project_path
from wall.data import KEYS
from wall.evaluate_test import T_TRAIN
from wall.matrices import PRIMARY
from wall.test_frames import load_test_frame

HEAT_LABELS = ["wall_v2", "wall_rel", "wall_smyth30"]


def h7_frame() -> pd.DataFrame:
    """Labelled test rows with the five F6 labels, as in evaluate_test.h7_tables (D32 k)."""
    import pyarrow.parquet as pq
    labels = load_labels()
    path = project_path("data", "labels", "labels_core.parquet")
    cols = [c for c in pq.read_schema(path).names if c != "period"]
    lab = G.load_labelled_rows(["test"], cols)
    base = G.load_base_rows("core", [*KEYS, "person_id", "link_main", "temp_c", "race_date"], include_test=True)
    t = lab.merge(base.drop(columns="year"), on=KEYS, how="left", validate="one_to_one")
    v2 = L.wall_v2(t[[c for c in t.columns if c.startswith("D_")]], labels["wall_v2"]["delta"],
                   labels["wall_v2"]["gamma"], labels)
    t["wall_v2"] = v2["wall_v2"]
    return t


def heat(t: pd.DataFrame, ref: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    eds = TE.edition_rates(t[t["temp_c"].notna()].assign(race=lambda d: d["race"].astype(str)), HEAT_LABELS)
    for lab in HEAT_LABELS:                       # same rho as the official H7 table
        r = ref.loc[ref.label == lab, "spearman_rho"].iloc[0]
        if not np.isclose(spearmanr(eds["temp_c"], eds[lab])[0], r, atol=1e-4):
            raise RuntimeError(f"edition rates do not reproduce the H7 rho for {lab}")
    eds["outside_training_range"] = (eds["temp_c"] < T_TRAIN[0]) | (eds["temp_c"] > T_TRAIN[1])
    loo = pd.concat([TE.rho_leave_one_out(eds, lab) for lab in HEAT_LABELS], ignore_index=True)
    return eds, loo


def overlap(cfg: dict) -> pd.DataFrame:
    main = load_test_frame("test", cfg=cfg)
    main = main[main["in_main_test"]].reset_index(drop=True)
    pred = pd.read_parquet(project_path("data", "predictions", "test_core.parquet"))
    if not main[KEYS].reset_index(drop=True).equals(pred[KEYS]):
        raise RuntimeError("prediction rows do not match the test frame")
    hist = main["has_history"].to_numpy()
    rows = []
    for lab in PRIMARY:
        for pop, a, b, m in (("all", "M1", "M2", np.ones(len(main), bool)), ("history", "M1", "M2", hist),
                             ("history", "M1-H", "M2-H", hist)):
            p1, p2 = pred[f"{a}|{lab}"].to_numpy()[m], pred[f"{b}|{lab}"].to_numpy()[m]
            rows.append(dict(label=lab, population=pop, model_1=a, model_2=b, runners=int(m.sum()),
                             top_share=0.1, common_share=TE.top_overlap(p1, p2, 0.1), chance=0.1,
                             spearman_scores=float(spearmanr(p1, p2)[0])))
    return pd.DataFrame(rows)


def run(cfg: dict, out, log) -> None:
    tables = project_path("outputs", "tables")
    eds, loo = heat(h7_frame(), pd.read_csv(tables / "test_h7_v3_heat_edition_rho.csv"))
    eds.to_csv(out / "test_d34_heat_editions.csv", index=False)
    loo.to_csv(out / "test_d34_heat_loo.csv", index=False)
    TE.course_replication(pd.read_csv(tables / "test_h7_v2_course.csv"),
                          pd.read_csv(tables / "f6_v2_course_train.csv")).to_csv(out / "test_d34_course.csv", index=False)
    overlap(cfg).to_csv(out / "test_d34_top10_overlap.csv", index=False)
    log.info("D34 tables written")


def main() -> int:
    cfg = load_run()
    out = project_path("outputs", "tables")
    rd = RC.run_dir(cfg)
    log = RC.setup_logging(rd / "evaluate_d34.log")
    if not G.tag_exists():
        log.error("tag %s missing: stop", G.FROZEN_TAG)
        return 3
    ok, why = G.manifest_ok(project_path("models", "manifest.json"))
    if not ok:
        log.error("manifest check failed (%s): stop", why)
        return 3
    if cfg["compute"]["low_priority"]:
        RC.set_low_priority()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (rd / f"env_d34_{stamp}.json").write_text(json.dumps({**RC.environment(), "run_config": cfg}, indent=1),
                                              encoding="utf-8")
    t0 = time.perf_counter()
    run(cfg, out, log)
    log.info("evaluate_d34 finished in %.0f s", time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
