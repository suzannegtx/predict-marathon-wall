"""Test-set guard of the modelling phase (session 2, rule 2).

The modelling loader returns rows of the test period (2023-2026, core) or of the external validation
(non-core editions, test period) only when BOTH conditions hold:
  1. the git tag `p06-models-frozen` exists in this repository, and
  2. every model file listed in `models/manifest.json` exists and its SHA-256 matches the manifest.
Training and validation rows are always allowed. Every modelling script loads rows through
`load_labelled_rows`, never directly from the parquet files.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import warnings
from pathlib import Path

import duckdb
import pandas as pd

from wall.config import load_splits, project_path

FROZEN_TAG = "p06-models-frozen"
GUARDED_PERIODS = {"test", "external"}
OPEN_PERIODS = {"train", "validation"}


class TestAccessError(PermissionError):
    """Test or external-validation rows requested before the models are frozen."""

    __test__ = False  # not a pytest test class


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def tag_exists(tag: str = FROZEN_TAG, repo: Path | None = None) -> bool:
    out = subprocess.run(["git", "tag", "--list", tag], cwd=repo or project_path(),
                         capture_output=True, text=True)
    return out.returncode == 0 and out.stdout.strip() == tag


def manifest_ok(manifest: Path) -> tuple[bool, str]:
    """True when every model of the manifest exists with the recorded SHA-256."""
    if not manifest.exists():
        return False, f"{manifest} missing"
    m = json.loads(manifest.read_text(encoding="utf-8"))
    models = m.get("models", [])
    if not models:
        return False, "manifest lists no model"
    for rec in models:
        f = manifest.parent / rec["file"]
        if not f.exists():
            return False, f"model file missing: {rec['file']}"
        if sha256(f) != rec["sha256"]:
            return False, f"hash mismatch: {rec['file']}"
    return True, "ok"


def git_show(tag: str, relpath: str, repo: Path | None = None) -> str | None:
    """Content of `relpath` (POSIX, relative to the repository root) as committed at `tag`; None if absent."""
    out = subprocess.run(["git", "show", f"{tag}:{relpath}"], cwd=repo or project_path(), capture_output=True,
                         text=True, encoding="utf-8")
    return out.stdout if out.returncode == 0 else None


def manifest_matches_tag(manifest: Path, tag: str, show=git_show) -> tuple[bool, str]:
    """True when the working manifest equals the manifest committed at `tag` (same JSON content, hence the
    same file list and hashes). Binds the local hash check to the freeze: a manifest edited together with
    its models after the tag no longer passes (review I3)."""
    rel = manifest.resolve().relative_to(project_path().resolve()).as_posix()
    committed = show(tag, rel)
    if committed is None:
        return False, f"{rel} not found at tag {tag}"
    if json.loads(committed) != json.loads(manifest.read_text(encoding="utf-8")):
        return False, f"{rel} differs from its version at tag {tag}"
    return True, "ok"


def verify_mode() -> bool:
    """Verification replay (README, "Verify the published results"): set by `--verify` / WALL_VERIFY=1 in a
    disposable clone that already holds the published tags. The test results are then already public, so a
    locally retrained manifest that differs from the one at the tag is reported instead of refused; the tag
    itself and the local hashes are still required."""
    from wall.envflags import env_flag
    return env_flag("WALL_VERIFY")


def _check_manifest(manifest: Path, tag: str, bind: bool, show, what: str) -> None:
    ok, why = manifest_ok(manifest)
    if not ok:
        raise TestAccessError(f"{what} manifest check failed ({why}): test rows are locked")
    if bind:
        ok, why = manifest_matches_tag(manifest, tag, show)
        if not ok:
            if verify_mode():
                warnings.warn(f"verification replay: {what} manifest differs from its version at {tag} ({why})")
                return
            raise TestAccessError(f"{what} manifest not bound to its freeze tag ({why}): test rows are locked")


def assert_test_access(manifest: Path | None = None, tag_check=tag_exists, tag_show=None) -> None:
    """Tag `p06-models-frozen`, every model hash matching the manifest, and the manifest identical to its
    version at the tag. The tag binding is checked for the real manifest (manifest=None) or when `tag_show`
    is given (tests)."""
    if not tag_check():
        raise TestAccessError(f"git tag {FROZEN_TAG!r} not found: test and external rows are locked")
    _check_manifest(manifest or project_path("models", "manifest.json"), FROZEN_TAG,
                    manifest is None or tag_show is not None, tag_show or git_show, "model")


ROBUSTNESS_TAG = "p06-robustness-frozen"


def robustness_manifest() -> Path:
    return project_path("models", "robustness", "manifest.json")


def assert_robustness_access(manifest: Path | None = None, tag_check=tag_exists, tag_show=None) -> None:
    """Session 4 (D35 k): test rows for the robustness evaluation need the main guard AND the tag
    `p06-robustness-frozen` AND every robustness model hash matching models/robustness/manifest.json, that
    manifest being identical to its version at the tag."""
    assert_test_access(None, lambda: tag_check(FROZEN_TAG), tag_show)
    if not tag_check(ROBUSTNESS_TAG):
        raise TestAccessError(f"git tag {ROBUSTNESS_TAG!r} not found: robustness evaluation is locked")
    _check_manifest(manifest or robustness_manifest(), ROBUSTNESS_TAG, manifest is None or tag_show is not None,
                    tag_show or git_show, "robustness")


POSTHOC_TAG = "p06-posthoc-frozen"


def posthoc_manifest() -> Path:
    return project_path("models", "posthoc", "manifest.json")


def assert_posthoc_access(manifest: Path | None = None, tag_check=tag_exists, tag_show=None) -> None:
    """D37 (checks decided after the independent review): the robustness guard (which includes the main one,
    the R3 models being reused) AND the tag `p06-posthoc-frozen` AND models/posthoc/manifest.json intact and
    identical to its version at that tag."""
    assert_robustness_access(None, tag_check, tag_show)
    if not tag_check(POSTHOC_TAG):
        raise TestAccessError(f"git tag {POSTHOC_TAG!r} not found: post-hoc evaluation is locked")
    _check_manifest(manifest or posthoc_manifest(), POSTHOC_TAG, manifest is None or tag_show is not None,
                    tag_show or git_show, "post-hoc")


def period_years(period: str, splits: dict | None = None) -> list[int] | None:
    t = (splits or load_splits())["temporal"]
    if period == "train":
        return None  # years <= train_max_year
    if period == "validation":
        return list(t["validation_years"])
    if period in ("test", "external"):
        return list(t["test_years"])
    raise ValueError(f"unknown period {period!r}")


def check_periods(periods, manifest: Path | None = None, tag_check=tag_exists) -> None:
    periods = set(periods)
    unknown = periods - GUARDED_PERIODS - OPEN_PERIODS
    if unknown:
        raise ValueError(f"unknown periods {unknown}")
    if periods & GUARDED_PERIODS:
        assert_test_access(manifest, tag_check)


def load_labelled_rows(periods, columns: list[str], path: Path | None = None,
                       manifest: Path | None = None, tag_check=tag_exists) -> pd.DataFrame:
    """Rows of the core label table for the given periods (column `period` of labels_core).

    Test rows are filtered out inside the DuckDB scan, so they are never read into memory unless the
    guard allows it; the result is checked again after loading."""
    periods = list(periods)
    check_periods(periods, manifest, tag_check)
    core = [p for p in periods if p != "external"]
    path = path or project_path("data", "labels", "labels_core.parquet")
    cols = list(dict.fromkeys([*columns, "period"]))
    sel = ", ".join(f'"{c}"' for c in cols)
    con = duckdb.connect()
    df = con.execute(f"SELECT {sel} FROM read_parquet(?) WHERE period IN (SELECT unnest(?))",
                     [str(path), core]).df()
    leaked = set(df["period"].unique()) - set(core)
    if leaked:
        raise TestAccessError(f"loader returned unexpected periods {leaked}")
    return df


def max_open_year(splits: dict | None = None) -> int:
    """Last year that may be read without the guard (end of the validation period)."""
    t = (splits or load_splits())["temporal"]
    return max([t["train_max_year"], *t["validation_years"]])


def load_base_rows(sample: str, columns: list[str], include_test: bool = False, path: Path | None = None,
                   manifest: Path | None = None, tag_check=tag_exists) -> pd.DataFrame:
    """Cleaned base rows (data/base/results_<sample>.parquet). Without `include_test`, rows after the
    validation period are filtered out inside the scan (used e.g. for the history universe of training
    and validation rows, whose strictly earlier races are all <= the validation period)."""
    if include_test:
        assert_test_access(manifest, tag_check)
    path = path or project_path("data", "base", f"results_{sample}.parquet")
    cols = list(dict.fromkeys([*columns, "year"]))
    sel = ", ".join(f'"{c}"' for c in cols)
    con = duckdb.connect()
    q = f"SELECT {sel} FROM read_parquet(?)"
    if include_test:
        return con.execute(q, [str(path)]).df()
    df = con.execute(q + " WHERE year <= ?", [str(path), max_open_year()]).df()
    if (df["year"] > max_open_year()).any():
        raise TestAccessError("base loader returned rows after the validation period")
    return df
