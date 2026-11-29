"""P06 I/O shim for the vendored Project 01 code: data paths come from config/paths.yaml.

Project 01 resolved every input under its own `data/raw/pace_notes/`. Project 06 reads the shared,
read-only copy of the same release (checksums identical), whose layout differs:
  core/        race_records.parquet, flags, edition_meta, race_conditions, EDITION-TIERS.csv
  person_ids/  person-ids-v5.1-*.parquet
The paths are injected into the rules dict under the key `_paths` by `wall.data.load_rules`.
"""
from __future__ import annotations

from pathlib import Path


def _paths(cfg: dict) -> dict:
    try:
        return cfg["_paths"]
    except KeyError as exc:
        raise KeyError("rules dict has no '_paths': load it with wall.data.load_rules()") from exc


def core_dir(cfg: dict) -> Path:
    return Path(_paths(cfg)["core_dir"])


def person_ids_dir(cfg: dict) -> Path:
    return Path(_paths(cfg)["person_ids_dir"])


def tiers_path(cfg: dict) -> Path:
    return core_dir(cfg) / "EDITION-TIERS.csv"
