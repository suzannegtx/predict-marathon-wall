"""Load the project configuration (config/*.yaml) and resolve paths."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


def _load(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_labels(path: Path | str = CONFIG_DIR / "labels.yaml") -> dict[str, Any]:
    """Wall-definition parameters (protocol §4)."""
    return _load(Path(path))


def load_splits(path: Path | str = CONFIG_DIR / "splits.yaml") -> dict[str, Any]:
    """Edition-level split design and feasibility guard (protocol §8; D13 lifted by D21)."""
    return _load(Path(path))


def load_run(path: Path | str = CONFIG_DIR / "run.yaml") -> dict[str, Any]:
    """Run settings of the modelling phase (threads, priority, seed, run paths)."""
    return _load(Path(path))


def load_paths(path: Path | str = CONFIG_DIR / "paths.yaml") -> dict[str, Any]:
    """Machine-specific data paths. Raises a clear error if config/paths.yaml is missing."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found: copy config/paths.example.yaml to config/paths.yaml and set the data paths."
        )
    return _load(p)


def project_path(*parts: str) -> Path:
    """Absolute path inside the project (e.g. project_path('data', 'base'))."""
    return PROJECT_ROOT.joinpath(*parts)
