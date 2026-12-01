"""Shared test setup: tests marked `needs_data` are skipped when the local data is absent.

The Pace Notes release, the local intermediate files (`data/`) and `config/paths.yaml` are never versioned
(data rules), so a fresh clone - and the GitHub Actions run - has none of them. Every test that reads them is
marked `@pytest.mark.needs_data`; such tests may also carry a finer `skipif` (a single missing file).
"""
import pytest

from wall.config import project_path

REASON = "local data not available (config/paths.yaml or data/ missing): needs_data test skipped"


def local_data_available() -> bool:
    return project_path("config", "paths.yaml").is_file() and project_path("data").is_dir()


def pytest_collection_modifyitems(config, items):
    if local_data_available():
        return
    skip = pytest.mark.skip(reason=REASON)
    for item in items:
        if item.get_closest_marker("needs_data") is not None:
            item.add_marker(skip)
