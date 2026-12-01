"""Run metadata (review I3): log parsing, environment summary, output hashes, no personal path."""
import json

import pytest

from wall import guard as G
from wall import run_metadata as RM


def test_log_time_first_last_and_missing():
    lines = ["2026-11-30 22:25:32,195 INFO start: main manifest_ok True",
             "2026-11-30 22:41:34,919 INFO task evaluate_run1: start",
             "2026-12-01 11:03:29,960 INFO start: main manifest_ok True"]
    assert RM.log_time(lines, "start: main") == "2026-11-30T22:25:32-06:00"
    assert RM.log_time(lines, "start: main", last=True) == "2026-12-01T11:03:29-06:00"
    assert RM.log_time(lines, "evaluate_run2") == RM.NR


def test_env_summary_and_package_differences():
    a = RM.env_summary({"time": "t", "python": "3.13.7", "cpu_logical": 16, "run_config": {"compute": {"num_threads": 10}},
                        "pip_freeze": ["numpy==2.5.5", "-e git+https://example.org/x#egg=y", "pandas==3.1.1"],
                        "out": "C:\\somewhere\\private"})
    assert a["packages"] == {"numpy": "2.5.5", "pandas": "3.1.1"} and a["threads_used"] == 10
    assert "out" not in a and a["ram_total_gb"] == RM.NR
    b = RM.env_summary({"pip_freeze": ["numpy==2.5.5", "pandas==3.2.0"]})
    assert RM.package_differences([a, b]) == {"pandas": ["3.1.1", "3.2.0"]}
    assert RM.env_summary(None) == {"recorded": RM.NR}


def test_output_hashes_checks_committed_tables(tmp_path):
    (tmp_path / "t.csv").write_text("a\n1\n")
    det = {"files": [{"file": "t.csv", "sha256": G.sha256(tmp_path / "t.csv"), "identical": True},
                     {"file": "gone.csv", "sha256": "0" * 64, "identical": True}]}
    out = RM.output_hashes(det, tmp_path)
    assert out[0]["committed_table_matches"] is True and out[0]["table"] == "outputs/tables/t.csv"
    assert out[1]["committed_table_matches"] == "table absent"


@pytest.mark.parametrize("bad", ["C:\\Users\\x\\data.parquet", "/home/x/data", "D:\\data"])
def test_personal_paths_rejected(bad):
    with pytest.raises(ValueError):
        RM.check_no_personal_path({"x": bad})
    RM.check_no_personal_path({"x": "outputs/tables/test_metrics.csv"})


def test_published_metadata_has_no_local_path():
    """The versioned metadata files contain no local path."""
    from wall.config import project_path
    for p in sorted(project_path("outputs", "run_metadata").glob("*.json")):
        RM.check_no_personal_path(json.loads(p.read_text(encoding="utf-8")))
