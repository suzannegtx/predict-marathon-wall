"""The vendored Project 01 code and rules stay as copied (commit 48226a2)."""
import subprocess

import pytest
import yaml

from wall.config import CONFIG_DIR, PROJECT_ROOT
from wall.p01 import P01_COMMIT

P01_FILES = ["build_base", "age_bands", "timing_verification", "coverage_audit", "kpis", "selection_check"]
P01_REPO = PROJECT_ROOT.parent / "the-performance-paradox"


@pytest.mark.parametrize("name", P01_FILES)
def test_vendored_files_carry_origin_and_no_p01_imports(name):
    text = (PROJECT_ROOT / "src" / "wall" / "p01" / f"{name}.py").read_text(encoding="utf-8")
    assert text.startswith(f"# Vendored from Project 01 (The Performance Paradox), commit {P01_COMMIT}")
    assert "from src." not in text and "import src." not in text


def test_p01_rules_has_origin_header_and_sections():
    text = (CONFIG_DIR / "p01_rules.yaml").read_text(encoding="utf-8")
    assert f"commit {P01_COMMIT}" in text
    rules = yaml.safe_load(text)
    for key in ["sample", "row_filters", "timing", "age", "sex_flag", "pacing", "linkage", "analysis"]:
        assert key in rules
    assert rules["pacing"]["edition_min_usable_share"] == 0.90
    assert rules["sample"]["expected_core_editions"] == 131


@pytest.mark.needs_data
@pytest.mark.skipif(not (P01_REPO / ".git").exists(), reason="Project 01 repository not available")
def test_p01_rules_identical_to_project01_commit():
    shown = subprocess.run(["git", "-C", str(P01_REPO), "show", f"{P01_COMMIT}:config/study_config.yaml"],
                           capture_output=True, text=True, encoding="utf-8", check=True).stdout
    p01 = yaml.safe_load(shown)
    ours = yaml.safe_load((CONFIG_DIR / "p01_rules.yaml").read_text(encoding="utf-8"))
    for key in ours:
        if key != "release":
            assert ours[key] == p01[key], key
