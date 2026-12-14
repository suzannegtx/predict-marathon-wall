"""No tracked file holds an absolute user path (publication cleanup, block B): such paths name the machine's
account. Generic examples (`<repo_root>`, `C:\\path\\to\\...`) are used instead."""
import re
import subprocess

import pytest

from wall.config import project_path

# Built by concatenation so that this file does not match itself.
PATTERNS = [re.compile(p) for p in (r"[A-Za-z]:[\\/]+" + "Users" + r"[\\/]", r"/c/" + "Users/",
                                    "/" + "Users/", "/" + "home/")]
# Files that define or test the same check on fabricated paths.
ALLOWED = {"src/wall/run_metadata.py", "tests/test_run_metadata.py"}


def tracked_text_files() -> list[str]:
    p = subprocess.run(["git", "ls-files"], cwd=project_path(), capture_output=True, text=True, encoding="utf-8")
    out = []
    for rel in p.stdout.splitlines():
        b = project_path(*rel.split("/")).read_bytes()
        if b"\0" not in b[:8192]:
            out.append(rel)
    return out


def personal_paths(text: str) -> list[str]:
    return [m.group(0) for p in PATTERNS for m in p.finditer(text)]


def test_no_absolute_user_path_in_tracked_files():
    bad = {}
    for rel in tracked_text_files():
        if rel in ALLOWED:
            continue
        hits = personal_paths(project_path(*rel.split("/")).read_text(encoding="utf-8", errors="replace"))
        if hits:
            bad[rel] = len(hits)
    assert not bad, f"absolute user paths in tracked files: {bad}"


@pytest.mark.parametrize("text", ["C:\\" + "Users\\someone\\x", "C:/" + "Users/someone", "/c/" + "Users/someone",
                                  "/" + "Users/someone/x", "/" + "home/someone/x"])
def test_patterns_catch_user_paths(text):
    assert personal_paths(text)


def test_generic_examples_pass():
    assert not personal_paths(r"<repo_root>\data and C:\path\to\predict-marathon-wall")
