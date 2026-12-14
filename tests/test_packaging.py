"""Package metadata (publication cleanup, block E): licence fields and dependencies consistent with
requirements.txt (lower bounds) and requirements.lock.txt (exact versions of the published runs)."""
import re
import tomllib

from packaging.version import Version

from wall.config import project_path

PROJECT = tomllib.loads(project_path("pyproject.toml").read_text(encoding="utf-8"))["project"]


def lines(name):
    return [l.strip() for l in project_path(name).read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith("#")]


def test_licence_fields_and_files():
    assert PROJECT["license"] == "MIT"
    for f in PROJECT["license-files"]:
        assert project_path(f).exists(), f
    assert "Copyright (c) 2026 Suzanne Guilteaux" in project_path("LICENSE").read_text(encoding="utf-8")
    assert project_path("LICENSE-CC-BY-4.0").read_text(encoding="utf-8").startswith("Attribution 4.0 International")


def test_dependencies_match_requirements_and_lock():
    deps = PROJECT["dependencies"] + sum(PROJECT["optional-dependencies"].values(), [])
    req = {re.split("[<>=]", l)[0].lower(): l for l in lines("requirements.txt")}
    lock = {l.split("==")[0].lower(): l.split("==")[1] for l in lines("requirements.lock.txt")}
    assert {d.split(">=")[0].lower() for d in deps} == set(req)
    for d in deps:
        name, low = d.split(">=")
        assert req[name.lower()] == d, d
        assert Version(lock[name.lower()]) >= Version(low), d
