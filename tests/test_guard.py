"""Test-set guard (session 2, rule 2): test / external rows locked until the models are frozen."""
import json

import pandas as pd
import pytest

from wall import guard as G
from wall.config import project_path


def labels_file(tmp_path):
    df = pd.DataFrame({"source_db": "x", "id": range(6), "year": [2018, 2019, 2021, 2022, 2023, 2025],
                       "period": ["train", "train", "validation", "validation", "test", "test"],
                       "wall_smyth30": [True, False, True, False, True, False]})
    p = tmp_path / "labels.parquet"
    df.to_parquet(p, index=False)
    return p


def manifest(tmp_path, content=b"model", recorded=None):
    (tmp_path / "m2.txt").write_bytes(content)
    sha = recorded or G.sha256(tmp_path / "m2.txt")
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps({"models": [{"file": "m2.txt", "sha256": sha}]}))
    return p


def test_train_and_validation_are_open(tmp_path):
    df = G.load_labelled_rows(["train", "validation"], ["id", "year"], path=labels_file(tmp_path),
                              manifest=tmp_path / "none.json", tag_check=lambda: False)
    assert set(df["period"]) == {"train", "validation"} and df["year"].max() == 2022


@pytest.mark.parametrize("period", ["test", "external"])
def test_test_rows_refused_without_tag(tmp_path, period):
    with pytest.raises(G.TestAccessError, match="tag"):
        G.load_labelled_rows([period], ["id"], path=labels_file(tmp_path), manifest=manifest(tmp_path),
                             tag_check=lambda: False)


def test_test_rows_refused_with_tag_but_no_manifest(tmp_path):
    with pytest.raises(G.TestAccessError, match="manifest"):
        G.load_labelled_rows(["test"], ["id"], path=labels_file(tmp_path), manifest=tmp_path / "none.json",
                             tag_check=lambda: True)


def test_test_rows_refused_with_tag_but_hash_mismatch(tmp_path):
    m = manifest(tmp_path, recorded="0" * 64)
    with pytest.raises(G.TestAccessError, match="hash mismatch"):
        G.load_labelled_rows(["test"], ["id"], path=labels_file(tmp_path), manifest=m, tag_check=lambda: True)


def test_test_rows_refused_when_model_file_changed_after_freeze(tmp_path):
    m = manifest(tmp_path)
    (tmp_path / "m2.txt").write_bytes(b"refitted model")
    with pytest.raises(G.TestAccessError):
        G.assert_test_access(m, tag_check=lambda: True)


def test_test_rows_allowed_with_tag_and_matching_manifest(tmp_path):
    df = G.load_labelled_rows(["test"], ["id", "year"], path=labels_file(tmp_path), manifest=manifest(tmp_path),
                              tag_check=lambda: True)
    assert set(df["period"]) == {"test"} and len(df) == 2


def test_base_loader_filters_test_years(tmp_path):
    p = tmp_path / "base.parquet"
    pd.DataFrame({"id": range(4), "year": [2019, 2022, 2023, 2026]}).to_parquet(p, index=False)
    df = G.load_base_rows("core", ["id"], path=p)
    assert df["year"].max() == 2022
    with pytest.raises(G.TestAccessError):
        G.load_base_rows("core", ["id"], include_test=True, path=p, manifest=tmp_path / "none.json",
                         tag_check=lambda: False)


def test_real_repository_frozen_state():
    """Since the tag p06-models-frozen (end of session 2), the real repository opens test rows only
    with that tag and an intact manifest; without the tag it stays locked."""
    if not G.tag_exists():
        with pytest.raises(G.TestAccessError):
            G.assert_test_access()
        return
    manifest = project_path("models", "manifest.json")
    if manifest.exists() and all((manifest.parent / r["file"]).exists()
                                 for r in json.loads(manifest.read_text(encoding="utf-8"))["models"]):
        G.assert_test_access()          # tag + intact manifest: open
    with pytest.raises(G.TestAccessError):
        G.assert_test_access(tag_check=lambda: False)


def test_manifest_must_match_its_version_at_the_tag(tmp_path, monkeypatch):
    """Review I3: a manifest rewritten together with its models after the freeze passes the hash check
    but no longer matches the manifest committed at the tag, so access is refused."""
    monkeypatch.setattr(G, "project_path", lambda *p: tmp_path.joinpath(*p))
    m = manifest(tmp_path)
    frozen = m.read_text()
    G.assert_test_access(m, tag_check=lambda: True, tag_show=lambda tag, rel: frozen)    # identical: open
    (tmp_path / "m2.txt").write_bytes(b"refitted model")                                   # model and
    m.write_text(json.dumps({"models": [{"file": "m2.txt", "sha256": G.sha256(tmp_path / "m2.txt")}]}))  # manifest
    assert G.manifest_ok(m)[0]                                                          # hashes still pass
    with pytest.raises(G.TestAccessError, match="not bound to its freeze tag"):
        G.assert_test_access(m, tag_check=lambda: True, tag_show=lambda tag, rel: frozen)
    with pytest.raises(G.TestAccessError, match="not found at tag"):
        G.assert_test_access(m, tag_check=lambda: True, tag_show=lambda tag, rel: None)


REAL = [("main", lambda: project_path("models", "manifest.json"), G.FROZEN_TAG),
        ("robustness", G.robustness_manifest, G.ROBUSTNESS_TAG),
        ("posthoc", G.posthoc_manifest, G.POSTHOC_TAG)]


@pytest.mark.parametrize("name,path,tag", REAL, ids=[r[0] for r in REAL])
def test_real_manifests_match_their_tags(name, path, tag):
    """Each committed manifest (main, robustness, D37) equals its version at its freeze tag. The tags exist in
    any full clone (CI checks out the full history)."""
    assert G.tag_exists(tag), f"tag {tag} missing: clone with full history and tags"
    ok, why = G.manifest_matches_tag(path(), tag)
    assert ok, why


def _layer(tmp_path, monkeypatch):
    """A valid manifest with its model file, the project root moved to tmp_path."""
    monkeypatch.setattr(G, "project_path", lambda *p: tmp_path.joinpath(*p))
    (tmp_path / "m.bin").write_bytes(b"frozen")
    m = tmp_path / "manifest.json"
    m.write_text(json.dumps({"models": [{"file": "m.bin", "sha256": G.sha256(tmp_path / "m.bin")}]}))
    return m, m.read_text()


@pytest.mark.parametrize("layer", ["robustness", "posthoc"])
def test_leaf_manifest_bound_to_its_tag(tmp_path, monkeypatch, layer):
    """Second review I-3: for the robustness and D37 layers, a manifest rewritten together with its model file
    (hashes still matching) is refused because it differs from its version at the tag."""
    m, frozen = _layer(tmp_path, monkeypatch)
    upstream = "assert_test_access" if layer == "robustness" else "assert_robustness_access"
    monkeypatch.setattr(G, upstream, lambda *a, **k: None)
    fn = G.assert_robustness_access if layer == "robustness" else G.assert_posthoc_access
    fn(m, tag_check=lambda t: True, tag_show=lambda tag, rel: frozen)                 # identical: open
    (tmp_path / "m.bin").write_bytes(b"refitted")
    m.write_text(json.dumps({"models": [{"file": "m.bin", "sha256": G.sha256(tmp_path / "m.bin")}]}))
    assert G.manifest_ok(m)[0]
    with pytest.raises(G.TestAccessError, match="not bound to its freeze tag"):
        fn(m, tag_check=lambda t: True, tag_show=lambda tag, rel: frozen)


def test_verify_mode_reports_instead_of_refusing(tmp_path, monkeypatch):
    """WALL_VERIFY (verification replay in a clone with the published tags): a retrained manifest that differs
    from the tag is reported with a warning; without it, access is refused; a missing tag is refused in both."""
    m, frozen = _layer(tmp_path, monkeypatch)
    m.write_text(json.dumps({"models": [{"file": "m.bin", "sha256": G.sha256(tmp_path / "m.bin")}], "x": 1}))
    monkeypatch.delenv("WALL_VERIFY", raising=False)
    with pytest.raises(G.TestAccessError, match="not bound"):
        G.assert_test_access(m, tag_check=lambda: True, tag_show=lambda tag, rel: frozen)
    monkeypatch.setenv("WALL_VERIFY", "1")
    with pytest.warns(UserWarning, match="verification replay"):
        G.assert_test_access(m, tag_check=lambda: True, tag_show=lambda tag, rel: frozen)
    with pytest.raises(G.TestAccessError, match="tag"):
        G.assert_test_access(m, tag_check=lambda: False, tag_show=lambda tag, rel: frozen)


def test_prerequisite_guard_failure_stops_downstream(tmp_path, monkeypatch):
    """A failing upstream layer (main manifest not bound to its tag) stops the robustness and D37 guards before
    their own checks."""
    seen = []

    def show(tag, rel):
        seen.append(tag)
        return '{"models": []}' if tag == G.FROZEN_TAG else None

    monkeypatch.setattr(G, "manifest_ok", lambda *a, **k: (True, "ok"))
    for fn in (G.assert_robustness_access, G.assert_posthoc_access):
        seen.clear()
        with pytest.raises(G.TestAccessError, match="model manifest not bound"):
            fn(tmp_path / "leaf.json", tag_check=lambda t: True, tag_show=show)
        assert seen == [G.FROZEN_TAG]


def test_test_frames_require_the_guard(monkeypatch):
    """Session 3: the test and external frame builders refuse to run when the manifest check fails."""
    from wall import test_frames as TF
    monkeypatch.setattr(G, "manifest_ok", lambda *a, **k: (False, "simulated mismatch"))
    for fn in (TF.build_test_frame, TF.build_external_frame):
        with pytest.raises(G.TestAccessError):
            fn()
    with pytest.raises(G.TestAccessError):
        TF.load_test_frame("test")
