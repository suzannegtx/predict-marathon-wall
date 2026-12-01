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


def test_real_manifests_match_their_tags():
    """The committed manifests of the real repository equal their versions at the freeze tags."""
    for path, tag in ((project_path("models", "manifest.json"), G.FROZEN_TAG),
                      (G.robustness_manifest(), G.ROBUSTNESS_TAG)):
        if path.exists() and G.tag_exists(tag):
            ok, why = G.manifest_matches_tag(path, tag)
            assert ok, why


def test_test_frames_require_the_guard(monkeypatch):
    """Session 3: the test and external frame builders refuse to run when the manifest check fails."""
    from wall import test_frames as TF
    monkeypatch.setattr(G, "manifest_ok", lambda *a, **k: (False, "simulated mismatch"))
    for fn in (TF.build_test_frame, TF.build_external_frame):
        with pytest.raises(G.TestAccessError):
            fn()
    with pytest.raises(G.TestAccessError):
        TF.load_test_frame("test")
