"""Verification of a replay against the published results (second review B-3, user request of 2026-12-01).

Run in a disposable clone that holds the published commits and tags, after replaying the pipeline with the
chains' `--verify` flag (no tag created, nothing committed or pushed). Compares:

1. **Manifests**: for the three freezes (main, robustness, D37), the SHA-256 of every locally retrained model
   file against the manifest committed at its tag (byte identity across machines is not guaranteed).
2. **Public outputs**: every file the reference commit tracks under outputs/tables/, research/modelling/ and
   notebooks/ against the working tree. Text files are compared after normalising line endings; notebooks are
   compared on the text and HTML outputs of their code cells (images and execution metadata are not
   compared). outputs/run_metadata/ is not compared: it records the original runs' times and machine.

Writes data/verify/verify_report.json (gitignored) and prints a summary; exit code 1 if anything differs.

Usage:
    python -m wall.verify                 # reference = HEAD (the published state of the clone)
    python -m wall.verify --ref <commit>
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys

from wall import guard as G
from wall.config import project_path

PUBLIC_DIRS = ("outputs/tables", "research/modelling", "notebooks")
MANIFESTS = {"main": ("models/manifest.json", G.FROZEN_TAG),
             "robustness": ("models/robustness/manifest.json", G.ROBUSTNESS_TAG),
             "posthoc_d37": ("models/posthoc/manifest.json", G.POSTHOC_TAG)}


def git_bytes(ref: str, rel: str) -> bytes | None:
    p = subprocess.run(["git", "show", f"{ref}:{rel}"], cwd=project_path(), capture_output=True)
    return p.stdout if p.returncode == 0 else None


def tracked(ref: str, dirs=PUBLIC_DIRS) -> list[str]:
    p = subprocess.run(["git", "ls-tree", "-r", "--name-only", ref, "--", *dirs], cwd=project_path(),
                       capture_output=True, text=True, encoding="utf-8")
    return [x for x in p.stdout.splitlines() if x.strip()]


def normalise(b: bytes) -> bytes:
    return b.replace(b"\r\n", b"\n")


def notebook_outputs(b: bytes) -> list:
    """Text / HTML outputs of the code cells of a notebook (what a reader sees in tables and printed values)."""
    nb = json.loads(b.decode("utf-8"))
    out = []
    for c in nb.get("cells", []):
        if c.get("cell_type") != "code":
            continue
        for o in c.get("outputs", []):
            d = o.get("data", {})
            t = d.get("text/html") or d.get("text/plain") or o.get("text") or ""
            out.append("".join(t) if isinstance(t, list) else t)
    return out


def same_content(rel: str, ref_bytes: bytes, local_bytes: bytes) -> bool:
    if rel.endswith(".ipynb"):
        return notebook_outputs(ref_bytes) == notebook_outputs(local_bytes)
    return normalise(ref_bytes) == normalise(local_bytes)


def compare_outputs(ref: str = "HEAD") -> list[dict]:
    rows = []
    for rel in tracked(ref):
        p = project_path(*rel.split("/"))
        refb = git_bytes(ref, rel)
        if not p.exists():
            rows.append(dict(file=rel, status="missing locally"))
            continue
        ok = same_content(rel, refb, p.read_bytes())
        rows.append(dict(file=rel, status="identical" if ok else "differs",
                         sha256_reference=hashlib.sha256(normalise(refb)).hexdigest(),
                         sha256_local=hashlib.sha256(normalise(p.read_bytes())).hexdigest()))
    return rows


def compare_manifest(rel: str, tag: str) -> dict:
    """Local model files vs the manifest committed at `tag`."""
    at_tag = git_bytes(tag, rel)
    if at_tag is None:
        return dict(manifest=rel, tag=tag, status=f"no manifest at {tag}")
    recs = json.loads(at_tag.decode("utf-8"))["models"]
    base = project_path(*rel.split("/")).parent
    files = []
    for r in recs:
        f = base / r["file"]
        files.append(dict(file=r["file"], identical=f.exists() and G.sha256(f) == r["sha256"],
                          present=f.exists()))
    n_id = sum(x["identical"] for x in files)
    return dict(manifest=rel, tag=tag, files=len(files), identical=n_id, missing=sum(not x["present"] for x in files),
                status="identical" if n_id == len(files) else "differs", details=files)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    ref = argv[argv.index("--ref") + 1] if "--ref" in argv else "HEAD"
    man = {k: compare_manifest(rel, tag) for k, (rel, tag) in MANIFESTS.items()}
    outs = compare_outputs(ref)
    rep = dict(reference=ref, manifests=man, outputs=outs,
               not_compared=["outputs/run_metadata/ (times and machine of the original runs)",
                             "notebook images and execution metadata"])
    d = project_path("data", "verify")
    d.mkdir(parents=True, exist_ok=True)
    (d / "verify_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for k, m in man.items():
        print(f"manifest {k}: {m.get('identical', 0)} of {m.get('files', 0)} model files identical to {m['tag']} "
              f"({m['status']})")
    diff = [o for o in outs if o["status"] != "identical"]
    print(f"public outputs: {len(outs) - len(diff)} of {len(outs)} identical to {ref}")
    for o in diff:
        print(f"  {o['status']}: {o['file']}")
    print(f"report: {(d / 'verify_report.json').relative_to(project_path())}")
    return 0 if not diff and all(m["status"] == "identical" for m in man.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
