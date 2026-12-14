"""Verification of a replay against the published results (second review B-3, user request of 2026-12-01).

Run in a disposable clone that holds the published commits and tags, after replaying the pipeline with the
chains' `--verify` flag (no tag created, nothing committed or pushed). Compares:

1. **Manifests**: for the three freezes (main, robustness, D37), the SHA-256 of every locally retrained model
   file against the manifest committed at its tag. Byte identity across machines is not guaranteed, so a
   difference is **informative**: reported as a warning, exit code 0, unless `--strict`.
2. **Public outputs**: every file the reference commit tracks under outputs/tables/, research/modelling/ and
   notebooks/ against the working tree. Text files are compared after normalising line endings; notebooks are
   compared on the text and HTML outputs of their code cells (images and execution metadata are not
   compared). outputs/run_metadata/ is not compared: it records the original runs' times and machine.
   **Run times** differ on every replay and are not compared byte for byte: timing files (`STRUCTURE_ONLY`) are
   checked for the same structure (same keys and types), timing columns (`TIMING_COLUMNS`) are dropped from CSV
   tables and from the Markdown tables of the reports, and the wall-clock sentence of the validation report is
   compared without its times.
   **Historical keys** (`HISTORICAL_KEYS`) of a JSON record are kept for the record and not compared: the
   post-hoc determinism record keeps the fingerprints of the original, unmasked run under `pre_d38` (D40),
   while a replay writes only the fingerprints of the masked tables it produces.

Writes data/verify/verify_report.json (gitignored) and prints a summary. Exit code 1 if a public output differs
or is missing; a model-hash difference fails only with `--strict`.

Usage:
    python -m wall.verify                 # reference = HEAD (the published state of the clone)
    python -m wall.verify --ref <commit>
    python -m wall.verify --strict        # also fail when a retrained model file differs from its manifest
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import subprocess
import sys

from wall import guard as G
from wall.config import project_path

PUBLIC_DIRS = ("outputs/tables", "research/modelling", "notebooks")
# Run times and machine fields: never compared byte for byte.
STRUCTURE_ONLY = {"outputs/tables/training_wallclock.json"}
TIMING_COLUMNS = {"seconds", "fit_seconds", "compute_seconds", "estimated_seconds", "wall_seconds",
                  "compute_minutes", "estimated_minutes", "cpu_count", "platform", "started", "finished"}
# Keys kept for the record in a published JSON file and absent from a replay's version (D40).
HISTORICAL_KEYS = {"outputs/tables/posthoc_determinism.json": {"pre_d38"}}
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:[+-]\d{2}:\d{2}|Z)?")
_HOURS = re.compile(r"\d+(?:\.\d+)? h\b")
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


def structure(x):
    """Keys and value types of a JSON value (values themselves ignored)."""
    if isinstance(x, dict):
        return {k: structure(v) for k, v in x.items()}
    if isinstance(x, list):
        return [structure(v) for v in x[:1]]
    return "number" if isinstance(x, (int, float)) and not isinstance(x, bool) else type(x).__name__


def csv_without_timing(b: bytes) -> list[list[str]]:
    rows = list(csv.reader(io.StringIO(normalise(b).decode("utf-8"))))
    if not rows:
        return rows
    keep = [i for i, c in enumerate(rows[0]) if c not in TIMING_COLUMNS]
    return [[r[i] for i in keep if i < len(r)] for r in rows]


def markdown_without_timing(b: bytes) -> str:
    """Markdown with the timing columns of its tables blanked and the times of the wall-clock sentence removed."""
    out, drop = [], set()
    for line in normalise(b).decode("utf-8").split("\n"):
        if line.startswith("|"):
            cells = line.split("|")
            names = [c.strip() for c in cells]
            if any(n in TIMING_COLUMNS for n in names):
                drop = {i for i, n in enumerate(names) if n in TIMING_COLUMNS}
            line = "|".join("" if i in drop else c for i, c in enumerate(cells))
        else:
            drop = set()
            if "wall-clock" in line:
                line = _HOURS.sub("<h>", _TIME.sub("<time>", line))
        out.append(line)
    return "\n".join(out)


def compare(rel: str, ref_bytes: bytes, local_bytes: bytes) -> str:
    """'identical', 'identical apart from run times', 'same structure (run times)' or 'differs'."""
    if rel.endswith(".ipynb"):
        return "identical" if notebook_outputs(ref_bytes) == notebook_outputs(local_bytes) else "differs"
    if normalise(ref_bytes) == normalise(local_bytes):
        return "identical"
    if rel in STRUCTURE_ONLY:
        same = structure(json.loads(ref_bytes)) == structure(json.loads(local_bytes))
        return "same structure (run times)" if same else "differs"
    if rel in HISTORICAL_KEYS:
        drop = HISTORICAL_KEYS[rel]
        ref, loc = json.loads(ref_bytes), json.loads(local_bytes)
        same = {k: v for k, v in ref.items() if k not in drop} == {k: v for k, v in loc.items() if k not in drop}
        return "identical apart from historical keys" if same else "differs"
    if rel.endswith(".csv") and csv_without_timing(ref_bytes) == csv_without_timing(local_bytes):
        return "identical apart from run times"
    if rel.endswith(".md") and markdown_without_timing(ref_bytes) == markdown_without_timing(local_bytes):
        return "identical apart from run times"
    return "differs"


def same_content(rel: str, ref_bytes: bytes, local_bytes: bytes) -> bool:
    return compare(rel, ref_bytes, local_bytes) != "differs"


def compare_outputs(ref: str = "HEAD") -> list[dict]:
    rows = []
    for rel in tracked(ref):
        p = project_path(*rel.split("/"))
        refb = git_bytes(ref, rel)
        if not p.exists():
            rows.append(dict(file=rel, status="missing locally"))
            continue
        rows.append(dict(file=rel, status=compare(rel, refb, p.read_bytes()),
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
    strict = "--strict" in argv
    man = {k: compare_manifest(rel, tag) for k, (rel, tag) in MANIFESTS.items()}
    outs = compare_outputs(ref)
    rep = dict(reference=ref, manifests=man, outputs=outs,
               not_compared=["outputs/run_metadata/ (times and machine of the original runs)",
                             "notebook images and execution metadata"])
    d = project_path("data", "verify")
    d.mkdir(parents=True, exist_ok=True)
    (d / "verify_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    for k, m in man.items():
        warn = "" if m["status"] == "identical" else (" -- FAILURE (--strict)" if strict else
                                                       " -- warning only: byte identity across machines is not "
                                                       "guaranteed; use --strict to fail")
        print(f"manifest {k}: {m.get('identical', 0)} of {m.get('files', 0)} model files identical to {m['tag']} "
              f"({m['status']}){warn}")
    diff = [o for o in outs if o["status"] in ("differs", "missing locally")]
    timing = [o for o in outs if o["status"] not in ("identical", "differs", "missing locally")]
    print(f"public outputs: {len(outs) - len(diff)} of {len(outs)} match {ref} "
          f"({len(timing)} of them apart from run times)")
    for o in diff:
        print(f"  {o['status']}: {o['file']}")
    print(f"report: {(d / 'verify_report.json').relative_to(project_path())}")
    manifests_ok = all(m["status"] == "identical" for m in man.values())
    return 0 if not diff and (manifests_ok or not strict) else 1


if __name__ == "__main__":
    raise SystemExit(main())
