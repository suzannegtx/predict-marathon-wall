"""Run metadata of each frozen computation (review I3): outputs/run_metadata/<name>.json, versioned.

Assembled from what the runs recorded (gitignored run logs and environment records under outputs/run/, the
determinism JSON files of outputs/tables/, the manifests, git tags); nothing is re-run. A value that was not
recorded is written "not recorded". No local file name holding individual data and no personal path is written:
only release-relative names of the public input files, repository-relative names of the published tables, and
the hostname-free environment fields.

Contents per computation (main models, robustness R1-R9, D37):
- git: freeze tag, its commit and date, code commit recorded in the manifest, evaluation code commit;
- inputs: SHA-256 of the Pace Notes release files read (computed when this file is written, from the read-only
  release copy, and checked against the release's own SHA256SUMS.txt; the runs themselves did not record them);
- environment: Python, platform, processor, physical / logical CPUs, RAM, threads used, package versions;
- timeline (Chicago time, from the run logs): start and end of training, freeze, each evaluation run;
- outputs: SHA-256 of every table of the determinism check (both runs identical), checked against the current
  committed tables.

Usage:
    python -m wall.run_metadata
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

from wall import guard as G
from wall.config import project_path

NR = "not recorded"
TZ_NOTE = "Chicago time (UTC-06:00 on these dates), as written by the run logs"
RELEASE_FILES = ["core/race_records.parquet", "core/edition_meta.parquet", "core/race_conditions.parquet",
                 "core/qa_row_flags.parquet", "core/record_flags.parquet", "core/pending_review_flags.parquet",
                 "core/EDITION-TIERS.csv", "core/RELEASE-ROW-EXCLUSIONS.parquet", "core/course_segments.parquet",
                 "person_ids/person-ids-v5.1-race_results_linked.parquet",
                 "person_ids/person-ids-v5.1-persons.parquet"]
LOG_TS = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2})")
FORBIDDEN = (re.compile(r"[A-Za-z]:\\"), re.compile(r"/Users/|\\Users\\"), re.compile(r"/home/"))


# ---------------------------------------------------------------- readers (pure, tested)


def log_time(lines: list[str], pattern: str, last: bool = False, offset: str = "-06:00") -> str:
    """ISO time of the first (or last) log line matching `pattern`; "not recorded" if none."""
    hits = [ln for ln in lines if re.search(pattern, ln)]
    if not hits:
        return NR
    m = LOG_TS.match(hits[-1] if last else hits[0])
    return f"{m.group(1)}T{m.group(2)}{offset}" if m else NR


def env_summary(rec: dict | None) -> dict:
    """Machine and software fields of an environment record (no path, no hostname)."""
    if not rec:
        return {"recorded": NR}
    pk = {}
    for line in rec.get("pip_freeze", []) if isinstance(rec.get("pip_freeze"), list) else \
            str(rec.get("pip_freeze", "")).splitlines():
        if "==" in line and not line.startswith("-e"):
            n, v = line.split("==", 1)
            pk[n.strip()] = v.strip()
    rc = rec.get("run_config", {}) or {}
    return {"recorded_at": rec.get("time", NR), "python": rec.get("python", NR), "platform": rec.get("platform", NR),
            "processor": rec.get("processor", NR), "cpu_physical": rec.get("cpu_physical", NR),
            "cpu_logical": rec.get("cpu_logical", NR), "ram_total_gb": rec.get("ram_total_gb", NR),
            "threads_used": (rc.get("compute") or {}).get("num_threads", NR), "seed": rc.get("seed", NR),
            "packages": pk or NR}


def package_differences(envs: list[dict]) -> dict:
    """Packages whose version differs between environment summaries (empty = same environment)."""
    pks = [e["packages"] for e in envs if isinstance(e.get("packages"), dict)]
    names = sorted(set().union(*pks)) if pks else []
    return {n: [p.get(n, "absent") for p in pks] for n in names if len({p.get(n, "absent") for p in pks}) > 1}


def output_hashes(det: dict, tables: Path) -> list[dict]:
    """Tables of a determinism record with their SHA-256, and whether the committed table still matches."""
    out = []
    for f in det.get("files", []):
        p = tables / f["file"]
        cur = G.sha256(p) if p.exists() else None
        out.append({"table": f"outputs/tables/{f['file']}", "sha256": f["sha256"],
                    "identical_in_both_runs": f.get("identical", NR),
                    "committed_table_matches": (cur == f["sha256"]) if cur else "table absent"})
    return out


def check_no_personal_path(obj) -> None:
    text = json.dumps(obj)
    for rx in FORBIDDEN:
        if rx.search(text):
            raise ValueError(f"run metadata would contain a local path ({rx.pattern})")


# ---------------------------------------------------------------- sources (local files)


def _git(*args: str) -> str:
    p = subprocess.run(["git", *args], cwd=project_path(), capture_output=True, text=True, encoding="utf-8")
    return p.stdout.strip() if p.returncode == 0 else NR


def committed_sha256(tag: str, relpath: str) -> str:
    """SHA-256 of a file as committed at `tag` (independent of the local line endings)."""
    p = subprocess.run(["git", "show", f"{tag}:{relpath}"], cwd=project_path(), capture_output=True)
    return hashlib.sha256(p.stdout).hexdigest() if p.returncode == 0 else NR


def tag_info(tag: str) -> dict:
    return {"tag": tag, "commit": _git("rev-list", "-n", "1", "--abbrev-commit", tag),
            "tag_date": _git("for-each-ref", f"refs/tags/{tag}", "--format=%(taggerdate:iso-strict)") or NR}


def _env(name: str) -> dict | None:
    p = project_path("outputs", "run", name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _lines(*parts: str) -> list[str]:
    p = project_path("outputs", "run", *parts)
    return p.read_text(encoding="utf-8", errors="replace").splitlines() if p.exists() else []


def _json(*parts: str) -> dict:
    p = project_path(*parts)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def release_inputs() -> dict:
    """SHA-256 of the release files read, from the read-only copy configured in config/paths.yaml."""
    from wall.data import load_rules
    paths = load_rules()["_paths"]
    roots = {"core": Path(paths["core_dir"]), "person_ids": Path(paths["person_ids_dir"])}
    sums = {}
    s = roots["core"] / "SHA256SUMS.txt"
    if s.exists():
        for line in s.read_text(encoding="utf-8").splitlines():
            if line.strip():
                h, n = line.split(maxsplit=1)
                sums[f"core/{n.strip()}"] = h
    files = []
    for rel in RELEASE_FILES:
        sub, name = rel.split("/", 1)
        p = roots[sub] / name
        h = G.sha256(p) if p.exists() else NR
        files.append({"file": rel, "sha256": h,
                      "matches_release_SHA256SUMS": (sums[rel] == h) if rel in sums else "not listed"})
    return {"release": "pace-notes-marathon-half-20261113-1113",
            "doi": "10.6084/m9.figshare.34858428.v3", "licence": "CC BY 4.0 (A. Kam)",
            "note": "hashes computed when this metadata was written (2026-12-01) from the read-only release copy; "
                    "the runs did not record input hashes. Intermediate files under data/ are not listed (row "
                    "level, gitignored).",
            "files": files}


# ---------------------------------------------------------------- records


def main_record(inputs: dict) -> dict:
    tr, va, ev = _lines("training.log"), _lines("validation.log"), _lines("evaluate_test.log")
    man = _json("models", "manifest.json")
    envs = [env_summary(_env("env_training_20261130_134209.json")),
            env_summary(_env("env_validation_20261130_183215.json")),
            env_summary(_env("env_test_20261130_190016.json")), env_summary(_env("env_test_20261130_193742.json"))]
    starts = [ln for ln in ev if "evaluate_test start" in ln]
    ends = [ln for ln in ev if "evaluate_test finished" in ln]
    return {
        "computation": "main models (session 2) and their single test evaluation (session 3)",
        "status": "pre-specified (analysis plan v1, tag p06-analysis-plan-v1)",
        "git": {**tag_info(G.FROZEN_TAG), "manifest": "models/manifest.json",
                "manifest_sha256_at_tag": committed_sha256(G.FROZEN_TAG, "models/manifest.json"),
                "code_commit_in_manifest": man.get("code_commit", NR),
                "evaluation_code_commit": "83e688e (recorded in wall.test_report)",
                "manifest_files": man.get("n_models", NR)},
        "inputs": inputs,
        "environment": {"training": envs[0], "validation": envs[1], "evaluation_run1": envs[2],
                        "evaluation_run2": envs[3], "package_differences": package_differences(envs)},
        "timeline": {"time_zone": TZ_NOTE,
                     "training_start": log_time(tr, r"INFO run training:"),
                     "training_end": log_time(tr, r"INFO run training finished"),
                     "validation_start": log_time(va, r"INFO"), "validation_end": log_time(va, r"INFO", last=True),
                     "freeze_tag": tag_info(G.FROZEN_TAG)["tag_date"],
                     "evaluation_run1_start": log_time(starts[:1], "."), "evaluation_run1_end": log_time(ends[:1], "."),
                     "evaluation_run2_start": log_time(starts[1:2], "."), "evaluation_run2_end": log_time(ends[1:2], ".")},
        "outputs": {"determinism": "outputs/tables/test_determinism.json",
                    "tables": output_hashes(_json("outputs", "tables", "test_determinism.json"),
                                            project_path("outputs", "tables"))},
        "notes": ["Post-hoc test analyses D33 and D34 were computed afterwards from the saved predictions "
                  "(no model used); they are not part of this frozen computation."],
    }


def chain_record(kind: str, inputs: dict) -> dict:
    """Robustness (session 4) or D37 chain, from its runctl log."""
    if kind == "robustness":
        rd, log, tag, man_path, det = "robustness", "robustness.log", G.ROBUSTNESS_TAG, G.robustness_manifest(), \
            "rob_determinism.json"
        env_names = ["env_robustness_20261130_222532.json", "env_robustness_20261201_110329.json",
                     "env_evaluate_robustness_20261130_224137.json", "env_evaluate_robustness_20261201_110334.json"]
        first_task, status = "prep__labels", "pre-specified (analysis plan v1 §8, D35)"
        what = "robustness models R1-R9 (session 4) and their single test evaluation"
    else:
        rd, log, tag, man_path, det = "posthoc", "posthoc.log", G.POSTHOC_TAG, G.posthoc_manifest(), \
            "posthoc_determinism.json"
        env_names = ["env_posthoc_20261201_154436.json", "env_evaluate_posthoc_20261201_154858.json",
                     "env_evaluate_posthoc_20261201_160955.json"]
        first_task, status = "prep__history", "post hoc, decided after the independent review (D37)"
        what = "D37 post-hoc check models and their single test evaluation"
    ln = _lines(rd, log)
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    envs = {n.replace(".json", ""): env_summary(_env(f"{rd}/{n}")) for n in env_names}
    tl = {"time_zone": TZ_NOTE,
          "chain_start": log_time(ln, r"INFO start: main manifest_ok"),
          "training_start": log_time(ln, rf"task {first_task}: start"),
          "training_end": log_time(ln, r"task manifest: done"),
          "freeze_tag": tag_info(tag)["tag_date"],
          "evaluation_run1_start": log_time(ln, r"task evaluate_run1: start"),
          "evaluation_run1_end": log_time(ln, r"task evaluate_run1: done"),
          "evaluation_run2_start": log_time(ln, r"task evaluate_run2: start"),
          "evaluation_run2_end": log_time(ln, r"task evaluate_run2: done"),
          "chain_end": log_time(ln, r"INFO run \w+ finished", last=True)}
    notes = []
    if kind == "robustness":
        tl.update(stopped_on_request=log_time(ln, r"STOP file found"),
                  resumed=log_time(ln, r"INFO start: main manifest_ok", last=True),
                  subgroups_d36_start=log_time(ln, r"task subgroups: start"),
                  subgroups_d36_end=log_time(ln, r"task subgroups: done"))
        notes = ["The first evaluation run spent about 7 h in standby and hibernation (computer on battery); both "
                 "runs gave identical hashes. The chain was stopped on request after run 1 and resumed.",
                 "D36 subgroups (post hoc) were computed by the same chain from the saved predictions of the main "
                 "models (single run; table outputs/tables/test_d36_subgroups.csv)."]
    else:
        notes = ["src/wall/run_posthoc.py and run_robustness.py were edited during evaluation run 1 (git push "
                 "calls only; logged in the protocol); both runs gave identical hashes."]
    rec = {"computation": what, "status": status,
           "git": {**tag_info(tag), "manifest": man_path.relative_to(project_path()).as_posix(),
                   "manifest_sha256_at_tag": committed_sha256(tag, man_path.relative_to(project_path()).as_posix()),
                   "code_commit_in_manifest": man.get("code_commit", NR),
                   "manifest_files": len(man.get("models", []))},
           "inputs": inputs,
           "environment": {**envs, "package_differences": package_differences(list(envs.values()))},
           "timeline": tl,
           "outputs": {"determinism": f"outputs/tables/{det}",
                       "tables": output_hashes(_json("outputs", "tables", det), project_path("outputs", "tables"))},
           "notes": notes}
    if kind == "robustness":
        sg = project_path("outputs", "tables", "test_d36_subgroups.csv")
        rec["outputs"]["single_run_tables"] = [{"table": "outputs/tables/test_d36_subgroups.csv",
                                                "sha256": G.sha256(sg) if sg.exists() else NR}]
    return rec


def write(name: str, rec: dict) -> Path:
    check_no_personal_path(rec)
    d = project_path("outputs", "run_metadata")
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.json"
    p.write_text(json.dumps(rec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def main() -> int:
    inputs = release_inputs()
    for name, rec in (("main", main_record(inputs)), ("robustness", chain_record("robustness", inputs)),
                      ("posthoc_d37", chain_record("posthoc", inputs))):
        print("written", write(name, rec).relative_to(project_path()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
