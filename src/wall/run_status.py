"""Progress of the background run, printed in French for the user (outputs/run/progress.json).

Usage:
    python -m wall.run_status
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

from wall.config import load_run
from wall.runctl import run_dir

STATE_FR = {"running": "en cours", "paused": "en pause", "stopped": "arrêté (STOP)",
            "finished": "terminé", "pending": "à faire", "done": "fait", "failed": "échec",
            "skipped": "sauté (dépendance)"}


def fmt(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    s = int(round(seconds))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min {s:02d} s"


def process_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        import psutil
        return psutil.pid_exists(pid) and "python" in psutil.Process(pid).name().lower()
    except Exception:
        return False


def summary(progress: dict, now: datetime | None = None) -> str:
    now = now or datetime.now().astimezone()
    tasks = progress.get("tasks", [])
    counts = {k: sum(t["status"] == k for t in tasks) for k in ("done", "running", "pending", "failed", "skipped")}
    done_s = [t["seconds"] for t in tasks if t["status"] == "done" and t["seconds"] is not None]
    started = datetime.fromisoformat(progress["started"]) if progress.get("started") else None
    elapsed = (now - started).total_seconds() if started else None
    # remaining: measured mean per group when available, else the task's prior estimate
    by_group: dict[str, list[float]] = {}
    for t in tasks:
        if t["status"] == "done" and t["seconds"] is not None:
            by_group.setdefault(t["group"], []).append(t["seconds"])
    overall = sum(done_s) / len(done_s) if done_s else None
    remaining, unknown = 0.0, 0
    for t in tasks:
        if t["status"] in ("pending", "running"):
            g = by_group.get(t["group"])
            est = sum(g) / len(g) if g else (t.get("est_seconds") or overall)
            if est is None:
                unknown += 1
            else:
                remaining += est
    cur = progress.get("current")
    lines = [f"Exécution « {progress.get('name')} » : {STATE_FR.get(progress.get('state'), progress.get('state'))}"
             f" (processus {progress.get('pid')}, {'actif' if process_alive(progress.get('pid')) else 'inactif'})",
             f"Tâches : {counts['done']} faites, {counts['running']} en cours, {counts['pending']} restantes"
             + (f", {counts['failed']} en échec" if counts["failed"] else "")
             + (f", {counts['skipped']} sautées" if counts["skipped"] else "") + f" (total {len(tasks)})"]
    if cur:
        cs = datetime.fromisoformat(progress["current_started"]) if progress.get("current_started") else None
        lines.append(f"Tâche en cours : {cur}" + (f" (depuis {fmt((now - cs).total_seconds())})" if cs else ""))
    lines.append(f"Temps écoulé : {fmt(elapsed)} ; temps de calcul cumulé des tâches faites : {fmt(sum(done_s))}")
    lines.append(f"Temps restant estimé : {fmt(remaining)}"
                 + (f" (+ {unknown} tâches sans estimation)" if unknown else ""))
    groups = {}
    for t in tasks:
        g = groups.setdefault(t["group"] or "-", {"done": 0, "total": 0})
        g["total"] += 1
        g["done"] += t["status"] == "done"
    lines.append("Par étape : " + " ; ".join(f"{g} {v['done']}/{v['total']}" for g, v in groups.items()))
    fails = [t["id"] for t in tasks if t["status"] == "failed"]
    if fails:
        lines.append("Échecs (voir le journal .log du dossier) : " + ", ".join(fails))
    lines.append(f"Mis à jour : {progress.get('updated')}")
    return "\n".join(lines)


def main() -> int:
    rd = run_dir(load_run())
    if len(sys.argv) > 1 and sys.argv[1] in ("robustness", "posthoc"):   # session 4 chain, D37 chain
        rd = rd / sys.argv[1]
    p = rd / "progress.json"
    if not p.exists():
        print(f"Aucune exécution trouvée ({p} absent).")
        return 1
    print(summary(json.loads(p.read_text(encoding="utf-8"))))
    for f, msg in [("PAUSE", "Fichier PAUSE présent : le calcul attend."),
                   ("STOP", "Fichier STOP présent : arrêt après la tâche en cours.")]:
        if (rd / f).exists():
            print(msg)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
