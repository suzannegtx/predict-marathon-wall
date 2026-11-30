"""Run control for long background jobs (modelling phase).

- Low process priority (psutil BELOW_NORMAL_PRIORITY_CLASS) so the user's applications stay responsive.
- `keep_awake()`: prevents system sleep while computing (Windows SetThreadExecutionState with
  ES_CONTINUOUS | ES_SYSTEM_REQUIRED; the display may turn off) and restores the normal state on exit,
  including on error.
- Control files in the run directory, checked between two tasks: PAUSE (wait while it exists),
  STOP (finish cleanly before the next task).
- Resumable task store: every finished task writes `tasks/<task_id>.json`; a restart skips it.
- Progress (`progress.json`) and an environment snapshot (pip freeze, CPU, RAM, Python) per run.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from wall.config import load_run, project_path

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


class StopRequested(RuntimeError):
    """The STOP control file was found between two tasks."""


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def default_threads(physical: int | None) -> int:
    """Default num_threads: physical cores - 2, at least 2."""
    return max(2, (physical or 4) - 2)


def run_dir(cfg: dict | None = None) -> Path:
    cfg = cfg or load_run()
    p = project_path(cfg["paths"]["run_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_low_priority() -> bool:
    """Lower the current process priority (below normal on Windows, nice 10 elsewhere)."""
    try:
        import psutil
        proc = psutil.Process()
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
        return True
    except Exception:  # priority is a comfort setting, never a reason to fail a run
        return False


@contextlib.contextmanager
def keep_awake(enabled: bool = True):
    """Prevent system sleep while the block runs (Windows only); always restore the normal state."""
    active = False
    if enabled and os.name == "nt":
        import ctypes
        active = bool(ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED))
    try:
        yield active
    finally:
        if active:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)


def environment() -> dict[str, Any]:
    """Environment snapshot recorded with every run (rule 4 of the modelling phase)."""
    try:
        import psutil
        phys, logi = psutil.cpu_count(logical=False), psutil.cpu_count(logical=True)
        vm = psutil.virtual_memory()
        ram = dict(ram_total_gb=round(vm.total / 2**30, 1), ram_available_gb=round(vm.available / 2**30, 1))
    except ImportError:
        phys, logi, ram = None, os.cpu_count(), {}
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    return dict(time=now(), python=sys.version, platform=platform.platform(), processor=platform.processor(),
                cpu_physical=phys, cpu_logical=logi, **ram, pip_freeze=freeze.splitlines())


def setup_logging(path: Path) -> logging.Logger:
    log = logging.getLogger("wall.run")
    if not any(isinstance(h, logging.FileHandler) and Path(h.baseFilename) == path for h in log.handlers):
        h = logging.FileHandler(path, encoding="utf-8")
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        log.addHandler(h)
    log.setLevel(logging.INFO)
    return log


@dataclass
class Task:
    """One unit of resumable work. `fn` returns a JSON-serialisable result (aggregates only)."""
    id: str
    fn: Callable[[], dict]
    group: str = ""
    depends_on: tuple[str, ...] = ()
    est_seconds: float | None = None   # used for the remaining-time estimate before the first measure


@dataclass
class Runner:
    """Sequential queue (one heavy job at a time) with PAUSE / STOP files, resume and progress."""
    name: str
    directory: Path
    poll_seconds: float = 30
    sleep: Callable[[float], None] = time.sleep
    log: logging.Logger | None = None
    _started: float = field(default=0.0, init=False)

    def __post_init__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.tasks_dir.mkdir(exist_ok=True)
        self.log = self.log or setup_logging(self.directory / "training.log")

    @property
    def tasks_dir(self) -> Path:
        return self.directory / "tasks"

    def done_path(self, task_id: str) -> Path:
        return self.tasks_dir / f"{task_id.replace('/', '__')}.json"

    def is_done(self, task_id: str) -> bool:
        p = self.done_path(task_id)
        return p.exists() and json.loads(p.read_text(encoding="utf-8")).get("status") == "done"

    def result(self, task_id: str) -> dict:
        return json.loads(self.done_path(task_id).read_text(encoding="utf-8"))["result"]

    def wait_if_paused(self) -> None:
        pause = self.directory / "PAUSE"
        if pause.exists():
            self.log.info("PAUSE file found: waiting")
            self._progress(state="paused")
        while pause.exists():
            if (self.directory / "STOP").exists():
                break
            self.sleep(self.poll_seconds)

    def check_stop(self) -> None:
        if (self.directory / "STOP").exists():
            self.log.info("STOP file found: stopping cleanly")
            raise StopRequested

    def _progress(self, tasks: list[Task] | None = None, current: str | None = None, state: str = "running"):
        p = self.directory / "progress.json"
        prev = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        tasks = tasks if tasks is not None else getattr(self, "_tasks", [])
        info = []
        for t in tasks:
            rec = None
            if self.done_path(t.id).exists():
                rec = json.loads(self.done_path(t.id).read_text(encoding="utf-8"))
            info.append(dict(id=t.id, group=t.group, status=(rec or {}).get("status", "pending"),
                             seconds=(rec or {}).get("seconds"), est_seconds=t.est_seconds))
        if current:
            for i in info:
                if i["id"] == current:
                    i["status"] = "running"
        out = dict(name=self.name, state=state, pid=os.getpid(), updated=now(),
                   started=prev.get("started") if prev.get("pid") == os.getpid() else now(),
                   current=current, current_started=now() if current else None, tasks=info)
        if current and prev.get("current") == current and prev.get("pid") == os.getpid():
            out["current_started"] = prev.get("current_started")
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=1), encoding="utf-8")
        os.replace(tmp, p)

    def run(self, tasks: list[Task]) -> dict[str, str]:
        """Run pending tasks in order. A failed task is logged; tasks depending on it are skipped."""
        self._tasks = tasks
        status: dict[str, str] = {}
        self._progress(tasks)
        self.log.info("run %s: %d tasks, %d already done", self.name, len(tasks),
                      sum(self.is_done(t.id) for t in tasks))
        try:
            for t in tasks:
                if self.is_done(t.id):
                    status[t.id] = "done"
                    continue
                self.wait_if_paused()
                self.check_stop()
                bad = [d for d in t.depends_on if status.get(d, "done" if self.is_done(d) else "missing") != "done"]
                if bad:
                    status[t.id] = "skipped"
                    self.log.warning("task %s skipped: dependencies not done %s", t.id, bad)
                    continue
                self._progress(tasks, current=t.id)
                self.log.info("task %s: start", t.id)
                t0 = time.perf_counter()
                try:
                    res = t.fn()
                    rec = dict(status="done", seconds=round(time.perf_counter() - t0, 1), finished=now(), result=res)
                    status[t.id] = "done"
                    self.log.info("task %s: done in %.1f s", t.id, rec["seconds"])
                except StopRequested:
                    raise
                except Exception as e:  # record and continue with independent tasks
                    rec = dict(status="failed", seconds=round(time.perf_counter() - t0, 1), finished=now(),
                               error=f"{type(e).__name__}: {e}")
                    status[t.id] = "failed"
                    self.log.exception("task %s failed", t.id)
                self.done_path(t.id).write_text(json.dumps(rec, indent=1, default=float), encoding="utf-8")
                self._progress(tasks)
        except StopRequested:
            self._progress(tasks, state="stopped")
            return status
        self._progress(tasks, state="finished")
        self.log.info("run %s finished: %s", self.name,
                      {s: sum(v == s for v in status.values()) for s in set(status.values())})
        return status


def launch_detached(module: str, args: list[str] | None = None) -> int:
    """Start `python -m <module>` as a hidden process independent of the calling terminal (Windows)."""
    py = Path(sys.executable)
    pyw = py.with_name("pythonw.exe")
    exe = str(pyw if pyw.exists() else py)
    flags = 0
    if os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    p = subprocess.Popen([exe, "-m", module, *(args or [])], cwd=project_path(), creationflags=flags,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         close_fds=True)
    return p.pid
