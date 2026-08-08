"""A tiny background job runner for style training.

Deliberately not Celery, not Redis, not a task queue service. One worker thread
and an in-process queue, because:

  * Style training is minutes, not hours.
  * A free Hugging Face Space is a single container with no sidecar services.
  * Adding a broker would be more infrastructure than the entire rest of the app.

Serialising to ONE worker is intentional, not laziness. Style training pins the
CPU; running three at once on a 2-vCPU Space makes all three slow *and* makes
generation requests stutter for everyone else. A queue with a visible position
is a better experience than three jobs crawling in parallel.

The honest caveat, which the UI states plainly: a free Space sleeps when idle.
If it sleeps mid-job, that job is lost. Progress is written to SQLite after every
update, so a lost job shows as `failed` on the next boot rather than hanging in
`training` forever. For anything that must not be lost, use the Colab notebook.
"""

from __future__ import annotations

import queue
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from api import store


@dataclass
class Job:
    style_id: str
    fn: Callable[[], None]


_q: "queue.Queue[Job]" = queue.Queue()
_worker: threading.Thread | None = None
_lock = threading.Lock()


def _run() -> None:
    while True:
        job = _q.get()
        try:
            job.fn()
        except Exception as e:
            traceback.print_exc()
            store.update_style(job.style_id, status="failed",
                               message=str(e)[:300], progress=0.0)
        finally:
            _q.task_done()


def start() -> None:
    """Idempotent — safe to call from startup and from a request handler."""
    global _worker
    with _lock:
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_run, daemon=True, name="lmm-jobs")
            _worker.start()


def submit(style_id: str, fn: Callable[[], None]) -> int:
    start()
    _q.put(Job(style_id, fn))
    return _q.qsize()


def pending() -> int:
    return _q.qsize()


def reset_orphans() -> int:
    """Mark jobs that were mid-flight when the process died.

    Without this, a Space restart leaves styles stuck at 'training' forever and
    the user sits watching a spinner that will never finish.
    """
    import sqlite3

    with sqlite3.connect(store.DB_PATH) as con:
        cur = con.execute(
            "UPDATE styles SET status='failed', "
            "message='interrupted by a server restart — please try again' "
            "WHERE status IN ('queued','training')"
        )
        return cur.rowcount
