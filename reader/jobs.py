"""In-process background jobs.

A job runs one of the app's SSE generators on a thread and records every event it
yields, so the page that started it can disappear and a later page can replay the
history and follow the rest. Closing a browser tab ends only the follower
(`follow`), never the job.

shortcut: in-memory and per-process. Jobs die with the server (startup already fails
books left "processing", and every pass resumes from files); use a database table or
a worker process if jobs ever need to survive a restart or span several processes.
"""

import logging
import queue
import threading
import time

from django.conf import settings
from django.db import connection

from reader.sse import sse

logger = logging.getLogger(__name__)

# How long a finished job stays attachable/replayable before it is forgotten.
RETENTION = 600

_jobs: dict[tuple, "Job"] = {}
_lock = threading.Lock()
_compile_queue: queue.Queue = queue.Queue()
_compile_worker = None


class Job:
    def __init__(self, key: tuple):
        self.key = key
        self.events: list[str] = []
        self.finished = False
        self.finished_at: float | None = None
        self.cond = threading.Condition()

    def _append(self, event: str) -> None:
        with self.cond:
            self.events.append(event)
            self.cond.notify_all()

    def _finish(self) -> None:
        with self.cond:
            self.finished = True
            self.finished_at = time.monotonic()
            self.cond.notify_all()


def _run(job: Job, factory) -> None:
    try:
        for event in factory():
            job._append(event)
    except Exception as exc:
        logger.exception("job %r raised", job.key)
        job._append(sse(f"error {exc}"))
    finally:
        job._finish()
        if not settings.JOBS_INLINE:
            connection.close()  # Django connections are per-thread


def _compile_loop() -> None:
    while True:
        job, factory = _compile_queue.get()
        _run(job, factory)


def _ensure_compile_worker() -> None:
    global _compile_worker
    with _lock:
        if _compile_worker is None or not _compile_worker.is_alive():
            _compile_worker = threading.Thread(target=_compile_loop, daemon=True)
            _compile_worker.start()


def start(key: tuple, factory, *, queued: bool = False, reuse_finished: bool = False) -> Job:
    """Run `factory()` (a generator of SSE strings) as the job for `key`.

    An unfinished job for `key` is returned instead of starting a second one. With
    `reuse_finished`, a job that finished within RETENTION seconds is returned too.
    `queued` jobs run one at a time, in order, on a single worker thread.
    """
    now = time.monotonic()
    with _lock:
        for k, j in list(_jobs.items()):
            if j.finished and now - j.finished_at > RETENTION:
                del _jobs[k]
        existing = _jobs.get(key)
        if existing and (not existing.finished or (reuse_finished and now - existing.finished_at <= RETENTION)):
            return existing
        job = _jobs[key] = Job(key)
        if queued:
            job._append(sse("compile_queued"))

    if settings.JOBS_INLINE:
        _run(job, factory)
    elif queued:
        _ensure_compile_worker()
        _compile_queue.put((job, factory))
    else:
        threading.Thread(target=_run, args=(job, factory), daemon=True).start()
    return job


def follow(job: Job, keepalive: float = 15.0):
    """Yield the job's events: everything recorded so far, then new ones as they arrive.

    While the job is idle, yields an SSE comment every `keepalive` seconds so the
    connection is not dropped. Ends when the job is finished and fully replayed.
    """
    seen = 0
    while True:
        with job.cond:
            while seen >= len(job.events) and not job.finished:
                if not job.cond.wait(timeout=keepalive):
                    break
            chunk = job.events[seen:]
            finished = job.finished
        if chunk:
            seen += len(chunk)
            yield from chunk
        elif finished:
            return
        else:
            yield ": keepalive\n\n"


def get(key: tuple) -> Job | None:
    with _lock:
        return _jobs.get(key)


def active() -> list[Job]:
    with _lock:
        return [j for j in _jobs.values() if not j.finished]


def is_active_for(content_hash: str) -> bool:
    return any(len(j.key) > 1 and j.key[1] == content_hash for j in active())
