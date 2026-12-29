import threading
import time

import pytest

from reader import jobs
from reader.sse import sse

WAIT = 5  # seconds; only reached when a test is already failing


@pytest.fixture(autouse=True)
def _threaded(settings):
    settings.JOBS_INLINE = False


@pytest.fixture
def key():
    return ("process", f"hash-{time.monotonic_ns()}")


def _wait_finished(job):
    deadline = time.monotonic() + WAIT
    while not job.finished and time.monotonic() < deadline:
        time.sleep(0.01)
    assert job.finished


def _gated(gate, first="a", last="b"):
    def factory():
        yield first
        assert gate.wait(WAIT)
        yield last
    return factory


def test_follow_replays_then_follows(key):
    gate = threading.Event()
    job = jobs.start(key, _gated(gate))
    stream = jobs.follow(job)
    assert next(stream) == "a"
    gate.set()
    assert list(stream) == ["b"]


def test_late_follower_replays_everything(key):
    job = jobs.start(key, lambda: iter(["a", "b", "c"]))
    _wait_finished(job)
    assert list(jobs.follow(job)) == ["a", "b", "c"]


def test_closing_follower_does_not_stop_job(key):
    gate = threading.Event()
    job = jobs.start(key, _gated(gate))
    stream = jobs.follow(job)
    next(stream)
    stream.close()  # the browser tab going away
    gate.set()
    _wait_finished(job)
    assert job.events == ["a", "b"]


def test_start_attaches_to_unfinished_job(key):
    gate = threading.Event()
    calls = []

    def factory():
        calls.append(1)
        return _gated(gate)()

    first = jobs.start(key, factory)
    second = jobs.start(key, factory)
    gate.set()
    _wait_finished(first)
    assert first is second
    assert len(calls) == 1


def test_failing_generator_finishes_with_error_event(key):
    def factory():
        yield "a"
        raise RuntimeError("boom\nline2")

    job = jobs.start(key, factory)
    _wait_finished(job)
    assert job.events == ["a", sse("error boom line2")]
    assert jobs.start(key, lambda: iter([])) is not job


def test_finished_job_is_not_reused_by_default(key, monkeypatch):
    job = jobs.start(key, lambda: iter(["a"]))
    _wait_finished(job)
    assert jobs.start(key, lambda: iter(["a"])) is not job

    reusable = jobs.start(key, lambda: iter(["a"]), reuse_finished=True)
    _wait_finished(reusable)
    assert jobs.start(key, lambda: iter([]), reuse_finished=True) is reusable
    monkeypatch.setattr(jobs, "RETENTION", 0)
    assert jobs.start(key, lambda: iter([]), reuse_finished=True) is not reusable


def test_keepalive_comment_while_idle(key):
    gate = threading.Event()
    job = jobs.start(key, _gated(gate, first="a"))
    stream = jobs.follow(job, keepalive=0.05)
    assert next(stream) == "a"
    assert next(stream) == ": keepalive\n\n"
    gate.set()
    assert list(stream)[-1] == "b"


def test_queued_jobs_run_one_at_a_time_in_order(key):
    log = []

    def make(name):
        def factory():
            log.append(f"start {name}")
            time.sleep(0.05)
            log.append(f"end {name}")
            yield name
        return factory

    started = [jobs.start((*key, n), make(n), queued=True) for n in ("1", "2", "3")]
    for job in started:
        _wait_finished(job)
        assert job.events[0] == sse("compile_queued")
    assert log == ["start 1", "end 1", "start 2", "end 2", "start 3", "end 3"]


def test_inline_mode_runs_synchronously(key, settings):
    settings.JOBS_INLINE = True
    job = jobs.start(key, lambda: iter(["a", "b"]))
    assert job.finished
    assert job.events == ["a", "b"]


def test_active_lists_only_unfinished_and_is_active_for_matches_hash(key):
    gate = threading.Event()
    job = jobs.start(key, _gated(gate))
    assert job in jobs.active()
    assert jobs.is_active_for(key[1])
    assert not jobs.is_active_for("some-other-hash")
    gate.set()
    _wait_finished(job)
    assert job not in jobs.active()
    assert not jobs.is_active_for(key[1])
