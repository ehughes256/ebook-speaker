# Background Jobs Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Book processing and audiobook compilation keep running when the browser tab closes, and the pages replay and follow them when reopened.

**Architecture:** A new `reader/jobs.py` runs each job's existing generator on a background thread and records its SSE strings in an in-memory list. The stream views become "attach to the job, or start it, then follow it". Compiles run on one FIFO worker thread so only one runs at a time.

**Tech Stack:** Django 6.1, Python `threading` / `queue`, pytest + pytest-django. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-28-background-jobs-design.md`

## Global Constraints

- Work on a new branch (`background-jobs`), not `main`.
- No new dependencies, no migration, no worker process.
- `run_pipeline`, `run_book_pipeline` and `run_compile` keep yielding the same events; the only new event is `compile_queued`. Every event still goes through `reader.sse.sse`.
- Finished jobs are kept in memory for 600 seconds (`jobs.RETENTION`); the idle keepalive is a `: keepalive` SSE comment every 15 seconds.
- A process job only attaches to an **unfinished** job; a compile job attaches to an unfinished job or one finished less than `RETENTION` seconds ago.
- Run `python -m pytest -q` after every task; the suite must stay green (246 tests at the start).

## Review Focus

- Closing the follower (browser tab) mid-job must not stop the job. Pinned in Task 1 and Task 2.
- A job whose generator raises must end as finished with an `error` event and a freed registry slot, so the next request can start a new one. Task 1.
- Two simultaneous requests for one book must run the pipeline once. Task 2.
- A failed process job must not block a retry for 10 minutes (finished jobs ignored by process). Task 2.
- Deleting a book while a job runs must be refused; after it finishes, deleting works. Task 5.

---

### Task 1: The jobs module

**Files:**
- Create: `reader/jobs.py`, `tests/test_jobs.py`
- Modify: `config/settings.py` (add `JOBS_INLINE`), `tests/conftest.py` (autouse fixture turning it on)

**Interfaces:**
- Produces:
  - `RETENTION = 600`
  - `class Job` with `key: tuple`, `events: list[str]`, `finished: bool`, `finished_at: float | None`
  - `start(key: tuple, factory: Callable[[], Iterator[str]], *, queued: bool = False, reuse_finished: bool = False) -> Job`
  - `follow(job: Job, keepalive: float = 15.0) -> Iterator[str]`
  - `get(key: tuple) -> Job | None`, `active() -> list[Job]`, `is_active_for(content_hash: str) -> bool` (key[1] is the hash)
- Setting: `JOBS_INLINE` (bool, default `False`, from env). When true, `start` runs the factory to completion in the caller's thread before returning (for tests); queued jobs also run inline.

- [ ] **Step 1: Write failing tests in `tests/test_jobs.py`.** Every test here sets `settings.JOBS_INLINE = False` (a local fixture) and uses plain generators, no database. Each test uses a unique key. Tests:
  - `test_follow_replays_then_follows`: a factory yielding `a`, waiting on a `threading.Event`, then `b`; start, release the event, `list(follow(job))` equals `["a", "b"]`.
  - `test_late_follower_replays_everything`: after the job finished, `list(follow(job))` still returns all events.
  - `test_closing_follower_does_not_stop_job`: start a gated job, take one item from `follow`, `.close()` it, release the gate; the job reaches `finished` and has all events.
  - `test_start_attaches_to_unfinished_job`: two `start` calls with one key return the same `Job`; the factory ran once.
  - `test_failing_generator_finishes_with_error_event`: factory raises `RuntimeError("boom\nline2")` after one event; job ends `finished`, last event is `data: error boom line2\n\n` (via `sse`), and a second `start` with that key creates a new job.
  - `test_finished_job_is_not_reused_by_default`: after finish, `start` returns a new job; with `reuse_finished=True` inside the retention window it returns the old one; after patching `jobs.RETENTION` to 0 it returns a new one.
  - `test_keepalive_comment_while_idle`: with `keepalive=0.05` and a gated job, the first item from `follow` is `": keepalive\n\n"`.
  - `test_queued_jobs_run_one_at_a_time_in_order`: three `queued=True` jobs whose factories record start/end into a shared list; assert no overlap and FIFO order; each job's first event is `data: compile_queued\n\n`.
  - `test_inline_mode_runs_synchronously`: with `JOBS_INLINE = True`, `start(...)` returns an already-finished job.
  - `test_active_lists_only_unfinished_and_is_active_for_matches_hash`.

- [ ] **Step 2: Run `python -m pytest tests/test_jobs.py -q`.** Expected: FAIL (module not found).

- [ ] **Step 3: Implement `reader/jobs.py`** per the interfaces above.
  - Registry dict guarded by one lock; `Job` holds a `threading.Condition`.
  - A runner iterates the factory, appends each event and `notify_all`s. On `Exception` it appends `sse(f"error {exc}")`. A `finally` sets `finished`/`finished_at`, notifies, and calls `django.db.connection.close()` (skip when inline).
  - Non-queued jobs run on their own daemon thread; queued jobs are put on a module `queue.Queue` served by one lazily started daemon worker thread, and get `sse("compile_queued")` as their first event at creation.
  - `follow` yields `job.events[i:]` under the condition, waits with the keepalive timeout, yields `": keepalive\n\n"` on timeout, and returns once the job is finished and drained.
  - Each `start` first drops finished jobs older than `RETENTION`.

- [ ] **Step 4: Add `JOBS_INLINE = config("JOBS_INLINE", default=False, cast=bool)` to `config/settings.py` and an autouse fixture in `tests/conftest.py` that sets `settings.JOBS_INLINE = True`.** Run `python -m pytest -q`. Expected: PASS (246 existing + the new ones).

- [ ] **Step 5: Commit** — `git add reader/jobs.py tests/test_jobs.py config/settings.py tests/conftest.py && git commit -m "Add in-process background job registry"`

---

### Task 2: Processing runs as a job

**Files:**
- Modify: `reader/views.py` (`stream_view`), `tests/test_views.py` (`StreamViewClaimTest`)

**Interfaces:**
- Consumes: `jobs.start`, `jobs.follow`, `jobs.get` (Task 1); `_claim_for_processing` and `_event_stream_response` (existing).
- Produces: `_process_events(content_hash, pipeline_gen) -> Iterator[str]` in `views.py` — today's `_event_stream` body (heartbeat, `finished` flag, final status write in `finally`), without `close_old_connections()`. Job key: `("process", content_hash)`.

- [ ] **Step 1: Write failing tests** in `StreamViewClaimTest` (a `TransactionTestCase`; use `self.settings(JOBS_INLINE=False)` for the threaded ones, and a `threading.Event` gate in the patched `run_pipeline` generator):
  - `test_closing_the_stream_does_not_stop_the_pipeline`: open the stream, read one event, `response.close()`, release the gate, wait for the job to finish (`jobs.get(("process", hash)).finished`), assert book status `done`. **Replaces** `test_client_disconnect_does_not_leave_book_processing`.
  - `test_second_request_attaches_instead_of_refusing`: start a gated job, a second GET streams the same events and `run_pipeline` is called once; neither response contains "Another process".
  - `test_reopened_stream_replays_earlier_events`: first request reads `parsing` then closes; a second request's body contains `parsing` and the later events.
  - `test_failed_job_does_not_block_retry`: pipeline yields `error x`; afterwards book is `failed`; a new GET starts a new run (run_pipeline called twice).
  - Keep the existing claim tests (live/stale/pending/failed/missing raw) — they run inline via the fixture and must still pass.

- [ ] **Step 2: Run `python -m pytest tests/test_views.py -k StreamViewClaim -q`.** Expected: the new tests FAIL.

- [ ] **Step 3: Rewrite `stream_view`:** keep the `done` shortcut, the missing-raw check and the claim. Order: `done` → unfinished `("process", hash)` job exists → follow it; otherwise claim (0 rows and no job → the existing "Another process…" error); then `jobs.start(key, lambda: _process_events(...))` and return `_event_stream_response(jobs.follow(job))`. Extract `_process_events` from the old `_event_stream`; its `finished`/`finally` semantics are unchanged.

- [ ] **Step 4: Run `python -m pytest -q`.** Expected: PASS.

- [ ] **Step 5: Commit** — `git commit -am "Run book processing as a background job"`

---

### Task 3: Compile runs as a queued job

**Files:**
- Modify: `reader/views.py` (`compile_stream_view`), `reader/compile.py` (remove the `_active_compiles` guard and `run_compile` wrapper; rename `_compile` back to `run_compile`), `reader/templates/reader/compile.html`, `reader/templates/reader/compile_all.html`, `tests/test_compile.py`, `tests/test_views.py`

**Interfaces:**
- Consumes: `jobs.start(..., queued=True, reuse_finished=True)`, `jobs.follow`.
- Produces: job key `("compile", content_hash, chapter_or_None)`; new event `compile_queued`.

- [ ] **Step 1: Write failing tests.**
  - `tests/test_views.py` (`CompileStreamJobTest`, `TestCase`, inline): `test_compile_stream_runs_as_job` patches `reader.views.run_compile` to yield `compile_progress 1 1`, `done`; response body contains them and `jobs.get(("compile", hash, None))` exists. `test_recently_finished_compile_is_replayed_not_rerun`: two GETs call `run_compile` once. `test_compile_stream_requires_done_book` keeps the existing 404.
  - Delete `test_compile_refuses_a_second_run_of_the_same_book` from `tests/test_compile.py` (the guard goes away; attaching is the new behavior, covered above and in Task 1).

- [ ] **Step 2: Run the new tests.** Expected: FAIL.

- [ ] **Step 3: Implement.** `compile_stream_view` calls `jobs.start(key, lambda: run_compile(content_hash, chapter), queued=True, reuse_finished=True)` and returns the follower. In `compile.py` delete `_active_compiles`, its lock and the wrapper; `run_compile` is the former `_compile` body. In both templates handle `data === 'compile_queued'` by setting the status text to "Waiting for another compile…" (the next real event overwrites it).

- [ ] **Step 4: Run `python -m pytest -q`.** Expected: PASS. Update the CLAUDE.md sentence about `run_compile` refusing a second run (now: attaches to the running job).

- [ ] **Step 5: Commit** — `git commit -am "Run compile as a queued background job"`

---

### Task 4: Compile-all enqueues every chapter server-side

**Files:**
- Modify: `reader/views.py` (`compile_all_view`), `tests/test_views.py`

**Interfaces:**
- Consumes: `jobs.start` (Task 1) with the same keys and flags as Task 3.

- [ ] **Step 1: Write failing tests** (`TestCase`, inline, `run_compile` patched, a 3-chapter book on disk with chapter 2 already compiled):
  - `test_compile_all_enqueues_missing_chapters_in_order`: GET the page; `jobs.get(("compile", hash, 1))` and `(…, 3)` exist, `(…, 2)` does not; the patched `run_compile` was called for chapter 1 then 3.
  - `test_compile_all_twice_does_not_duplicate`: a second GET starts no new runs (queued/running/recently-finished jobs are reused).
  - `test_compile_all_single_document_book_enqueues_one_job` (key chapter `None`).

- [ ] **Step 2: Run them.** Expected: FAIL.

- [ ] **Step 3: In `compile_all_view`**, after computing `missing`, call `jobs.start(("compile", content_hash, idx), …, queued=True, reuse_finished=True)` for each, in chapter order, using the same factory as `compile_stream_view` (share one small helper `_start_compile_job(content_hash, chapter)` in `views.py` between the two views). The page JS is unchanged.

- [ ] **Step 4: Run `python -m pytest -q`.** Expected: PASS.

- [ ] **Step 5: Commit** — `git commit -am "Enqueue all missing chapter compiles when the compile-all page loads"`

---

### Task 5: Find running jobs, protect deletes, document

**Files:**
- Modify: `reader/views.py` (`upload_view`, `delete_view`), `reader/templates/reader/upload.html`, `CLAUDE.md`, `README.md`, `tests/test_views.py`

**Interfaces:**
- Consumes: `jobs.active()`, `jobs.is_active_for(hash)`.
- Produces: `upload_view` context key `running`: list of `{"title": str, "kind": "process" | "compile", "url": str}`.

- [ ] **Step 1: Write failing tests.**
  - `test_upload_page_lists_running_jobs`: with a gated threaded process job and a queued compile job for one book (`self.settings(JOBS_INLINE=False)`), the response context `running` has one `process` entry linking to `reader:progress` and one `compile` entry linking to the matching compile page; finished jobs are absent.
  - `test_delete_is_refused_while_a_job_runs`: POST delete returns 400 and the book still exists; after the job finishes, the same POST redirects and deletes it.

- [ ] **Step 2: Run them.** Expected: FAIL.

- [ ] **Step 3: Implement.** `upload_view` builds `running` from `jobs.active()` with one `ProcessedBook` query for titles (skip jobs whose book is gone). `delete_view` returns `HttpResponseBadRequest("A job is running for this book.")` when `jobs.is_active_for(content_hash)`. `upload.html` renders an "In progress" list only when `running` is non-empty. CLAUDE.md and README: describe `reader/jobs.py` and the request flow (stream views attach/start), and tell users to run `runserver --noreload` while jobs run, since autoreload kills them.

- [ ] **Step 4: Run `python -m pytest -q`.** Expected: PASS. Then run the app manually: start a small book, close the tab, reopen `/progress/<hash>/` and confirm it replays and finishes; do the same for a compile and for compile-all with two chapters.

- [ ] **Step 5: Commit** — `git commit -am "List running jobs, refuse deleting a running book, document jobs"`

---

## Self-review notes

- Spec coverage: registry/follow/retention/keepalive → Task 1; processing → Task 2; compile FIFO + `compile_queued` → Tasks 1, 3; compile-all → Task 4; upload list, delete refusal, `--noreload` docs → Task 5. The spec's non-goals have no tasks, as intended.
- The compile queue lives in `jobs.py` (Task 1) and is used by Tasks 3 and 4; `reuse_finished` appears in the same three call sites.
