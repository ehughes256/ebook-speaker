# Background jobs for processing and compile — design

Status: awaiting approval. Nothing built.

## Intent

Processing a book (`stream_view`) and compiling it (`compile_stream_view`) both run
inside the browser's SSE request, so closing the tab stops the work. The user wants to
start a book or a compile, leave, and come back to finished results — for both steps.

## Goals

- Closing or reloading the progress/compile page does **not** stop the job.
- Reopening the page shows the job's history so far, then follows it live.
- "Compile all chapters" keeps going with the tab closed, one chapter after another.
- The user can find running jobs again without remembering a URL.
- Compiles never run two at a time (one GPU); a compile that has to wait says so.

## Non-goals

- Surviving a server restart or Ctrl-C. Startup already marks `processing` books
  `failed`, and every pass resumes from the files on disk; that stays the recovery path.
- More than one server process (the compile lock and Chatterbox model are per-process
  already).
- Cancel buttons, job history after completion, or a job database table.
- Any change to what `run_pipeline`, `run_book_pipeline` and `run_compile` do or yield.

## Anti-goals

- Adding Celery, Redis, a worker process or a migration.
- Breaking the event strings the pages parse. Changes to events are additive only.

## Approaches considered

- **A. Background threads + in-memory event log per job (chosen).** No new
  dependencies or processes; the generators are reused as they are. Jobs die with the
  server; `runserver`'s autoreload restarts the server on every saved code file, which
  kills a running job (run with `--noreload`).
- B. A, plus a `Job` table. Status and history survive a restart, but a thread cannot be
  resumed anyway, so the extra table and migration buy little.
- C. A separate worker process polling a DB queue. Survives web restarts and
  autoreloads, but means two processes to run and the most code, for one local user.

## Design

### `reader/jobs.py` (new)

A small registry of in-process jobs, keyed by `("process", hash)`,
`("compile", hash, chapter_or_None)`.

- `Job`: an append-only list of SSE strings, a `threading.Condition`, a `finished` flag,
  and a `finished_at` time.
- `start(key, factory)`: if an unfinished job exists for `key`, return it (attach, don't
  duplicate). Compile also attaches to a job that finished less than 10 minutes ago, so a
  page reload right after "done" replays the result instead of recompiling. Otherwise create it and run `factory()` — the existing generator — on a
  thread, appending each event and notifying waiters. Always finish with a `finally`
  that marks the job finished and closes the thread's DB connection.
- `follow(job)`: a generator for the request to return. It yields every event already
  recorded (replay), then blocks on the condition for new ones, and ends when the job is
  finished and drained. It sends an SSE comment (`: keepalive`) every ~15s while idle.
  The follower's disconnect (`GeneratorExit`) ends only the follower, never the job.
- Finished jobs stay in the registry for 10 minutes and are then dropped.
- `active()`: the unfinished jobs, for the upload page.

### Processing

`stream_view` becomes "attach or start, then follow":

1. Book `done` → emit `done` (unchanged).
2. An **unfinished** job for the book exists → follow it. (A finished job is ignored
   here: the book's database status is the truth, and following a stale failed job would
   block a retry.)
3. Otherwise claim the book exactly as today (`_claim_for_processing`; still the guard
   against a second process and against stale claims). If the claim fails and there is no
   job, emit the existing "Another process is already handling this book." error.
4. Start the job. Its runner is today's `_event_stream` body moved off the request:
   the heartbeat refresh, the `finished`/`finally` final-status write, and the
   `failed`+message handling all move with it unchanged.

Pass 1 already emits per-chunk events, so the event-driven heartbeat keeps working.

### Compile

- `compile_stream_view` becomes "attach or start, then follow" for key
  `("compile", hash, chapter)`. This replaces the in-process `_active_compiles` guard in
  `run_compile`; attaching to the running job is the behavior now, not an error.
- Compile jobs are executed by **one long-lived worker thread** reading a FIFO queue, so
  at most one compile runs and waiting jobs run in order. A queued job's first event is
  `compile_queued` (new, additive); `compile.html` and `compile_all.html` show
  "Waiting for another compile…" for it and otherwise ignore it.
- `compile_all_view` (GET) enqueues a compile job for every chapter that has no
  `full.mp3`, in chapter order, before rendering. The existing page JS then attaches to
  each chapter's stream in order and works unchanged — a chapter that is already queued,
  running or finished is just attached to. With the tab closed, the queue still drains.

### Finding jobs again

`upload_view` gets an "In progress" list from `jobs.active()` (one query for titles):
processing books link to `/progress/<hash>/`, compiles link to their compile page.

### Deleting a book

`delete_view` refuses (400, "a job is running for this book") while any job for the
hash is unfinished; otherwise a running thread keeps writing into a deleted directory.

### Dev server

README / CLAUDE.md note: run `runserver --noreload` while jobs are running; an autoreload
kills them. (Startup recovery still makes this safe, just annoying.)

## Constraints

- Django's DB connections are per-thread: runner threads must close theirs on exit.
- `tts._synthesize_lock` stays; it is what keeps one voice loaded at a time.
- Voice generation with Qwen (GPU) can overlap a compile; not addressed here.
- Event strings keep going through `reader.sse.sse`; the keepalive is a comment, not an
  event.
- Memory: a job holds its events (~30 bytes each; a 10k-segment compile is ~300 KB) until
  10 minutes after it finishes.

## Left to the builder

- How tests run jobs. Recommended: a `JOBS_INLINE` setting (on in tests) that runs the
  runner synchronously in the caller, so `TestCase`-based view tests keep working
  without cross-thread DB access; thread behavior gets its own few tests.
- Exact registry/TTL cleanup mechanics, and the thread/worker naming.
- The wording and styling of the "queued" and "In progress" UI.

## Calls I made (not discussed)

- Compile is a single FIFO worker; processing gets a thread per book (it is API-bound,
  so two books at once is fine).
- `compile_all_view` starts the jobs on page load (GET with a side effect, like the
  existing stream URLs).
- Delete is refused while a job runs, instead of cancelling it.
- 10-minute retention, 15-second keepalive.
- Consequence of the retention rule: clicking "Compile audio" again within 10 minutes of a
  compile finishing replays that result instead of recompiling. After 10 minutes it
  recompiles, as today.
