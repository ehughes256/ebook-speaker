# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in OPENAI_API_KEY, ELEVENLABS_API_KEY, and DB_* values
python manage.py migrate
python manage.py runserver
```

The app uses **PostgreSQL** (configured in `config/settings.py`, read from `DB_*` env
vars). Create a matching database/role before `migrate`, e.g.:

```bash
createdb reader   # then set DB_NAME / DB_USER / DB_PASSWORD / DB_HOST / DB_PORT in .env
```

`ffmpeg` must be on `PATH` (used for audiobook compilation and ElevenLabs WAV conversion).

GPU-only dependencies (not in requirements.txt — install separately on the target machine):
```bash
pip install qwen-tts torch chatterbox-tts
pip install voxcpm   # only for NARRATION_ENGINE=voxcpm2
pip install "setuptools<81"                  # see note below — required by chatterbox
pip install flash-attn --no-build-isolation  # optional, improves Qwen TTS speed
```

The `setuptools` pin is load-bearing: `chatterbox-tts` pulls in `resemble-perth`, whose
`perth/perth_net/__init__.py` imports `pkg_resources`, which setuptools removed in 81.
`resemble-perth` 1.0.1 is the latest release and is not fixed upstream. Worse, `perth`
catches the resulting `ImportError` and sets `PerthImplicitWatermarker = None`, so the
symptom is not a missing module but `TypeError: 'NoneType' object is not callable` from
`ChatterboxTTS.from_pretrained` — i.e. any compile fails at model load. If that error
appears, check the setuptools version first.

Voice **samples** can be produced via the ElevenLabs API (no GPU). Local Qwen TTS and
full audiobook **compilation** (Chatterbox) require a CUDA GPU.

## Commands

```bash
# Run all tests
python -m pytest -v

# Run a single test
python -m pytest tests/test_ingestion.py::test_compute_hash_deterministic -v

# Run a test file
python -m pytest tests/test_pipeline.py -v

# Django checks
python manage.py check
python manage.py migrate
```

## Architecture

The app accepts an ebook (PDF/EPUB) or text, runs a three-pass LLM + TTS pipeline to
produce an annotated narration script with per-character voice samples, and can then
compile the whole book into a single multi-voice MP3 audiobook. Output is
content-addressed by SHA-256, so re-uploading the same content is an instant cache hit
and interrupted runs resume.

### Background jobs (`reader/jobs.py`)

`stream_view`, `compile_stream_view` and `compile_all_view` don't run the pipeline in the
request: they `jobs.start` it on a thread (compiles on one FIFO worker, so one at a time)
and return `jobs.follow(job)`, which replays the job's recorded events and then follows
it. Closing the tab ends only the follower. Jobs are in-memory and per-process: they die
with the server (run `runserver --noreload` while jobs run), and finished jobs are kept
`jobs.RETENTION` seconds. A process job only attaches to an unfinished job; a compile job
also attaches to one finished within `RETENTION`. `delete_view` refuses while a job runs,
and `upload_view` lists running jobs. Tests run jobs inline (`JOBS_INLINE`, set in
`tests/conftest.py`); thread behaviour is tested with it switched off.

### Request flow

1. **Upload** (`/`) → POST to `/process/` → computes SHA-256 of normalized text →
   `get_or_create` a `ProcessedBook` → writes `raw.txt` (and per-chapter `raw.txt` files
   for multi-chapter books) → fetches cover art → redirects to `/progress/<hash>/`
2. **Progress** (`/progress/<hash>/`) → page opens `EventSource` to `/stream/<hash>/` →
   runs the pipeline synchronously, streaming SSE events → JS redirects to
   `/results/<hash>/` on `done`. `stream_view` marks the book `done`/`failed` at the end.

   `stream_view` claims the book first (`_claim_for_processing`) by flipping its status
   to `processing`, so two concurrent requests can't both run the pipeline; the loser
   gets an `error` event. Because nothing resets that flag if the process dies mid-run,
   a claim is also granted when the book is already `processing` but its `updated_at` is
   older than `STALE_PROCESSING_AFTER` — the running pipeline refreshes `updated_at`
   every `HEARTBEAT_INTERVAL` to prove it is alive. Note `QuerySet.update()` bypasses
   `auto_now`, so every status write sets `updated_at` explicitly.

   Waiting out that timeout is only the fallback. A process starting up means every
   `processing` row in the table belongs to a dead owner, so `ReaderConfig.ready()`
   calls `apps.release_abandoned_claims()` to fail them immediately — otherwise a crash
   or Ctrl-C locks the user out of their own book for `STALE_PROCESSING_AFTER`. That
   release is skipped when the process is not serving (`apps._serving()`, an allow-list:
   under `manage.py` only `runserver` serves, so `migrate`, `shell` and the rest — which
   may run beside a live server mid-pipeline — never release; pytest is excluded too).

   Only pipeline *events* refresh the heartbeat, so the pipeline must keep yielding
   within `STALE_PROCESSING_AFTER` (Pass 1 emits `extract_progress` per chunk for this).
   `stream_view` writes the final status in a `finally`, so a client disconnect
   (`GeneratorExit`) marks the book `failed` instead of leaving it `processing`.
3. **Results** (`/results/<hash>/`) → renders speakers + annotated script; speakers can be
   edited and individual voices regenerated; full-audiobook compilation is launched here.
4. **Listen** (`/listen/`, `/listen/<hash>/`) → library of books that have a compiled
   `full.mp3`, with a player per chapter.

Other routes: `/m4b/<hash>/` (+ `stream/`, `download/`: M4B build page, SSE job, attachment), `/compile/<hash>/[<chapter>/]` + `/compile/<hash>/[<chapter>/]stream/`
(SSE compilation), `/audio/<hash>/[<chapter>/]` (serve `full.mp3`), `/voice/.../regenerate/`,
`/speaker/.../update/`, `/cover/<hash>/`, `/delete/<hash>/`.

### Pipeline (`reader/pipeline.py`)

Two generators yield SSE strings (always via `reader.sse.sse`, never an f-string — a
newline in an interpolated exception message would otherwise end the `data:` field early
and truncate the event); `stream_view` picks based on whether `chapters.json` exists:

- **`run_pipeline()`** — single-document books.
- **`run_book_pipeline()`** — multi-chapter books; the speaker cast accumulates across
  chapters and each chapter writes into `chapters/NN/`.

Both run three passes:

- **Pass 1** — `llm.extract_speakers()` per chunk → `merge_speakers()` → canonical speaker
  list (name, sex, age, nationality, traits, aliases).
- **Pass 2** — `llm.annotate_chunk()` per chunk with the speaker list →
  `output.normalize_speaker_names()` rewrites tags (incl. aliases) to match `speakers.txt`
  → writes `speakers.txt` and `annotated.txt`.
- **Pass 3** — `tts.generate_voice_sample()` per speaker → writes `voices/<slug>.wav`.

Each pass is skipped (resumed) when its output files already exist. Pass 3 failures emit
`voice_warning` events and are skipped; the pipeline always ends with `done`.

### Voice generation (`reader/tts.py`)

`generate_voice_sample()` uses **ElevenLabs Voice Design** (preferred when
`ELEVENLABS_API_KEY` is set; description built by `build_elevenlabs_description`), and
falls back to the local **Qwen3-TTS VoiceDesign** model (`get_tts_model`, CUDA;
description built by `build_instruct`). ElevenLabs returns MP3, converted to WAV via
`ffmpeg`.

### Compilation (`reader/compile.py`)

`run_compile()` (a separate SSE generator, triggered from results) parses `annotated.txt`
into per-line segments, synthesizes each line in the matching character's cloned voice
using **Chatterbox TTS** (`get_chatterbox_model`, CUDA; Turbo by default, see
`CHATTERBOX_MODEL`; with `original`, mood maps to an `exaggeration` value), converts to MP3 in batches, and concatenates into `compiled/full.mp3` with
`ffmpeg`. Missing character voices fall back to the narrator voice.

Segments are synthesized **grouped by voice**, not in reading order: Chatterbox has to
embed the reference WAV whenever the voice changes (~170ms measured on an RTX A2000,
against ~2.3s to synthesize a short line) and dialogue alternates speakers constantly, so
reading order pays that on nearly every segment. `_voice_batches` groups the
segments by resolved reference WAV (so narrator-fallback speakers join the narrator's
batch) while keeping each segment's 1-based reading-order index, and `tts.synthesize_line`
calls `prepare_conditionals` only when the reference WAV differs from the one already
loaded (tracked in `tts._chatterbox_ref_wav`) — one voice load per voice per chapter
instead of one per segment. Two consequences to preserve when touching this code: the WAV
filename must stay numbered with the original segment index, because `_concatenate_mp3s`
sorts by filename to restore reading order; and `synthesize_line` holds
`tts._synthesize_lock` for the whole line, because which voice is loaded is state on the
one shared model and concurrent compiles would otherwise generate in each other's voices.

Compiles run as queued background jobs (`reader/jobs.py`, one worker, FIFO), so two runs
never share `compiled/`; a second request for the same book/chapter attaches to the
queued, running or just-finished job. A failed join yields `error`, not `done`. `tts._prepare_voice` caches the loaded reference WAV by
(path, mtime), because regenerating a voice overwrites the same path.

`_parse_segments` runs from one `[TAG]` to the next, so a segment may span lines. It
takes a `roster` (`speaker_roster(speakers)` — lowercased names + aliases) and only
treats a bracket as a speaker tag when the name is on it; otherwise editorial brackets
in the prose (`[sic]`, folio marks, stage directions) would be read as speakers, dropping
the bracketed word and misattributing the rest of the sentence. Passing `roster=None`
accepts every bracket, which is only appropriate when no speaker list is available.

### Key modules

| Module | Responsibility |
|---|---|
| `reader/ingestion.py` | Parse PDF/EPUB/txt → text; SHA-256 hash; chapter splitting (`split_text_chapters`, `split_epub_chapters`); cover art (`extract_epub_cover`, `fetch_openlibrary_cover`) |
| `reader/chunker.py` | Split text into ≤3000-token chunks with 200-token overlap context |
| `reader/llm.py` | OpenAI calls (model = `OPENAI_MODEL`, default `gpt-5.4-mini`): `extract_speakers`, `annotate_chunk`, `merge_speakers`, `split_segment`, `generate_delivery_style` |
| `reader/output.py` | Owns everything under `outputs/<hash>/`: read/write `speakers.txt`, `annotated.txt` & `chapters.json` (`load_chapters`/`write_chapters`); `normalize_speaker_names`; `chapter_dir_path`; `update_speaker_attrs` |
| `reader/tts.py` | Voice-sample generation (ElevenLabs → Qwen fallback) and Chatterbox helpers (`get_chatterbox_model`, `synthesize_line`); `slugify_name` |
| `reader/m4b.py` | Builds `outputs/<hash>/audiobook.m4b` (AAC, chapter markers from each chapter's duration) from the compiled chapter MP3s; run as job `("m4b", hash)`; rebuilt only when a chapter MP3 is newer |
| `reader/compile.py` | Line-by-line synthesis and `ffmpeg` MP3 assembly into `compiled/full.mp3` |
| `reader/pipeline.py` | Orchestrates the three passes (`run_pipeline`, `run_book_pipeline`) as SSE generators |
| `reader/sse.py` | `sse()` — formats one SSE `data:` frame; **every** yielded event must go through it |
| `reader/views.py` | Django views; `stream_view` / `compile_stream_view` wrap generators in `StreamingHttpResponse` |
| `reader/apps.py` | `ReaderConfig.ready()` → `release_abandoned_claims()`: frees books left `processing` by a dead process |

### Output directory layout

```
outputs/<sha256>/
  raw.txt          # normalized input text (re-read by stream_view to run/resume the pipeline)
  cover            # cover image (JPEG or PNG), if found
  speakers.txt     # NAME[,alias…] | sex=X | age=Y | nationality=Z | traits=Z
  annotated.txt    # single-doc books: [NARRATOR] … / [NAME | mood=X] "dialogue"
  chapters.json    # multi-chapter books: [{index, title}, …]
  voices/
    narrator.wav
    <slug>.wav     # one per character
  compiled/
    full.mp3       # single-doc compiled audiobook
  chapters/        # multi-chapter books
    01/
      raw.txt
      annotated.txt
      compiled/full.mp3
    02/
      …
```

In `speakers.txt`, any name, alias, or field value containing a delimiter is
backslash-escaped — `\` → `\\`, `|` → `\p`, `,` → `\c`, newline → `\n` — so each speaker
stays on one physical line and survives a write→read round-trip (`reader/output.py`).

Chapter directory names are zero-padded to the book's chapter count (`chapters/01/` for
a 12-chapter book, `chapters/001/` for a 120-chapter one), so sorted order matches
reading order. **Always build these paths with `output.chapter_dir_path`** and read/write
`chapters.json` only through `output.load_chapters` / `output.write_chapters`: the writer
(`process_view`) and the readers (`run_book_pipeline`, `run_compile`,
`_has_incomplete_chapters`, the listen/results views) have to agree on the padding, and a
second copy of the rule silently breaks whichever side is stale.

### Settings

`config/settings.py` uses `python-decouple`. Key custom settings (all from env/`.env`):
- `OPENAI_API_KEY` — used by `reader/llm.py` (required)
- `OPENAI_MODEL` — defaults to `gpt-5.4-mini`
- `ELEVENLABS_API_KEY` — used by `reader/tts.py` (required to load; empty forces Qwen fallback)
- `NARRATION_ENGINE` — `chatterbox` (default) or `voxcpm2`; `synthesize_line` dispatches on it. VoxCPM2 takes the mood tag as a text instruction (`(sad)...`), re-reads the reference WAV on every line, outputs 48 kHz (Chatterbox: 24 kHz) and compiles only the diffusion estimator with `torch.compile` (VoxCPM's `optimize=True` was slower; the first lines of a server run are slow while it warms up)
- `CHATTERBOX_MODEL` — `turbo` (default) or `original`; the narration/cloning model `get_chatterbox_model` loads. Turbo is ~2x faster on the RTX A2000 but ignores `exaggeration`, so mood tags have no effect, and it rejects reference clips of 5s or less (a clear per-line error). `original` honors mood
- `DB_ENGINE` / `DB_NAME` / `DB_USER` / `DB_PASSWORD` / `DB_HOST` / `DB_PORT` — PostgreSQL connection
- `DEBUG` — defaults to **`False`**; set `DEBUG=True` in `.env` for local dev
- `SECRET_KEY` — required when `DEBUG` is `False` (raises `ImproperlyConfigured` if unset); a throwaway dev fallback is used only when `DEBUG=True`
- `ALLOWED_HOSTS` — comma-separated (`Csv`), defaults to `127.0.0.1,localhost`. The app has no login; access control relies on binding to localhost only
- `MAX_UPLOAD_MB` — defaults to `50`; caps upload file and pasted-text size and sets `DATA_UPLOAD_MAX_MEMORY_SIZE`
- `OUTPUTS_DIR` — defaults to `BASE_DIR / "outputs"`

### Testing notes

All OpenAI and TTS calls are mocked in tests — no real API keys or GPU needed. The
`settings` fixture (pytest-django) overrides `OUTPUTS_DIR` to a `tmp_path` in
output/pipeline tests. Because TTS helpers are imported at module level, patch them on
the module that uses them: pipeline tests patch `get_tts_model` and
`generate_voice_sample` on `reader.pipeline`; compile tests patch `get_chatterbox_model`
and `synthesize_line` on `reader.compile`.
