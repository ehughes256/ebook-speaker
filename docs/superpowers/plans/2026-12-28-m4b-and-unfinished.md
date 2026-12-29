# M4B and Unfinished Books Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox syntax.

**Goal:** M4B download with chapter markers, and an "Unfinished" list on the upload page.
**Architecture:** `reader/m4b.py` (ffmpeg build as an SSE generator) run through `reader/jobs.py`; thin views/templates.
**Tech Stack:** Django, ffmpeg/ffprobe, pytest.
**Spec:** `docs/superpowers/specs/2026-12-28-m4b-and-unfinished-design.md`

## Global Constraints
- Branch `m4b-and-unfinished`; no new dependencies or migrations; suite stays green (266 at start).
- Events via `reader.sse.sse`; use `output.load_chapters` / `chapter_dir_path` for paths.

## Review Focus
- Chapter titles containing `=`, `;`, `#`, `\`, newline must not corrupt the metadata (Task 1).
- A missing chapter MP3 must give `error`, never a partial M4B (Task 1).
- A stale `audiobook.m4b` (older than a chapter MP3) must be rebuilt (Task 1).
- Download of an unbuilt book is 404 (Task 2).
- A book with a running job never appears under "Unfinished" (Task 3).

### Task 1: `reader/m4b.py`
**Files:** Create `reader/m4b.py`, `tests/test_m4b.py`.
**Interfaces:** Produces `chapter_metadata(title: str, chapters: list[tuple[str, float]]) -> str`, `run_m4b(content_hash: str, title: str)` (SSE generator; the title names single-document books), constant `M4B_NAME = "audiobook.m4b"`, `m4b_path(out_dir: Path) -> Path`, `source_mp3s(out_dir) -> list[tuple[str, Path | None]]` (title, path or None if missing).
- [ ] Write failing tests: `test_chapter_metadata_offsets` (durations 1.5s, 2s → `START=0 END=1500`, `START=1500 END=3500`), `test_chapter_metadata_escapes_special_characters` (title `a=b;c#d\e` and a newline), `test_run_m4b_errors_when_a_chapter_mp3_is_missing` (no `ffmpeg` call, `error` event, no file), `test_run_m4b_skips_rebuild_when_up_to_date` (existing m4b newer than sources → `done`, subprocess not called), `test_run_m4b_rebuilds_when_a_chapter_is_newer`, and `test_run_m4b_builds_real_m4b_with_chapter_markers` (skip without ffmpeg; make two 1s silent MP3s with `ffmpeg -f lavfi -i anullsrc`, run, then `ffprobe -show_chapters -of json` shows 2 chapters with the right titles).
- [ ] Run them; expected FAIL (module missing).
- [ ] Implement per the spec: durations via `ffprobe -v error -show_entries format=duration -of csv=p=0`; build with the concat list (`reader.compile._concat_list_entry`), `-map_metadata 1 -map 0:a -c:a aac -b:a 64k -f ipod`, write to `audiobook.m4b.tmp` then `os.replace`; `timeout=` on every subprocess call; errors become `error ...` events.
- [ ] Run `python -m pytest -q`; expected PASS. Commit.

### Task 2: Views, URLs, templates
**Files:** Modify `reader/views.py`, `reader/urls.py`, `reader/templates/reader/listen_book.html`; create `reader/templates/reader/m4b.html`; tests in `tests/test_views.py`.
**Interfaces:** Consumes Task 1. Produces URL names `m4b`, `m4b_stream`, `m4b_download`.
- [ ] Failing tests: `test_m4b_page_lists_missing_chapters`, `test_m4b_stream_runs_job` (patch `reader.views.run_m4b`), `test_m4b_download_serves_attachment_named_after_book`, `test_m4b_download_404_when_not_built`, `test_listen_page_links_to_m4b`.
- [ ] Run; expected FAIL.
- [ ] Implement views (book must be `done`; stream via `jobs.start(("m4b", hash), ..., reuse_finished=True)`), page with an `EventSource` (copy the compile page's structure; on `done` show the download link; `m4b_building` shows "Building audiobook…"), and the listen-page button.
- [ ] Run the suite; expected PASS. Commit.

### Task 3: Unfinished books
**Files:** Modify `reader/views.py` (`upload_view`), `reader/templates/reader/upload.html`; tests in `tests/test_views.py`.
**Interfaces:** Produces `upload_view` context `unfinished` (list of `ProcessedBook`).
- [ ] Failing tests: `test_upload_page_lists_failed_and_pending_books_with_error`, `test_running_book_is_not_listed_as_unfinished`, `test_done_books_are_not_listed_as_unfinished`.
- [ ] Run; expected FAIL.
- [ ] Implement: status in (`failed`, `pending`, `processing`) minus books with an active job (`jobs.is_active_for`); template section with error, Resume link, Delete form.
- [ ] Run the suite; expected PASS. Commit.

### Task 4: Docs
- [ ] Update CLAUDE.md (new module row + route notes) and README (M4B download). Run the suite. Commit.
