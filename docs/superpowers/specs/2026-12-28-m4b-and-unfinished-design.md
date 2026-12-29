# M4B download and unfinished-books list — design

Status: approved in conversation (2026-12-28).

## Intent
1. Let the user download a finished book as one audiobook file with chapter markers
   (M4B), which audiobook apps expect. 2. Show failed/pending books on the upload page so
   they can be resumed or deleted instead of being invisible.

## Goals
- One-click M4B for any book whose chapters are all compiled; chapters appear as markers.
- Failed or never-started books are listed with their error and a Resume link.

## Non-goals
Cover art embedding, per-chapter downloads, percentage progress, other formats.

## Approaches (M4B)
A. Per-file MP3 download (smallest). B. A + one stitched MP3 (no markers). C. M4B with
chapter markers (re-encode to AAC). **C chosen** by the user.

## Design
- `reader/m4b.py`:
  - `chapter_metadata(title, chapters) -> str`: ffmetadata text; `chapters` is a list of
    `(chapter_title, duration_seconds)`; chapter n starts where n-1 ends (milliseconds,
    `TIMEBASE=1/1000`); `=`, `;`, `#`, `\` and newlines in titles are backslash-escaped.
  - `run_m4b(content_hash)`: SSE generator, run as job `("m4b", hash)`. Collects each
    chapter's `compiled/full.mp3` (single-document books: the one file, titled with the
    book title); errors if any is missing. If `audiobook.m4b` exists and is newer than
    every source MP3, yields `done` immediately. Otherwise reads durations with `ffprobe`,
    writes the metadata, and runs one `ffmpeg` (concat demuxer + metadata input, `-c:a aac
    -b:a 64k -f ipod`) to a temp file then renames it to `outputs/<hash>/audiobook.m4b`.
    Events: `m4b_building`, then `done` or `error ...`. Subprocess timeouts apply.
- Views/URLs: `GET /m4b/<hash>/` (page; lists missing chapters with a link to compile-all
  if any), `GET /m4b/<hash>/stream/` (starts/attaches the job, `reuse_finished=True`),
  `GET /m4b/<hash>/download/` (attachment `<Book Title>.m4b`, 404 if not built).
- Listen page: "Download audiobook (M4B)" button to the page.
- Unfinished list: `upload_view` context `unfinished` = books with status `failed` or
  `pending` (or `processing` with no running job) and no unfinished job, newest first;
  rows show title, `error_message`, Resume (progress page) and Delete.

## Constraints
No new dependencies or migration. Events go through `reader.sse.sse`. Delete of a book
stays refused while a job runs (the m4b job counts).

## Left to the builder
Page styling; temp-file naming; exact ffprobe invocation.
