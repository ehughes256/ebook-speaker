import logging
import re
import shutil
import time
from datetime import timedelta
from pathlib import Path

from django.conf import settings
from django.db.models import Q
from django.http import FileResponse, Http404, HttpResponseBadRequest, JsonResponse, StreamingHttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone

from reader.ingestion import (
    compute_hash, normalize_input, split_text_chapters, split_epub_chapters,
    extract_epub_cover, fetch_openlibrary_cover, save_cover,
)
from reader import jobs
from reader.compile import run_compile
from reader.m4b import m4b_path, run_m4b, source_mp3s
from reader.models import ProcessedBook
from reader.output import (
    chapter_dir_path, ensure_output_dir, load_chapters, read_annotated, read_speakers,
    update_speaker_attrs, write_chapters,
)
from reader.pipeline import run_pipeline, run_book_pipeline
from reader.sse import sse
from reader.tts import generate_voice_sample, slugify_name

logger = logging.getLogger(__name__)

# A book is claimed by flipping its status to "processing" so two requests can't run
# the same pipeline. Nothing resets that flag if the process dies mid-run (crash,
# restart, Ctrl-C), so a running pipeline refreshes updated_at at most every
# HEARTBEAT_INTERVAL and a "processing" book whose updated_at is older than
# STALE_PROCESSING_AFTER is treated as abandoned and may be re-claimed. The gap
# between the two is what keeps a live-but-slow pipeline from being stolen.
HEARTBEAT_INTERVAL = timedelta(seconds=30)
STALE_PROCESSING_AFTER = timedelta(minutes=5)

_CONTENT_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_SLUG_RE = re.compile(r"^[a-z0-9_]+$")


def validate_content_hash(content_hash):
    """Reject anything that is not a 64-char lowercase hex SHA-256 (blocks path traversal)."""
    if not _CONTENT_HASH_RE.match(content_hash):
        raise Http404


def validate_slug(slug):
    """Reject anything outside the charset reader.tts.slugify_name produces (blocks path traversal)."""
    if not _SLUG_RE.match(slug):
        raise Http404


def _assert_within_outputs(path):
    """Defense-in-depth: ensure the resolved path stays inside OUTPUTS_DIR."""
    base = Path(settings.OUTPUTS_DIR).resolve()
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(base):
        raise Http404


def book_output_dir(content_hash):
    return Path(settings.OUTPUTS_DIR) / content_hash


def _has_audio(out_dir, chapter_index, total_chapters):
    """True when a multi-chapter book's chapter has a compiled full.mp3."""
    return (chapter_dir_path(out_dir, chapter_index, total_chapters) / "compiled" / "full.mp3").exists()


def _running_jobs():
    """Unfinished jobs as {"title", "kind", "url"} rows, for the upload page's "In progress"."""
    active = jobs.active()
    titles = dict(
        ProcessedBook.objects.filter(content_hash__in={j.key[1] for j in active})
        .values_list("content_hash", "title")
    )
    rows = []
    for job in active:
        kind, content_hash, *rest = job.key
        if content_hash not in titles:
            continue
        if kind == "process":
            url = reverse("reader:progress", args=[content_hash])
        elif rest[0] is None:
            url = reverse("reader:compile", args=[content_hash])
        else:
            url = reverse("reader:compile_chapter", args=[content_hash, rest[0]])
        rows.append({"title": titles[content_hash], "kind": kind, "url": url})
    return rows


def _unfinished_books():
    """Books that are not done and have no live job: failed, never started, or orphaned."""
    running = {job.key[1] for job in jobs.active()}
    books = ProcessedBook.objects.exclude(status="done").order_by("-created_at")
    return [b for b in books if b.content_hash not in running]


def upload_view(request):
    recent_books = ProcessedBook.objects.filter(status="done").order_by("-created_at")[:10]
    return render(request, "reader/upload.html", {
        "recent_books": recent_books,
        "running": _running_jobs(),
        "unfinished": _unfinished_books(),
    })


def cover_view(request, content_hash):
    validate_content_hash(content_hash)
    cover_path = book_output_dir(content_hash) / "cover"
    _assert_within_outputs(cover_path)
    if not cover_path.exists():
        raise Http404
    f = cover_path.open("rb")
    content_type = "image/png" if f.read(4) == b"\x89PNG" else "image/jpeg"
    f.seek(0)
    return FileResponse(f, content_type=content_type)


def listen_list_view(request):
    books = ProcessedBook.objects.filter(status="done").order_by("-created_at")
    available = []
    for book in books:
        out_dir = book_output_dir(book.content_hash)
        chapters_meta = load_chapters(out_dir)
        if chapters_meta is not None:
            n = len(chapters_meta)
            audio_count = sum(1 for i in range(1, n + 1) if _has_audio(out_dir, i, n))
            if audio_count > 0:
                available.append({"book": book, "chapter_count": audio_count, "is_multi": True, "has_cover": (out_dir / "cover").exists()})
        else:
            if (out_dir / "compiled" / "full.mp3").exists():
                available.append({"book": book, "chapter_count": 1, "is_multi": False, "has_cover": (out_dir / "cover").exists()})
    return render(request, "reader/listen_list.html", {"available": available})


def listen_book_view(request, content_hash):
    validate_content_hash(content_hash)
    book = get_object_or_404(ProcessedBook, content_hash=content_hash, status="done")
    out_dir = book_output_dir(content_hash)
    chapters_meta = load_chapters(out_dir)

    if chapters_meta is not None:
        n = len(chapters_meta)
        chapters = []
        for ch in chapters_meta:
            idx = ch["index"]
            if _has_audio(out_dir, idx, n):
                chapters.append({
                    "index": idx,
                    "title": ch["title"],
                    "audio_url": reverse("reader:full_audio_chapter", args=[content_hash, idx]),
                })
    else:
        if not (out_dir / "compiled" / "full.mp3").exists():
            raise Http404
        chapters = [{
            "index": 1,
            "title": book.title,
            "audio_url": reverse("reader:full_audio", args=[content_hash]),
        }]

    if not chapters:
        raise Http404

    has_cover = (out_dir / "cover").exists()
    return render(request, "reader/listen_book.html", {"book": book, "chapters": chapters, "has_cover": has_cover})


def process_view(request):
    if request.method != "POST":
        return HttpResponseBadRequest("POST required")

    input_text = request.POST.get("input_text", "").strip()
    input_file = request.FILES.get("input_file")

    if not input_text and not input_file:
        return HttpResponseBadRequest("Provide text or a file")

    if input_text and input_file:
        return HttpResponseBadRequest("Provide text or a file, not both")

    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if input_file and input_file.size > max_bytes:
        return HttpResponseBadRequest(f"File too large (max {settings.MAX_UPLOAD_MB} MB)")
    if input_text and len(input_text) > max_bytes:
        return HttpResponseBadRequest(f"Text too large (max {settings.MAX_UPLOAD_MB} MB)")

    try:
        if input_file:
            file_bytes = input_file.read()
            text, title = normalize_input(file_bytes=file_bytes, filename=input_file.name, text=None)
            ext = Path(input_file.name).suffix.lower()
            chapters = split_epub_chapters(file_bytes) if ext == ".epub" else split_text_chapters(text)
        else:
            text, title = normalize_input(file_bytes=None, filename=None, text=input_text)
            chapters = split_text_chapters(text)
    except ValueError as exc:
        return HttpResponseBadRequest(str(exc))

    # An image-only PDF extracts to nothing; every such file would hash alike and share
    # one empty book.
    if not text.strip():
        return HttpResponseBadRequest("No readable text found (is this a scanned PDF?)")

    content_hash = compute_hash(text)
    book, _ = ProcessedBook.objects.get_or_create(
        content_hash=content_hash,
        defaults={
            "title": title,
            "status": "pending",
            "output_path": f"outputs/{content_hash}/",
        },
    )

    out_dir = ensure_output_dir(content_hash)
    # Keyed on the file, not on the row being new: a request that died between creating
    # the row and writing raw.txt would otherwise leave the book permanently empty.
    if not (out_dir / "raw.txt").exists():
        (out_dir / "raw.txt").write_text(text, encoding="utf-8")
        cover_bytes = None
        if input_file and Path(input_file.name).suffix.lower() == ".epub":
            cover_bytes = extract_epub_cover(file_bytes)
        # Only uploaded files have a real title to search by; for pasted text the "title"
        # is its first line, which must not be sent to a third party.
        if not cover_bytes and input_file:
            cover_bytes = fetch_openlibrary_cover(title)
        if cover_bytes:
            save_cover(out_dir, cover_bytes)

    already_chaptered = load_chapters(out_dir) is not None
    if chapters is not None and len(chapters) > 1 and not already_chaptered and book.status != "done":
        total = len(chapters)
        write_chapters(out_dir, [{"index": i, "title": c["title"]} for i, c in enumerate(chapters, start=1)])
        # Pre-write chapter raw.txt files so stream_view can read them without the chapter texts
        for i, c in enumerate(chapters, start=1):
            chapter_dir = chapter_dir_path(out_dir, i, total)
            chapter_dir.mkdir(parents=True, exist_ok=True)
            raw_path = chapter_dir / "raw.txt"
            if not raw_path.exists():
                raw_path.write_text(c["text"], encoding="utf-8")

    if book.status == "done":
        if _has_incomplete_chapters(out_dir):
            book.status = "pending"
            book.save(update_fields=["status", "updated_at"])
        else:
            return redirect("reader:results", content_hash=content_hash)

    return redirect("reader:progress", content_hash=content_hash)


def _has_incomplete_chapters(out_dir: Path) -> bool:
    """Return True if a chapter book is missing any annotated.txt files."""
    chapters_meta = load_chapters(out_dir)
    if chapters_meta is None:
        return not (out_dir / "annotated.txt").exists()
    n = len(chapters_meta)
    return any(
        not (chapter_dir_path(out_dir, i, n) / "annotated.txt").exists()
        for i in range(1, n + 1)
    )


def progress_view(request, content_hash):
    validate_content_hash(content_hash)
    book = get_object_or_404(ProcessedBook, content_hash=content_hash)
    return render(request, "reader/progress.html", {"book": book})


def _event_stream_response(generator):
    """Wrap an SSE generator in a StreamingHttpResponse with buffering disabled."""
    resp = StreamingHttpResponse(generator, content_type="text/event-stream")
    resp["Cache-Control"] = "no-cache"
    resp["X-Accel-Buffering"] = "no"
    return resp


def _claim_for_processing(content_hash):
    """Claim a book for the pipeline. Returns the number of rows claimed (0 or 1).

    Claimable when pending, failed, or stale-processing (see STALE_PROCESSING_AFTER).
    updated_at is set explicitly because QuerySet.update() bypasses auto_now, and the
    staleness check depends on it advancing.
    """
    now = timezone.now()
    return ProcessedBook.objects.filter(
        Q(content_hash=content_hash)
        & (
            Q(status__in=["pending", "failed"])
            | Q(status="processing", updated_at__lt=now - STALE_PROCESSING_AFTER)
        )
    ).update(status="processing", updated_at=now)


def _process_events(content_hash, pipeline_gen):
    """Yield the pipeline's events while keeping the book's claim alive, and record the
    final status. Runs on a job thread, so a closed browser tab cannot interrupt it."""
    success = True
    error_message = ""
    finished = False
    last_heartbeat = time.monotonic()
    try:
        for event in pipeline_gen:
            yield event
            if event.startswith("data: error"):
                success = False
                error_message = event[len("data: error"):].strip()
            # Signal liveness so this claim is not mistaken for an abandoned one.
            if time.monotonic() - last_heartbeat >= HEARTBEAT_INTERVAL.total_seconds():
                ProcessedBook.objects.filter(content_hash=content_hash).update(
                    updated_at=timezone.now()
                )
                last_heartbeat = time.monotonic()
        finished = True
    except Exception as exc:
        finished = True
        success = False
        error_message = str(exc)
        logger.exception("pipeline raised for %s", content_hash)
        yield sse(f"error {exc}")
    finally:
        # Reached without `finished` only if the generator is closed from outside.
        if not finished:
            success = False
            error_message = "Interrupted before the run finished."
        update_fields = {"status": "done" if success else "failed", "updated_at": timezone.now()}
        if not success:
            # error_message is a TextField; guard against absurdly long values.
            update_fields["error_message"] = error_message[:5000]
        ProcessedBook.objects.filter(content_hash=content_hash).update(**update_fields)


def stream_view(request, content_hash):
    validate_content_hash(content_hash)
    logger.debug("stream_view called for %s", content_hash)

    book = get_object_or_404(ProcessedBook, content_hash=content_hash)
    logger.debug("stream_view book status=%s for %s", book.status, content_hash)

    if book.status == "done":
        def _done():
            yield sse("done")
        return _event_stream_response(_done())

    # A finished job is ignored: the book's status is the truth, and following a stale
    # failed run would block a retry.
    running = jobs.get(("process", content_hash))
    if running is not None and not running.finished:
        return _event_stream_response(jobs.follow(running))

    out_dir = book_output_dir(content_hash)
    raw_path = out_dir / "raw.txt"
    chapters_meta = load_chapters(out_dir)
    if chapters_meta is None and not raw_path.exists():
        def _missing():
            yield sse("error Book text is missing; upload it again.")
        return _event_stream_response(_missing())

    # Atomically claim the book so two concurrent requests can't both run the pipeline.
    # A "processing" book that has stopped heartbeating is abandoned, so re-claim it
    # rather than leaving the user permanently locked out of their own book.
    if _claim_for_processing(content_hash) == 0:
        logger.debug("stream_view could not claim %s (already processing)", content_hash)
        # Lost a race with a request that has just started the job: join it.
        running = jobs.get(("process", content_hash))
        if running is not None and not running.finished:
            return _event_stream_response(jobs.follow(running))

        def _busy():
            yield sse("error Another process is already handling this book.")
        return _event_stream_response(_busy())
    logger.debug("stream_view status saved for %s", content_hash)

    if chapters_meta is not None:
        logger.debug("stream_view routing to run_book_pipeline, %d chapters for %s", len(chapters_meta), content_hash)
        pipeline_gen = run_book_pipeline(content_hash, chapters_meta, book.title)
    else:
        logger.debug("stream_view routing to run_pipeline for %s", content_hash)
        pipeline_gen = run_pipeline(content_hash, raw_path.read_text(encoding="utf-8"), book.title)

    job = jobs.start(("process", content_hash), lambda: _process_events(content_hash, pipeline_gen))
    return _event_stream_response(jobs.follow(job))


def delete_view(request, content_hash):
    if request.method != "POST":
        return HttpResponseBadRequest("POST required")
    validate_content_hash(content_hash)
    if jobs.is_active_for(content_hash):
        # A running thread would keep writing into a deleted directory.
        return HttpResponseBadRequest("A job is running for this book.")
    book = get_object_or_404(ProcessedBook, content_hash=content_hash)
    book.delete()
    out_dir = book_output_dir(content_hash)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    return redirect("reader:upload")


def update_speaker_view(request, content_hash, slug):
    if request.method != "POST":
        return HttpResponseBadRequest("POST required")
    validate_content_hash(content_hash)
    validate_slug(slug)
    get_object_or_404(ProcessedBook, content_hash=content_hash, status="done")
    out_dir = book_output_dir(content_hash)
    sex = request.POST.get("sex", "").strip()
    age = request.POST.get("age", "").strip()
    nationality = request.POST.get("nationality", "").strip()
    traits = request.POST.get("traits", "").strip()
    aliases_raw = request.POST.get("aliases", "").strip()
    aliases = [a.strip() for a in aliases_raw.split(",") if a.strip()] if aliases_raw else []
    if not update_speaker_attrs(out_dir, slug, sex, age, nationality, traits, aliases=aliases):
        raise Http404
    return JsonResponse({"ok": True})


def full_audio_view(request, content_hash, chapter=None):
    validate_content_hash(content_hash)
    get_object_or_404(ProcessedBook, content_hash=content_hash, status="done")
    out_dir = book_output_dir(content_hash)
    if chapter is not None:
        chapters_meta = load_chapters(out_dir)
        if chapters_meta is None:
            raise Http404
        mp3_path = chapter_dir_path(out_dir, chapter, len(chapters_meta)) / "compiled" / "full.mp3"
    else:
        mp3_path = out_dir / "compiled" / "full.mp3"
    _assert_within_outputs(mp3_path)
    if not mp3_path.exists():
        raise Http404
    return FileResponse(mp3_path.open("rb"), content_type="audio/mpeg")


def chapter_content_view(request, content_hash, chapter):
    validate_content_hash(content_hash)
    get_object_or_404(ProcessedBook, content_hash=content_hash, status="done")
    out_dir = book_output_dir(content_hash)
    chapters_meta = load_chapters(out_dir)
    if chapters_meta is None:
        raise Http404
    if chapter < 1 or chapter > len(chapters_meta):
        raise Http404
    chapter_dir = chapter_dir_path(out_dir, chapter, len(chapters_meta))
    annotated_path = chapter_dir / "annotated.txt"
    annotated_lines = read_annotated(chapter_dir) if annotated_path.exists() else []
    has_full_audio = (chapter_dir / "compiled" / "full.mp3").exists()
    return JsonResponse({"lines": annotated_lines, "has_full_audio": has_full_audio})


def compile_all_view(request, content_hash):
    validate_content_hash(content_hash)
    book = get_object_or_404(ProcessedBook, content_hash=content_hash, status="done")
    out_dir = book_output_dir(content_hash)
    chapters_meta = load_chapters(out_dir)

    if chapters_meta is not None:
        n = len(chapters_meta)
        missing = []
        for ch in chapters_meta:
            idx = ch["index"]
            if not _has_audio(out_dir, idx, n):
                missing.append({
                    "index": idx,
                    "title": ch["title"],
                    "stream_url": reverse("reader:compile_stream_chapter", args=[content_hash, idx]),
                })
    else:
        if not (out_dir / "compiled" / "full.mp3").exists():
            missing = [{"index": None, "title": book.title,
                        "stream_url": reverse("reader:compile_stream", args=[content_hash])}]
        else:
            missing = []

    # Queue them all now, in order, so the work doesn't depend on this page staying open;
    # the page's script then just attaches to each chapter's stream in turn.
    for item in missing:
        _start_compile_job(content_hash, item["index"])

    return render(request, "reader/compile_all.html", {
        "book": book,
        "missing": missing,
    })


def compile_view(request, content_hash, chapter=None):
    validate_content_hash(content_hash)
    book = get_object_or_404(ProcessedBook, content_hash=content_hash, status="done")
    chapter_title = None
    if chapter is not None:
        chapters_meta = load_chapters(book_output_dir(content_hash))
        if chapters_meta is None:
            raise Http404
        # .get: the title is cosmetic, so a metadata entry missing "index" should not
        # take down the page.
        match = next((c for c in chapters_meta if c.get("index") == chapter), None)
        chapter_title = match.get("title") if match else None
    return render(request, "reader/compile.html", {"book": book, "chapter": chapter, "chapter_title": chapter_title})


def _start_compile_job(content_hash, chapter):
    """Queue a compile, or attach to the one already queued, running or just finished."""
    return jobs.start(
        ("compile", content_hash, chapter),
        lambda: run_compile(content_hash, chapter=chapter),
        queued=True,
        reuse_finished=True,
    )


def compile_stream_view(request, content_hash, chapter=None):
    validate_content_hash(content_hash)
    get_object_or_404(ProcessedBook, content_hash=content_hash, status="done")
    return _event_stream_response(jobs.follow(_start_compile_job(content_hash, chapter)))


def m4b_view(request, content_hash):
    validate_content_hash(content_hash)
    book = get_object_or_404(ProcessedBook, content_hash=content_hash, status="done")
    missing = [t for t, p in source_mp3s(book_output_dir(content_hash), book.title) if p is None]
    return render(request, "reader/m4b.html", {"book": book, "missing": missing})


def m4b_stream_view(request, content_hash):
    validate_content_hash(content_hash)
    book = get_object_or_404(ProcessedBook, content_hash=content_hash, status="done")
    job = jobs.start(
        ("m4b", content_hash), lambda: run_m4b(content_hash, book.title), reuse_finished=True
    )
    return _event_stream_response(jobs.follow(job))


def m4b_download_view(request, content_hash):
    validate_content_hash(content_hash)
    book = get_object_or_404(ProcessedBook, content_hash=content_hash, status="done")
    path = m4b_path(book_output_dir(content_hash))
    _assert_within_outputs(path)
    if not path.exists():
        raise Http404
    filename = re.sub(r"[\\/]", "-", book.title) + ".m4b"
    return FileResponse(path.open("rb"), as_attachment=True, filename=filename, content_type="audio/mp4")


def voice_view(request, content_hash, slug):
    validate_content_hash(content_hash)
    validate_slug(slug)
    out_dir = book_output_dir(content_hash)
    wav_path = out_dir / "voices" / f"{slug}.wav"
    _assert_within_outputs(wav_path)
    if not wav_path.exists():
        raise Http404
    return FileResponse(wav_path.open("rb"), content_type="audio/wav")


def regenerate_voice_view(request, content_hash, slug):
    if request.method != "POST":
        return HttpResponseBadRequest("POST required")
    validate_content_hash(content_hash)
    validate_slug(slug)
    out_dir = book_output_dir(content_hash)
    speakers = read_speakers(out_dir)
    speaker = next((s for s in speakers if slugify_name(s["name"]) == slug), None)
    if speaker is None:
        raise Http404
    try:
        voices_dir = out_dir / "voices"
        voices_dir.mkdir(exist_ok=True)
        generate_voice_sample(speaker, voices_dir)
    except Exception as exc:
        return JsonResponse({"error": str(exc)}, status=500)
    return JsonResponse({"ok": True})


def results_view(request, content_hash):
    validate_content_hash(content_hash)
    book = get_object_or_404(ProcessedBook, content_hash=content_hash, status="done")
    out_dir = book_output_dir(content_hash)
    speakers = read_speakers(out_dir)
    for speaker in speakers:
        slug = slugify_name(speaker["name"])
        speaker["slug"] = slug
        speaker["has_voice"] = (out_dir / "voices" / f"{slug}.wav").exists()

    chapters_meta = load_chapters(out_dir)
    if chapters_meta is not None:
        n = len(chapters_meta)
        first_chapter_dir = chapter_dir_path(out_dir, 1, n)
        annotated_path = first_chapter_dir / "annotated.txt"
        annotated_lines = read_annotated(first_chapter_dir) if annotated_path.exists() else []
        has_full_audio = (first_chapter_dir / "compiled" / "full.mp3").exists()
        has_missing_audio = any(not _has_audio(out_dir, c["index"], n) for c in chapters_meta)
        chapters_data = [{"index": c["index"], "title": c["title"]} for c in chapters_meta]
        current_chapter = 1
    else:
        chapters_data = None
        current_chapter = None
        annotated_lines = read_annotated(out_dir)
        has_full_audio = (out_dir / "compiled" / "full.mp3").exists()
        has_missing_audio = not has_full_audio

    return render(request, "reader/results.html", {
        "book": book,
        "speakers": speakers,
        "annotated_lines": annotated_lines,
        "has_full_audio": has_full_audio,
        "has_missing_audio": has_missing_audio,
        "chapters": chapters_data,
        "current_chapter": current_chapter,
    })
