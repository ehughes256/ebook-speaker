import logging

from reader.chunker import chunk_text
from reader.llm import extract_speakers, merge_speakers, annotate_chunk
from reader.output import (
    chapter_dir_path, default_narrator, ensure_output_dir, normalize_speaker_names, read_speakers,
    write_annotated, write_speakers,
)
from reader.sse import sse
from reader.tts import generate_voice_sample, slugify_name

logger = logging.getLogger(__name__)


def _generate_voices(narrator_entry, speakers, voices_dir):
    """Yield SSE strings for Pass 3: build the skip-list, load the TTS model, and
    generate a voice per speaker that lacks a WAV. Identical in both pipelines."""
    speakers_for_tts = []
    if not (voices_dir / "narrator.wav").exists():
        speakers_for_tts.append(narrator_entry)
    for speaker in speakers:
        slug = slugify_name(speaker["name"])
        if not (voices_dir / f"{slug}.wav").exists():
            speakers_for_tts.append(speaker)

    if speakers_for_tts:
        try:
            yield sse("voices_start")
            total_voices = len(speakers_for_tts)
            for i, speaker in enumerate(speakers_for_tts, start=1):
                try:
                    logger.info("Generating voice for %s", speaker["name"])
                    generate_voice_sample(speaker, voices_dir)
                except Exception as exc:
                    logger.exception("Failed to generate voice for %s", speaker["name"])
                    yield sse(f"voice_warning Failed voice for {speaker['name']}: {exc}")
                yield sse(f"voice_progress {i} {total_voices}")
        except Exception as exc:
            logger.exception("Voice generation unavailable")
            yield sse(f"voice_warning Voice generation unavailable: {exc}")
    else:
        logger.info("All voices already exist, skipping Pass 3")


def run_pipeline(content_hash: str, text: str, title: str):
    """Generator that runs the three-pass pipeline and yields SSE event strings."""
    try:
        yield sse("parsing")

        out_dir = ensure_output_dir(content_hash)
        voices_dir = out_dir / "voices"
        voices_dir.mkdir(exist_ok=True)

        annotated_path = out_dir / "annotated.txt"
        speakers_path = out_dir / "speakers.txt"

        if annotated_path.exists() and speakers_path.exists():
            # Resume: skip Pass 1 + 2, reload speakers from existing file
            logger.info("Skipping annotation for %s — already exists", content_hash)
            all_existing = read_speakers(out_dir)
            merged_speakers = [s for s in all_existing if s["name"] != "NARRATOR"]
            narrator_entry = next(
                (s for s in all_existing if s["name"] == "NARRATOR"),
                default_narrator(),
            )
            yield sse("chunk_progress 1 1")
        else:
            narrator_entry = default_narrator()
            chunks = chunk_text(text)
            total = len(chunks)

            # Pass 1: extract speakers from each chunk
            per_chunk_speakers = []
            for ci, chunk in enumerate(chunks, start=1):
                try:
                    speakers = extract_speakers(chunk)
                except Exception:
                    logger.exception("extract_speakers failed for a chunk — treating as no speakers")
                    speakers = []
                per_chunk_speakers.append(speakers)
                # Pass 1 can run for minutes; events are what refresh the claim heartbeat.
                yield sse(f"extract_progress {ci} {total}")
            merged_speakers = merge_speakers(per_chunk_speakers)
            for s in merged_speakers:
                s.setdefault("aliases", [])
                s.setdefault("nationality", "")

            # Pass 2: annotate each chunk
            annotated_chunks = []
            for i, chunk in enumerate(chunks, start=1):
                try:
                    annotated = annotate_chunk(chunk, merged_speakers, chunk_index=i)
                except Exception as exc:
                    logger.exception("annotate_chunk failed for chunk %d — falling back to raw narration", i)
                    yield sse(f"warning Annotation failed for chunk {i}: {exc}")
                    annotated = f"[NARRATOR] {chunk['content']}"
                annotated_chunks.append(annotated)
                yield sse(f"chunk_progress {i} {total}")

            annotated_chunks = normalize_speaker_names(annotated_chunks, merged_speakers)
            write_speakers(merged_speakers, out_dir)
            write_annotated(annotated_chunks, out_dir)

        # Pass 3: generate voices, skipping any that already exist
        yield from _generate_voices(narrator_entry, merged_speakers, voices_dir)

        yield sse("done")

    except Exception as exc:
        yield sse(f"error {exc}")


def run_book_pipeline(content_hash: str, chapters: list[dict], title: str):
    """Generator that processes a multi-chapter book and yields SSE event strings."""
    try:
        logger.info("run_book_pipeline starting for %s (%d chapters)", content_hash, len(chapters))
        out_dir = ensure_output_dir(content_hash)
        voices_dir = out_dir / "voices"
        voices_dir.mkdir(exist_ok=True)
        total_chapters = len(chapters)

        # Load existing speakers (preserving any custom NARRATOR attributes)
        logger.info("run_book_pipeline loading existing speakers for %s", content_hash)
        if (out_dir / "speakers.txt").exists():
            all_existing = read_speakers(out_dir)
            narrator_entry = next(
                (s for s in all_existing if s["name"] == "NARRATOR"),
                default_narrator(),
            )
            known_speakers = [s for s in all_existing if s["name"] != "NARRATOR"]
        else:
            narrator_entry = default_narrator()
            known_speakers = []

        for i, chapter in enumerate(chapters, start=1):
            chapter_title = chapter["title"]
            chapter_dir = chapter_dir_path(out_dir, i, total_chapters)
            chapter_dir.mkdir(parents=True, exist_ok=True)

            logger.info("run_book_pipeline chapter %d/%d starting: %r", i, total_chapters, chapter_title)
            # Read chapter text from its raw.txt (written by process_view at upload time)
            raw_path = chapter_dir / "raw.txt"
            if not raw_path.exists():
                # Fallback: chapter dict may still contain text (old format)
                chapter_text = chapter.get("text", "")
                if chapter_text:
                    raw_path.write_text(chapter_text, encoding="utf-8")
                else:
                    logger.error("Chapter %d has no raw.txt and no text in dict — skipping", i)
                    continue
            else:
                chapter_text = raw_path.read_text(encoding="utf-8")

            yield sse(f"chapter_start {i} {total_chapters} {chapter_title}")

            logger.info("run_book_pipeline chapter %d text loaded: %d chars", i, len(chapter_text))
            annotated_path = chapter_dir / "annotated.txt"
            if annotated_path.exists():
                # Resume: skip Pass 1 + 2 for this chapter, reload cumulative speakers
                logger.info("Skipping annotation for chapter %d — already exists", i)
                if (out_dir / "speakers.txt").exists():
                    current = read_speakers(out_dir)
                    narrator_entry = next(
                        (s for s in current if s["name"] == "NARRATOR"), narrator_entry
                    )
                    known_speakers = [s for s in current if s["name"] != "NARRATOR"]
                yield sse("chunk_progress 1 1")
            else:
                # Pass 1: extract speakers, merge into cumulative list
                logger.info("run_book_pipeline chapter %d Pass 1: chunking text", i)
                chunks = chunk_text(chapter_text)
                chapter_total = len(chunks)
                logger.info("run_book_pipeline chapter %d Pass 1: %d chunks, calling LLM", i, chapter_total)
                per_chunk_speakers = []
                for ci, chunk in enumerate(chunks, start=1):
                    logger.info("run_book_pipeline chapter %d Pass 1: extract_speakers chunk %d/%d", i, ci, chapter_total)
                    try:
                        speakers = extract_speakers(chunk, known_speakers=known_speakers)
                    except Exception:
                        logger.exception("run_book_pipeline chapter %d Pass 1: extract_speakers chunk %d/%d failed — treating as no speakers", i, ci, chapter_total)
                        speakers = []
                    logger.info("run_book_pipeline chapter %d Pass 1: chunk %d/%d done, found %d speakers", i, ci, chapter_total, len(speakers))
                    per_chunk_speakers.append(speakers)
                    yield sse(f"extract_progress {ci} {chapter_total}")

                merged_chapter = merge_speakers(per_chunk_speakers)
                known_names_lower = {s["name"].lower() for s in known_speakers}
                for s in known_speakers:
                    for alias in s.get("aliases", []):
                        known_names_lower.add(alias.lower())
                # A candidate is new only if NEITHER its name NOR any of its own
                # aliases intersect the known names/aliases — otherwise it's an
                # alias-only re-introduction of an existing speaker.
                truly_new = []
                for s in merged_chapter:
                    candidate_keys = {s["name"].lower()} | {a.lower() for a in s.get("aliases", [])}
                    if candidate_keys & known_names_lower:
                        continue
                    truly_new.append(s)
                known_speakers = known_speakers + truly_new
                for s in known_speakers:
                    s.setdefault("aliases", [])
                    s.setdefault("nationality", "")
                write_speakers([narrator_entry] + known_speakers, out_dir)

                # Pass 2: annotate chapter with full cumulative speaker list
                annotated_chunks = []
                for j, chunk in enumerate(chunks, start=1):
                    try:
                        annotated = annotate_chunk(chunk, known_speakers, chunk_index=j)
                    except Exception as exc:
                        logger.exception("run_book_pipeline chapter %d Pass 2: annotate_chunk %d/%d failed — falling back to raw narration", i, j, chapter_total)
                        yield sse(f"warning Annotation failed for chapter {i} chunk {j}: {exc}")
                        annotated = f"[NARRATOR] {chunk['content']}"
                    annotated_chunks.append(annotated)
                    yield sse(f"chunk_progress {j} {chapter_total}")

                annotated_chunks = normalize_speaker_names(annotated_chunks, known_speakers)
                write_annotated(annotated_chunks, chapter_dir)
                if annotated_path.exists():
                    raw_bytes = len(chapter_text.encode())
                    ann_bytes = annotated_path.stat().st_size
                    if ann_bytes < raw_bytes:
                        logger.warning(
                            "Chapter %d annotated.txt (%d bytes) is smaller than raw.txt (%d bytes) "
                            "— annotation may be incomplete",
                            i, ann_bytes, raw_bytes,
                        )

            # Pass 3: generate voices only for speakers without an existing WAV
            yield from _generate_voices(narrator_entry, known_speakers, voices_dir)

            yield sse(f"chapter_done {i} {total_chapters}")

        yield sse("done")

    except Exception as exc:
        logger.exception("Book pipeline failed")
        yield sse(f"error {exc}")
