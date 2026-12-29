import logging
import re
import shutil
import subprocess
import threading
from pathlib import Path

from django.conf import settings

from reader.llm import split_segment
from reader.output import chapter_dir_path, load_chapters, read_speakers
from reader.sse import sse
from reader.tts import get_chatterbox_model, slugify_name, synthesize_line

_MOOD_EXAGGERATION = {
    "whisper": 0.2,
    "quiet": 0.3,
    "sad": 0.3,
    "melancholy": 0.3,
    "calm": 0.4,
    "formal": 0.4,
    "neutral": 0.5,
    "curious": 0.55,
    "amused": 0.6,
    "happy": 0.65,
    "surprised": 0.65,
    "excited": 0.75,
    "urgent": 0.7,
    "angry": 0.75,
    "passionate": 0.75,
    "nervous": 0.6,
    "fearful": 0.65,
    "afraid": 0.65,
    "anxious": 0.6,
    "sarcastic": 0.6,
    "mocking": 0.6,
    "commanding": 0.7,
    "authoritative": 0.7,
    "stern": 0.6,
    "tense": 0.65,
    "cold": 0.3,
    "warm": 0.55,
    "serious": 0.45,
    "playful": 0.65,
    "confident": 0.6,
    "hesitant": 0.4,
    "gentle": 0.4,
    "cheerful": 0.65,
    "somber": 0.3,
    "desperate": 0.75,
    "relieved": 0.5,
    "suspicious": 0.55,
    "tender": 0.4,
    "frustrated": 0.7,
    "disgusted": 0.6,
    "hopeful": 0.55,
}

logger = logging.getLogger(__name__)

CONVERT_BATCH_SIZE = 10

# Matches a candidate [TAG] in annotated.txt. Tags never span lines, so excluding
# newlines stops an unclosed "[" from swallowing text up to a "]" lines later.
# Whether a candidate is really a speaker tag is decided by _is_speaker_tag.
_TAG_RE = re.compile(r"\[([^\]\n]+)\]")

# Matches double-quoted dialogue — handles ASCII (") and typographic ("...") quotes.
_OPEN_QUOTE = r'["\u201c]'
_CLOSE_QUOTE = r'["\u201d]'
_DIALOGUE_QUOTE_RE = re.compile(_OPEN_QUOTE + r'[^"\u201c\u201d]*' + _CLOSE_QUOTE)


def _has_mixed_content(speaker: str, text: str) -> bool:
    """True when a non-narrator segment has substantial unquoted text alongside dialogue."""
    if speaker.upper() == "NARRATOR":
        return False
    remainder = _DIALOGUE_QUOTE_RE.sub("", text).strip()
    return len(remainder) > 20


def _split_mixed_segment(speaker: str, mood: str, text: str) -> list[dict]:
    """Split a speaker segment containing mixed dialogue and narration.

    Uses regex for simple cases (just dialogue, no attribution). Falls back to
    the LLM for complex interleaving that regex cannot reliably parse.
    """
    if speaker.upper() == "NARRATOR" or not re.search(r'["\u201c]', text):
        return [{"speaker": speaker, "mood": mood, "text": text}]

    if _has_mixed_content(speaker, text):
        try:
            llm_parts = split_segment(speaker, text)
            return [
                {"speaker": p["speaker"], "mood": mood if p["speaker"] == speaker else "", "text": p["text"]}
                for p in llm_parts if p.get("text", "").strip()
            ]
        except Exception:
            logger.exception("LLM segment split failed for speaker %r, falling back to regex", speaker)

    # Fast path: regex split for simple cases
    parts = []
    last_end = 0
    for m in _DIALOGUE_QUOTE_RE.finditer(text):
        before = text[last_end:m.start()].strip()
        if before:
            parts.append({"speaker": "NARRATOR", "mood": "", "text": before})
        parts.append({"speaker": speaker, "mood": mood, "text": m.group()})
        last_end = m.end()

    after = text[last_end:].strip()
    if after:
        parts.append({"speaker": "NARRATOR", "mood": "", "text": after})

    return parts or [{"speaker": speaker, "mood": mood, "text": text}]


def _split_tag(tag: str) -> tuple[str, str]:
    """Split a tag's inner text into (speaker, mood)."""
    parts = tag.split("|", 1)
    speaker = parts[0].strip()
    mood = parts[1].strip().removeprefix("mood=").strip() if len(parts) > 1 else ""
    return speaker, mood


def _is_speaker_tag(tag: str, roster: set[str] | None) -> bool:
    """True when a bracketed candidate names a real speaker rather than incidental prose.

    Books contain editorial brackets — "[sic]", stage directions, footnote markers —
    which are not speaker tags. Treating them as tags silently drops the bracketed
    word and misattributes the rest of the sentence, so a candidate only counts when
    its name is on the roster. `roster` is None when no speaker list is available
    (direct callers, older tests), in which case every candidate is accepted.
    """
    name = _split_tag(tag)[0].lower()
    if not name:
        return False
    if roster is None:
        return True
    return name == "narrator" or name in roster


def speaker_roster(speakers: list[dict]) -> set[str]:
    """Lowercased names and aliases of every known speaker, for _parse_segments."""
    roster = set()
    for speaker in speakers:
        roster.add(speaker["name"].lower())
        roster.update(alias.lower() for alias in speaker.get("aliases", []))
    return roster


def _parse_segments(annotated_text: str, roster: set[str] | None = None) -> list[dict]:
    """Return a flat list of {speaker, mood, text} dicts from annotated.txt content.

    Text runs from one speaker tag to the next, so a segment may span lines and may
    contain brackets that are not speaker tags.
    """
    tags = [m for m in _TAG_RE.finditer(annotated_text) if _is_speaker_tag(m.group(1), roster)]
    segments = []
    for i, m in enumerate(tags):
        end = tags[i + 1].start() if i + 1 < len(tags) else len(annotated_text)
        text = annotated_text[m.end():end].strip()
        if not text:
            continue
        speaker, mood = _split_tag(m.group(1).strip())
        segments.extend(_split_mixed_segment(speaker, mood, text))
    return segments


def _voice_batches(
    segments: list[dict],
    speaker_wavs_ci: dict[str, Path],
    narrator_wav: Path,
) -> list[tuple[Path, list[tuple[int, dict]]]]:
    """Group segments by the voice they use, keeping each segment's 1-based position.

    Loading a reference voice into Chatterbox costs ~170ms, and dialogue switches
    speaker constantly, so a straight walk through the script pays that on nearly every
    segment. Grouping means one load per voice per chapter: `synthesize_line` reuses the
    prepared voice for a whole batch.

    Order within a batch is preserved and each segment keeps its original index, which
    is what the WAV filename is numbered with — `_concatenate_mp3s` sorts by filename,
    so the audiobook still assembles in reading order. Batches are keyed by resolved
    WAV, so speakers falling back to the narrator voice join the narrator's batch.
    """
    batches: dict[Path, list[tuple[int, dict]]] = {}
    for i, segment in enumerate(segments, start=1):
        ref_wav = speaker_wavs_ci.get(segment["speaker"].lower(), narrator_wav)
        batches.setdefault(ref_wav, []).append((i, segment))
    return list(batches.items())


def _convert_to_mp3(wav_path: Path) -> Path:
    mp3_path = wav_path.with_suffix(".mp3")
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-q:a", "2", str(mp3_path)],
        check=True,
        capture_output=True,
        timeout=300,
    )
    wav_path.unlink()
    return mp3_path


def _concat_list_entry(path: Path) -> str:
    """Format a single ffmpeg concat demuxer entry, escaping single quotes.

    The concat demuxer wraps the path in single quotes; a literal quote in the
    path must be written as the sequence '\\'' (close-quote, escaped quote,
    reopen-quote) or the demuxer will mis-parse the line.
    """
    escaped = str(path.absolute()).replace("'", "'\\''")
    return f"file '{escaped}'"


def _concatenate_mp3s(compiled_dir: Path) -> Path:
    mp3_files = sorted(f for f in compiled_dir.glob("*.mp3") if f.name != "full.mp3")
    if not mp3_files:
        raise RuntimeError("No MP3 files to concatenate")
    list_path = compiled_dir / "filelist.txt"
    list_path.write_text(
        "\n".join(_concat_list_entry(p) for p in mp3_files),
        encoding="utf-8",
    )
    out_path = compiled_dir / "full.mp3"
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_path),
             "-c", "copy", str(out_path)],
            check=True,
            capture_output=True,
            timeout=1800,
        )
    finally:
        list_path.unlink(missing_ok=True)
    for f in mp3_files:
        f.unlink(missing_ok=True)
    return out_path


def _convert_batch(wav_paths: list[Path]) -> list[Path]:
    """Convert each WAV to MP3, returning the paths that failed to convert."""
    failed = []
    for wav_path in wav_paths:
        try:
            _convert_to_mp3(wav_path)
        except Exception:
            logger.exception("Failed to convert %s to MP3", wav_path.name)
            failed.append(wav_path)
    return failed


# shortcut: in-process only. The Chatterbox model is per-process anyway, so this assumes one
# server process; use a lockfile if compiles ever run from several.
_active_compiles: set[tuple] = set()
_active_compiles_lock = threading.Lock()


def run_compile(content_hash: str, chapter: int | None = None):
    """Run one compile per (book, chapter) at a time.

    Two runs share compiled/ and each deletes the parts the other still needs, so a
    second request (another tab, an EventSource retry) is refused instead of racing.
    """
    key = (content_hash, chapter)
    with _active_compiles_lock:
        if key in _active_compiles:
            yield sse("error A compile for this book is already running.")
            return
        _active_compiles.add(key)
    try:
        yield from _compile(content_hash, chapter)
    finally:
        with _active_compiles_lock:
            _active_compiles.discard(key)


def _compile(content_hash: str, chapter: int | None):
    """Generator that synthesizes each annotated segment with the speaker's cloned voice and yields SSE strings."""
    if shutil.which("ffmpeg") is None:
        yield sse("error ffmpeg not found on PATH.")
        return
    try:
        import soundfile as sf

        out_dir = Path(settings.OUTPUTS_DIR) / content_hash

        if chapter is not None:
            chapters_meta = load_chapters(out_dir)
            if chapters_meta is None:
                yield sse("error No chapters.json found for this book.")
                return
            if chapter < 1 or chapter > len(chapters_meta):
                yield sse("error Chapter index out of range.")
                return
            work_dir = chapter_dir_path(out_dir, chapter, len(chapters_meta))
        else:
            work_dir = out_dir

        speakers = read_speakers(out_dir)
        annotated_text = (work_dir / "annotated.txt").read_text(encoding="utf-8")
        segments = _parse_segments(annotated_text, roster=speaker_roster(speakers))
        total = len(segments)

        if total == 0:
            yield sse("done")
            return

        pad_files = len(str(total))
        voices_dir = out_dir / "voices"
        compiled_dir = work_dir / "compiled"
        compiled_dir.mkdir(exist_ok=True)

        # Case-insensitive lookup including aliases so both "Uncle Vernon" and
        # "Vernon Dursley" resolve to uncle_vernon.wav.
        speaker_wavs_ci = {}
        narrator_wav = None
        for speaker in speakers:
            name = speaker["name"]
            wav_path = voices_dir / f"{slugify_name(name)}.wav"
            if not wav_path.exists():
                logger.warning("No WAV for speaker %r (expected %s)", name, wav_path)
                continue
            speaker_wavs_ci[name.lower()] = wav_path
            for alias in speaker.get("aliases", []):
                speaker_wavs_ci[alias.lower()] = wav_path
            if name == "NARRATOR":
                narrator_wav = wav_path

        if narrator_wav is None:
            yield sse("error Narrator voice file not found. Generate voices first.")
            return

        get_chatterbox_model()

        # Warn upfront about any speakers whose voice files are missing
        missing_voices = [
            s["name"] for s in speakers
            if s["name"] != "NARRATOR" and s["name"].lower() not in speaker_wavs_ci
        ]
        if missing_voices:
            yield sse(
                f"compile_warning Missing voice files for: {', '.join(missing_voices)}. "
                "Using narrator voice as fallback. Regenerate their voices on the "
                "results page first."
            )

        pending_wavs = []
        batches = _voice_batches(segments, speaker_wavs_ci, narrator_wav)
        logger.info("compiling %d segments in %d voice batches", total, len(batches))

        done = 0
        for ref_wav, batch in batches:
            for i, segment in batch:
                try:
                    slug = slugify_name(segment["speaker"])
                    logger.info("segment %d: speaker=%r ref=%s", i, segment["speaker"], ref_wav.name)

                    exaggeration = _MOOD_EXAGGERATION.get(segment.get("mood", "").lower(), 0.5)
                    wav, sr = synthesize_line(segment["text"], ref_wav, exaggeration=exaggeration)
                    filename = f"{str(i).zfill(pad_files)}_{slug}.wav"
                    wav_path = compiled_dir / filename
                    sf.write(str(wav_path), wav, sr)
                    pending_wavs.append(wav_path)
                except Exception as exc:
                    logger.exception("Failed to synthesize segment %d", i)
                    yield sse(f"compile_warning Segment {i} failed: {exc}")

                done += 1
                yield sse(f"compile_progress {done} {total}")

                if len(pending_wavs) == CONVERT_BATCH_SIZE:
                    yield sse(f"compile_converting {len(pending_wavs)}")
                    for p in _convert_batch(pending_wavs):
                        yield sse(f"compile_warning Could not convert {p.name} to MP3")
                    pending_wavs = []

        if pending_wavs:
            yield sse(f"compile_converting {len(pending_wavs)}")
            for p in _convert_batch(pending_wavs):
                yield sse(f"compile_warning Could not convert {p.name} to MP3")

        yield sse("compile_finalizing")
        try:
            _concatenate_mp3s(compiled_dir)
        except Exception as exc:
            # Not "done": the page would announce success with no full.mp3 to play.
            logger.exception("Failed to concatenate MP3s")
            yield sse(f"error Could not create full.mp3: {exc}")
            return

        yield sse("done")

    except Exception as exc:
        logger.exception("Compile pipeline failed")
        yield sse(f"error {exc}")
