"""Build one chapter-marked M4B audiobook from a book's compiled chapter MP3s."""

import os
import subprocess
import tempfile
from pathlib import Path

from django.conf import settings

from reader.compile import _concat_list_entry
from reader.output import chapter_dir_path, load_chapters
from reader.sse import sse

M4B_NAME = "audiobook.m4b"


def m4b_path(out_dir: Path) -> Path:
    return out_dir / M4B_NAME


def _escape(value: str) -> str:
    """Backslash-escape the characters ffmetadata treats as syntax."""
    return "".join("\\" + ch if ch in "=;#\\\n" else ch for ch in value)


def chapter_metadata(title: str, chapters: list[tuple[str, float]]) -> str:
    """ffmetadata text with one [CHAPTER] per (title, duration_seconds), back to back."""
    lines = [";FFMETADATA1", f"title={_escape(title)}"]
    start = 0
    for chapter_title, seconds in chapters:
        end = start + round(seconds * 1000)
        lines += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={start}", f"END={end}",
                  f"title={_escape(chapter_title)}"]
        start = end
    return "\n".join(lines) + "\n"


def source_mp3s(out_dir: Path, title: str) -> list[tuple[str, Path | None]]:
    """(chapter title, compiled full.mp3 or None if not compiled yet), in reading order."""
    chapters = load_chapters(out_dir)
    if chapters is None:
        mp3 = out_dir / "compiled" / "full.mp3"
        return [(title, mp3 if mp3.exists() else None)]
    total = len(chapters)
    result = []
    for ch in chapters:
        mp3 = chapter_dir_path(out_dir, ch["index"], total) / "compiled" / "full.mp3"
        result.append((ch["title"], mp3 if mp3.exists() else None))
    return result


def _run(cmd: list[str], timeout: int) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if done.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {done.stderr.strip()[-300:]}")
    return done.stdout


def _duration(mp3: Path) -> float:
    out = _run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "csv=p=0", str(mp3)], timeout=60)
    return float(out.strip())


def run_m4b(content_hash: str, title: str):
    """SSE generator: build audiobook.m4b unless an up-to-date one already exists."""
    try:
        out_dir = Path(settings.OUTPUTS_DIR) / content_hash
        sources = source_mp3s(out_dir, title)
        missing = [t for t, p in sources if p is None]
        if missing:
            yield sse(f"error Compile these chapters first: {', '.join(missing)}")
            return

        target = m4b_path(out_dir)
        if target.exists() and all(target.stat().st_mtime >= p.stat().st_mtime for _, p in sources):
            yield sse("done")
            return

        yield sse("m4b_building")
        chapters = [(t, _duration(p)) for t, p in sources]
        with tempfile.TemporaryDirectory(dir=out_dir, prefix="tmp") as tmp:
            tmp = Path(tmp)
            (tmp / "files.txt").write_text(
                "\n".join(_concat_list_entry(p) for _, p in sources), encoding="utf-8")
            (tmp / "meta.txt").write_text(chapter_metadata(title, chapters), encoding="utf-8")
            built = tmp / M4B_NAME
            # 64 kbps AAC is plenty for speech; -f ipod is the muxer that writes .m4b.
            _run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(tmp / "files.txt"),
                  "-i", str(tmp / "meta.txt"), "-map_metadata", "1", "-map", "0:a",
                  "-c:a", "aac", "-b:a", "64k", "-f", "ipod", str(built)], timeout=3600)
            os.replace(built, target)
        yield sse("done")
    except Exception as exc:
        yield sse(f"error {exc}")
