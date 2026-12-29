import json
import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

from reader import m4b
from reader.m4b import chapter_metadata, run_m4b
from reader.output import chapter_dir_path, write_chapters

HASH = "b" * 64
needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg not installed"
)


def _silent_mp3(path: Path, seconds=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "anullsrc=r=22050:cl=mono", "-t", str(seconds),
         "-q:a", "9", str(path)],
        check=True, capture_output=True,
    )


def _fake_mp3(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"mp3")


def _chapter_book(tmp_path, titles, make=_fake_mp3, skip=()):
    out_dir = tmp_path / HASH
    out_dir.mkdir(parents=True, exist_ok=True)
    write_chapters(out_dir, [{"index": i, "title": t} for i, t in enumerate(titles, 1)])
    for i in range(1, len(titles) + 1):
        if i not in skip:
            make(chapter_dir_path(out_dir, i, len(titles)) / "compiled" / "full.mp3")
    return out_dir


class FakeRun:
    """Stands in for subprocess.run: ffprobe reports a duration, ffmpeg writes its output."""

    def __init__(self, duration="2.0"):
        self.duration = duration
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{self.duration}\n", stderr="")
        Path(cmd[-1]).write_bytes(b"m4b")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")


def test_chapter_metadata_offsets():
    text = chapter_metadata("Book", [("One", 1.5), ("Two", 2.0)])
    assert text.startswith(";FFMETADATA1\ntitle=Book\n")
    assert "[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1500\ntitle=One\n" in text
    assert "START=1500\nEND=3500\ntitle=Two\n" in text


def test_chapter_metadata_escapes_special_characters():
    text = chapter_metadata("a=b", [("a=b;c#d\\e\nf", 1.0)])
    assert "title=a\\=b\\;c\\#d\\\\e\\\nf\n" in text


def test_run_m4b_errors_when_a_chapter_mp3_is_missing(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = _chapter_book(tmp_path, ["One", "Two", "Three"], skip=(2,))
    fake = FakeRun()
    with patch("reader.m4b.subprocess.run", fake):
        events = list(run_m4b(HASH, "Book"))
    assert any(e.startswith("data: error") and "Two" in e for e in events)
    assert not fake.calls
    assert not (out_dir / m4b.M4B_NAME).exists()


def test_run_m4b_skips_rebuild_when_up_to_date(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = _chapter_book(tmp_path, ["One"])
    target = out_dir / m4b.M4B_NAME
    target.write_bytes(b"old")
    future = target.stat().st_mtime + 100
    os.utime(target, (future, future))
    fake = FakeRun()
    with patch("reader.m4b.subprocess.run", fake):
        events = list(run_m4b(HASH, "Book"))
    assert events == ["data: done\n\n"]
    assert not fake.calls


def test_run_m4b_rebuilds_when_a_chapter_is_newer(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = _chapter_book(tmp_path, ["One"])
    target = out_dir / m4b.M4B_NAME
    target.write_bytes(b"old")
    past = target.stat().st_mtime - 100
    os.utime(target, (past, past))
    with patch("reader.m4b.subprocess.run", FakeRun()):
        events = list(run_m4b(HASH, "Book"))
    assert "data: m4b_building\n\n" in events and events[-1] == "data: done\n\n"
    assert target.read_bytes() == b"m4b"


def test_run_m4b_single_document_book_uses_the_book_title(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = tmp_path / HASH
    _fake_mp3(out_dir / "compiled" / "full.mp3")
    fake = FakeRun()
    with patch("reader.m4b.subprocess.run", fake):
        events = list(run_m4b(HASH, "My Book"))
    assert events[-1] == "data: done\n\n"
    assert (out_dir / m4b.M4B_NAME).exists()
    assert not list(out_dir.glob("tmp*")), "temp files must be cleaned up"


@needs_ffmpeg
def test_run_m4b_builds_real_m4b_with_chapter_markers(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = _chapter_book(tmp_path, ["Opening", "The End"], make=_silent_mp3)
    events = list(run_m4b(HASH, "Book"))
    assert events[-1] == "data: done\n\n", events
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_chapters", "-of", "json", str(out_dir / m4b.M4B_NAME)],
        check=True, capture_output=True, text=True,
    )
    titles = [c["tags"]["title"] for c in json.loads(probe.stdout)["chapters"]]
    assert titles == ["Opening", "The End"]
