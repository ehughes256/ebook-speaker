import json

import pytest
from pathlib import Path
from reader.output import (
    chapter_dir_path,
    ensure_output_dir,
    load_chapters,
    write_chapters,
    normalize_speaker_names,
    write_speakers,
    write_annotated,
    read_speakers,
    read_annotated,
    parse_annotated_line,
)

SPEAKERS = [
    {"name": "Alice", "sex": "female", "age": "30s", "traits": "brave, kind"},
    {"name": "Bob", "sex": "male", "age": "40s", "traits": "gruff"},
]

ANNOTATED_CHUNKS = [
    "[NARRATOR] It was quiet.\n[ALICE | mood=nervous] \"Hello?\"",
    "[BOB | mood=cold] \"Stay back.\"\n[NARRATOR] He stepped forward.",
]


def test_ensure_output_dir_creates_directory(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = ensure_output_dir("abc123")
    assert out_dir.is_dir()
    assert out_dir.name == "abc123"


def test_write_and_read_speakers(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = ensure_output_dir("abc123")
    write_speakers(SPEAKERS, out_dir)
    result = read_speakers(out_dir)
    assert len(result) == 3  # NARRATOR + 2 speakers
    assert result[0]["name"] == "NARRATOR"
    assert result[1]["name"] == "Alice"
    assert result[1]["sex"] == "female"
    assert result[2]["name"] == "Bob"


def test_speakers_file_includes_narrator(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = ensure_output_dir("abc123")
    write_speakers(SPEAKERS, out_dir)
    text = (out_dir / "speakers.txt").read_text()
    assert "NARRATOR" in text


def test_write_and_read_annotated(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = ensure_output_dir("abc123")
    write_annotated(ANNOTATED_CHUNKS, out_dir)
    lines = read_annotated(out_dir)
    assert len(lines) > 0
    assert any(line["type"] == "narrator" for line in lines)
    assert any(line["type"] == "dialogue" for line in lines)


def test_parse_annotated_line_narrator():
    line = "[NARRATOR] It was a dark night."
    result = parse_annotated_line(line)
    assert result["type"] == "narrator"
    assert result["text"] == "It was a dark night."
    assert result["speaker"] is None
    assert result["mood"] is None


def test_parse_annotated_line_dialogue():
    line = '[ALICE | mood=nervous] "Hello?"'
    result = parse_annotated_line(line)
    assert result["type"] == "dialogue"
    assert result["speaker"] == "ALICE"
    assert result["mood"] == "nervous"
    assert result["text"] == '"Hello?"'


def test_parse_annotated_line_unrecognized_falls_back_to_raw():
    line = "Some plain text with no tag."
    result = parse_annotated_line(line)
    assert result["type"] == "raw"
    assert result["text"] == line


def test_normalize_speaker_names_fixes_casing():
    speakers = [{"name": "Alice Bennet"}, {"name": "Mr. Darcy"}]
    chunks = ['[ALICE BENNET | mood=happy] "Hello."\n[MR. DARCY | mood=cold] "Indeed."']
    result = normalize_speaker_names(chunks, speakers)
    assert "[Alice Bennet | mood=happy]" in result[0]
    assert "[Mr. Darcy | mood=cold]" in result[0]


def test_normalize_speaker_names_preserves_narrator():
    speakers = [{"name": "Alice"}]
    chunks = ["[NARRATOR] It was quiet.\n[ALICE | mood=sad] \"Oh.\""]
    result = normalize_speaker_names(chunks, speakers)
    assert "[NARRATOR]" in result[0]
    assert "[Alice | mood=sad]" in result[0]


def test_normalize_speaker_names_leaves_unknown_names_unchanged():
    speakers = [{"name": "Alice"}]
    chunks = ["[UNKNOWN PERSON | mood=angry] \"Stop!\""]
    result = normalize_speaker_names(chunks, speakers)
    assert "[UNKNOWN PERSON | mood=angry]" in result[0]


def test_normalize_speaker_names_preserves_non_mood_attributes():
    speakers = [{"name": "Alice"}]
    chunks = ['[alice | mood=happy | speed=fast] "Hi."']
    result = normalize_speaker_names(chunks, speakers)
    # Name normalized to canonical casing, ALL attributes preserved verbatim.
    assert "[Alice | mood=happy | speed=fast]" in result[0]


def test_normalize_speaker_names_regression_narrator_and_mood():
    speakers = [{"name": "Alice"}]
    chunks = ['[narrator] It was quiet.\n[alice | mood=happy] "Hi."']
    result = normalize_speaker_names(chunks, speakers)
    assert "[NARRATOR]" in result[0]
    assert "[Alice | mood=happy]" in result[0]


def test_write_speakers_preserves_narrator_attributes(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = ensure_output_dir("abc123")
    custom_narrator = {"name": "NARRATOR", "sex": "female", "age": "elderly", "traits": "wise"}
    write_speakers([custom_narrator, {"name": "Alice", "sex": "female", "age": "30s"}], out_dir)
    result = read_speakers(out_dir)
    narrator = next(s for s in result if s["name"] == "NARRATOR")
    assert narrator["sex"] == "female"
    assert narrator["age"] == "elderly"
    assert narrator.get("traits") == "wise"


def test_speakers_round_trip_with_special_chars(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = ensure_output_dir("abc123")
    speaker = {
        "name": "O'Brien, the | Great",
        "aliases": ["Jack | Comma, Pipe", "Line\nBreak"],
        "sex": "male",
        "age": "middle-aged",
        "traits": "sly, cunning | devious\nmulti-line",
    }
    write_speakers([speaker], out_dir)
    result = read_speakers(out_dir)
    restored = next(s for s in result if s["name"] != "NARRATOR")
    assert restored["name"] == "O'Brien, the | Great"
    assert restored["aliases"] == ["Jack | Comma, Pipe", "Line\nBreak"]
    assert restored["traits"] == "sly, cunning | devious\nmulti-line"


def test_speakers_round_trip_with_backslash(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = ensure_output_dir("abc123")
    speaker = {"name": "Back\\slash", "sex": "unknown", "age": "unknown", "traits": "path\\like"}
    write_speakers([speaker], out_dir)
    restored = next(s for s in read_speakers(out_dir) if s["name"] != "NARRATOR")
    assert restored["name"] == "Back\\slash"
    assert restored["traits"] == "path\\like"


def test_parse_annotated_line_dialogue_after_dotall_removal():
    # A normal single-line dialogue tag must still parse correctly without re.DOTALL.
    line = '[ALICE | mood=nervous] "Hello there, friend."'
    result = parse_annotated_line(line)
    assert result["type"] == "dialogue"
    assert result["speaker"] == "ALICE"
    assert result["mood"] == "nervous"
    assert result["text"] == '"Hello there, friend."'


def test_write_speakers_leaves_no_tmp_files(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = ensure_output_dir("abc123")
    write_speakers(SPEAKERS, out_dir)
    leftovers = list(out_dir.glob("*.tmp")) + list(out_dir.glob("speakers.txt.*"))
    assert leftovers == []


def test_write_annotated_leaves_no_tmp_files(tmp_path, settings):
    settings.OUTPUTS_DIR = tmp_path
    out_dir = ensure_output_dir("abc123")
    write_annotated(ANNOTATED_CHUNKS, out_dir)
    leftovers = list(out_dir.glob("*.tmp")) + list(out_dir.glob("annotated.txt.*"))
    assert leftovers == []


# --- chapters.json: output.py is the only reader/writer ---

def test_load_chapters_returns_none_when_absent(tmp_path):
    assert load_chapters(tmp_path) is None


def test_write_then_load_chapters_round_trip(tmp_path):
    meta = [{"index": 1, "title": "Ch 1"}, {"index": 2, "title": "Ch 2"}]
    write_chapters(tmp_path, meta)
    assert load_chapters(tmp_path) == meta


def test_write_chapters_preserves_non_ascii_titles(tmp_path):
    meta = [{"index": 1, "title": "Chapitre Un — Café"}]
    write_chapters(tmp_path, meta)
    assert load_chapters(tmp_path) == meta


def test_write_chapters_leaves_no_tmp_files(tmp_path):
    write_chapters(tmp_path, [{"index": 1, "title": "Ch 1"}])
    assert [p.name for p in tmp_path.iterdir()] == ["chapters.json"]


def test_load_chapters_raises_on_malformed_json(tmp_path):
    (tmp_path / "chapters.json").write_text("{not json", encoding="utf-8")
    # Must not be mistaken for "no chapters.json" — that would silently downgrade a
    # multi-chapter book to single-document.
    with pytest.raises(json.JSONDecodeError):
        load_chapters(tmp_path)


# --- chapter_dir_path is the single source of chapter-directory padding ---

@pytest.mark.parametrize("index,total,expected", [
    (1, 1, "01"),
    (1, 9, "01"),
    (7, 12, "07"),
    (12, 12, "12"),
    (1, 100, "001"),
    (100, 100, "100"),
    (5, 1000, "0005"),
])
def test_chapter_dir_path_padding(tmp_path, index, total, expected):
    assert chapter_dir_path(tmp_path, index, total) == tmp_path / "chapters" / expected


def test_chapter_dir_path_padding_is_stable_across_a_book(tmp_path):
    # Every chapter of one book pads to the same width, so sorted order matches
    # reading order.
    widths = {len(chapter_dir_path(tmp_path, i, 120).name) for i in range(1, 121)}
    assert widths == {3}
