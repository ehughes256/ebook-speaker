"""Helpers for emitting Server-Sent Events frames.

Every frame this app sends is a single `data:` line. The values interpolated into
them — exception messages, ffmpeg stderr, chapter titles — routinely contain
newlines, and a raw newline terminates the `data:` field early: the client sees a
truncated message and reparses the remainder as further events (a message
containing "\\n\\ndata: done" would inject a spurious `done`). `sse` collapses
newlines so a frame always stays one line.
"""

import re

_NEWLINE_RE = re.compile(r"[\r\n]+")


def sse(message: str) -> str:
    """Format `message` as a single-line SSE `data:` frame."""
    return f"data: {_NEWLINE_RE.sub(' ', str(message)).strip()}\n\n"
