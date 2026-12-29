from reader.sse import sse


def test_sse_wraps_plain_message():
    assert sse("done") == "data: done\n\n"


def test_sse_collapses_newlines_into_one_frame():
    frame = sse("error ffmpeg failed:\nInvalid data found")
    assert frame == "data: error ffmpeg failed: Invalid data found\n\n"
    # A frame must terminate exactly once, or the client truncates the message
    # and reparses the remainder.
    assert frame.count("\n\n") == 1


def test_sse_collapses_carriage_returns():
    assert sse("error bad\r\nthings") == "data: error bad things\n\n"


def test_sse_blank_line_cannot_inject_a_second_event():
    frame = sse("error boom\n\ndata: done")
    assert frame == "data: error boom data: done\n\n"
    assert frame.count("\n\n") == 1


def test_sse_stringifies_exceptions():
    assert sse(f"error {RuntimeError('multi\nline')}") == "data: error multi line\n\n"
