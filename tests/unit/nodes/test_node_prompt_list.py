"""Prompt List (nodes/prompt_list.py): a blank line (a trailing newline, an empty line between prompts, spaces
only) is no prompt and queues no run; a pasted CRLF text loses its '\\r'; start_index and max_rows window the
prompt lines, and a start_index at or past their count stops naming the count. A text with no prompt line
(empty, blank lines only, None) stops, as Aspect Prompt List does."""

import pytest


@pytest.fixture
def make_list(bcnodes):
    return bcnodes["prompt_list"].PromptList().make_list


def test_blank_lines_are_no_prompts(make_list):
    prompts, body, _ = make_list("a cat\n\n  \na dog\n", "photo of ", ", 4k")
    assert prompts == ["photo of a cat, 4k", "photo of a dog, 4k"] and body == ["a cat", "a dog"]


def test_crlf_text(make_list):
    assert make_list("one\r\ntwo\r\n")[1] == ["one", "two"]


def test_the_window_counts_prompt_lines(make_list):
    assert make_list("one\n\ntwo\nthree", start_index=1, max_rows=1)[1] == ["two"]


def test_a_start_past_the_end_stops(make_list):
    with pytest.raises(ValueError, match="3 prompt lines"):
        make_list("one\ntwo\nthree", start_index=12)
    with pytest.raises(ValueError, match="3 prompt lines"):
        make_list("one\ntwo\nthree\n", start_index=3)


@pytest.mark.parametrize("text", ["", "  \n\n \t\n", "\r\n", None])
def test_a_text_without_a_prompt_line_stops(make_list, text):
    with pytest.raises(ValueError, match="no prompt lines"):
        make_list(text, "x", "y")
