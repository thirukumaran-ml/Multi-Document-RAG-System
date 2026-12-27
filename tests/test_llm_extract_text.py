"""Pytest tests for generation.llm.extract_text."""

from generation.llm import extract_text


def test_plain_string():
    assert extract_text("Hello world") == "Hello world"


def test_list_with_one_text_block():
    content = [{"type": "text", "text": "Single block answer"}]
    assert extract_text(content) == "Single block answer"


def test_list_with_multiple_blocks():
    content = [
        {"type": "thinking", "thinking": "internal"},
        {"type": "text", "text": "First part"},
        "Second part",
        {"type": "text", "text": "Third part"},
    ]
    assert extract_text(content) == "First part\nSecond part\nThird part"


def test_block_with_extras():
    content = [
        {
            "type": "text",
            "text": "Clean answer text",
            "extras": {"signature": "abc123xyz"},
        }
    ]
    assert extract_text(content) == "Clean answer text"


def test_empty_list():
    assert extract_text([]) == ""
