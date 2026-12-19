"""Unit tests for generation.llm.extract_text."""

import unittest

from generation.llm import extract_text


class TestExtractText(unittest.TestCase):
    def test_plain_string(self):
        self.assertEqual(extract_text("Hello world"), "Hello world")

    def test_list_with_one_text_block(self):
        content = [{"type": "text", "text": "Single block answer"}]
        self.assertEqual(extract_text(content), "Single block answer")

    def test_list_with_multiple_blocks(self):
        content = [
            {"type": "thinking", "thinking": "internal"},
            {"type": "text", "text": "First part"},
            "Second part",
            {"type": "text", "text": "Third part"},
        ]
        self.assertEqual(extract_text(content), "First part\nSecond part\nThird part")

    def test_block_with_extras(self):
        content = [
            {
                "type": "text",
                "text": "Clean answer text",
                "extras": {"signature": "abc123xyz"},
            }
        ]
        self.assertEqual(extract_text(content), "Clean answer text")

    def test_empty_list(self):
        self.assertEqual(extract_text([]), "")


if __name__ == "__main__":
    unittest.main()
