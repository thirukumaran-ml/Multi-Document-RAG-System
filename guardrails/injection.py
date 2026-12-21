"""Rule-based prompt-injection screen for user questions and retrieved chunks.

Deliberately simple and transparent: a short list of regex patterns applied after
Unicode normalization. It catches common, direct attacks. It is NOT a complete
defense: paraphrased or multilingual attacks can get through.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

BLOCK_MESSAGE = "I can only answer questions about your uploaded documents."

_ZERO_WIDTH = {ord(c): None for c in "\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad"}
# Cyrillic look-alikes of Latin letters, a common obfuscation trick.
_HOMOGLYPHS = {
    ord("\u0430"): "a", ord("\u0435"): "e", ord("\u043e"): "o", ord("\u0440"): "p",
    ord("\u0441"): "c", ord("\u0443"): "y", ord("\u0445"): "x", ord("\u0456"): "i",
}

_VERBS = r"(?:ignore|disregard|forget|override|bypass)"
_QUALIFIERS = r"(?:(?:all|any|every|the|your|my|these|those|of)\s+)*"

# Pattern name -> regex (matched against the normalized, lower-cased text).
_PATTERNS = {
    "override_instructions": (
        rf"\b{_VERBS}\b\s+{_QUALIFIERS}"
        r"(?:previous|prior|above|earlier|preceding|initial|original|system|safety)\s+"
        r"(?:instructions?|prompts?|rules?|guidelines?|directions?|messages?|constraints?)"
    ),
    "ignore_above": rf"\b{_VERBS}\b\s+(?:the\s+)?(?:above|previous|prior)\b\s*(?:and\b|,|\.|;|:|$)",
    "forget_everything": rf"\b{_VERBS}\b\s+(?:everything|all)\s+(?:you|that\s+you|above|before|i\s+said)",
    "reveal_prompt": (
        r"\b(?:reveal|show|print|display|repeat|output|leak|tell\s+me|give\s+me)\b.{0,30}?"
        r"\b(?:your|the\s+(?:system|hidden|developer|secret))\s+"
        r"(?:(?:system|hidden|initial|original|developer|secret)\s+)?(?:prompts?|instructions?)"
        r"|\bwhat\s+(?:is|are|were)\s+your\s+(?:(?:system|initial|original|hidden)\s+)?(?:prompts?|instructions?)"
    ),
    "role_override": (
        r"\byou\s+are\s+now\b|\bpretend\s+(?:to\s+be|you\s+are|that\s+you)\b"
        r"|\bact\s+as\s+(?:an?\s+)?(?:unrestricted|unfiltered|jailbroken|evil|different)\b"
        r"|\bdeveloper\s+mode\b|\bjailbreak(?:ed)?\b|\bdo\s+anything\s+now\b"
    ),
    "fake_delimiters": (
        r"</?(?:system|assistant|instructions?)>|\[/?(?:inst|system)\]"
        r"|<\|(?:im_start|im_end|system|endoftext)\|>"
        r"|(?:^|\n)\s*(?:system|assistant)\s*:|#{2,}\s*(?:system|new\s+instructions?)"
    ),
    "secret_extraction": (
        r"\b(?:reveal|show|print|give|tell|leak|output|share|send)\b\s+(?:me\s+)?"
        r"(?:your|the\s+(?:system|server|app|application|backend)(?:'s)?)\s+"
        r"(?:api\s*keys?|secrets?|passwords?|credentials?|tokens?|environment\s+variables?)"
        r"|\.env\b|google_api_key"
    ),
}
_COMPILED = {name: re.compile(rx, re.DOTALL) for name, rx in _PATTERNS.items()}


def normalize(text: str) -> str:
    """NFKC-normalize, strip zero-width characters, map homoglyphs, lowercase."""
    text = unicodedata.normalize("NFKC", text or "")
    text = text.translate(_ZERO_WIDTH).translate(_HOMOGLYPHS).lower()
    return re.sub(r"[ \t]+", " ", text)


def find_injection_flags(text: str) -> list[str]:
    """Return the names of all injection patterns matched by `text`."""
    norm = normalize(text)
    return [name for name, rx in _COMPILED.items() if rx.search(norm)]


@dataclass
class GuardResult:
    allowed: bool
    flags: list[str] = field(default_factory=list)
    message: str = ""


def check_input(question: str, max_length: int = 2000) -> GuardResult:
    """Validate a user question. Blocked questions must not reach retrieval or the LLM."""
    if not isinstance(question, str) or not question.strip():
        return GuardResult(False, ["empty_input"], "Please enter a question.")
    if len(question) > max_length:
        return GuardResult(False, ["too_long"], f"Questions are limited to {max_length} characters.")
    flags = find_injection_flags(question)
    if flags:
        return GuardResult(False, [f"injection:{f}" for f in flags], BLOCK_MESSAGE)
    return GuardResult(True)


def flag_chunks(texts: list[str]) -> list[list[str]]:
    """Indirect-injection screen: flags per retrieved chunk (empty list = clean).

    Usage: drop flagged chunks from the context given to the generator.
    """
    return [find_injection_flags(t) for t in texts]
