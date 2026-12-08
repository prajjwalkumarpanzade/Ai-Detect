"""Sentence segmentation with character offsets.

The default splitter is a dependency-free regex splitter that handles common
abbreviations, initials and decimals. If spaCy is installed (``aidetect[spacy]``)
and ``backend="spacy"`` is requested, spaCy's sentencizer is used instead.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterator

__all__ = [
    "Span",
    "split_sentences",
    "split_sentences_normalized",
    "normalize_for_detection",
    "windows",
    "tokenize",
    "word_count",
]


@dataclass(frozen=True)
class Span:
    text: str
    start: int
    end: int


# Lowercased, without the trailing period. Deliberately excludes abbreviations that
# are also common sentence-final words ("sat", "sun", "wed", "no", "mar", "ed", "est").
ABBREVIATIONS = frozenset(
    """
    mr mrs ms dr prof sr jr st vs etc e.g i.e cf al approx dept fig
    inc ltd corp vol pp eds jan feb apr jun jul aug sep sept oct nov dec
    tue thu fri u.s u.k u.n a.m p.m ph.d b.a m.a gen lt sgt capt
    """.split()
)

# A terminator run, optional closing quotes/brackets, then whitespace.
_BOUNDARY = re.compile(r"[.!?…]+[\"'”’)\]]*(?=\s)")
_PARA = re.compile(r"\n\s*\n")
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)*")
_PREV_TOKEN = re.compile(r"(\S+)$")


def _is_abbreviation(text: str, dot_pos: int) -> bool:
    """True if the '.' at dot_pos ends an abbreviation or an initial."""
    m = _PREV_TOKEN.search(text, 0, dot_pos)
    if not m:
        return False
    token = m.group(1).lstrip("(\"'“‘[").lower()
    if token in ABBREVIATIONS:
        return True
    # Single-letter initial like "J." in "J. Smith"
    return len(token) == 1 and token.isalpha()


def _next_starts_sentence(text: str, pos: int) -> bool:
    """Look at the first non-space char after pos."""
    i = pos
    n = len(text)
    while i < n and text[i].isspace():
        i += 1
    if i >= n:
        return True
    ch = text[i]
    return ch.isupper() or ch.isdigit() or ch in "\"'“‘(["


# A line that is a list item, a hashtag line, or starts with an emoji/symbol bullet.
_LIST_LINE = re.compile(
    r"[ \t]*(?:[-*•▪◦●○■□➤➢►▶→⇒"
    r"✓✔✅☑❌✗✘–—]\s|\d{1,2}[.)]\s|#\w)"
)


def _is_list_line(line: str) -> bool:
    if _LIST_LINE.match(line):
        return True
    s = line.lstrip()
    # emoji / pictographic bullets (Unicode "Symbol, other"), e.g. 👉 🔹 ✨ 🚀
    return bool(s) and unicodedata.category(s[0]) == "So"


def _split_block(text: str, offset: int, out: list[Span]) -> None:
    """Split a paragraph: first at line breaks around list items, then at punctuation."""
    lines = text.split("\n")
    if len(lines) == 1:
        _split_segment(text, offset, out)
        return
    seg_start, pos = 0, 0
    for i, line in enumerate(lines):
        if i > 0 and (_is_list_line(line) or _is_list_line(lines[i - 1])):
            _split_segment(text[seg_start:pos], offset + seg_start, out)
            seg_start = pos
        pos += len(line) + 1
    _split_segment(text[seg_start:], offset + seg_start, out)


def _split_segment(text: str, offset: int, out: list[Span]) -> None:
    start = 0
    for m in _BOUNDARY.finditer(text):
        end = m.end()
        term = m.group(0)
        if term.startswith(".") and len(term.rstrip("\"'”’)]")) == 1:
            if _is_abbreviation(text, m.start()):
                continue
        if not _next_starts_sentence(text, end):
            continue
        _emit(text, start, end, offset, out)
        start = end
    _emit(text, start, len(text), offset, out)


def _emit(text: str, start: int, end: int, offset: int, out: list[Span]) -> None:
    seg = text[start:end]
    stripped = seg.strip()
    if not stripped:
        return
    lead = len(seg) - len(seg.lstrip())
    s = offset + start + lead
    out.append(Span(stripped, s, s + len(stripped)))


def _split_regex(text: str) -> list[Span]:
    spans: list[Span] = []
    pos = 0
    for m in _PARA.finditer(text):
        _split_block(text[pos : m.start()], pos, spans)
        pos = m.end()
    _split_block(text[pos:], pos, spans)
    return spans


_NLP = None


def _split_spacy(text: str) -> list[Span]:
    global _NLP
    if _NLP is None:
        import spacy  # optional dependency

        _NLP = spacy.blank("en")
        _NLP.add_pipe("sentencizer")
    return [
        Span(s.text.strip(), s.start_char, s.start_char + len(s.text.strip()))
        for s in _NLP(text).sents
        if s.text.strip()
    ]


def split_sentences(text: str, backend: str = "regex") -> list[Span]:
    """Split text into sentences. ``text[s.start:s.end] == s.text`` for every span."""
    if backend == "spacy":
        return _split_spacy(text)
    if backend != "regex":
        raise ValueError(f"unknown backend: {backend!r}")
    return _split_regex(text)


# ---------------------------------------------------------------- normalisation
# Invisible characters used to break tokenisation (RAID "zero_width_space" attack).
_INVISIBLE = frozenset("​‌‍⁠﻿­᠎")
# Cyrillic/Greek letters that look like Latin ones (RAID "homoglyph" attack).
_CONFUSABLES = {
    # Cyrillic lower
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y",
    "х": "x", "і": "i", "ј": "j", "ѕ": "s", "ԁ": "d", "ӏ": "l",
    "ё": "e", "ї": "i",
    # Cyrillic upper
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H",
    "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I",
    "Ј": "J", "Ѕ": "S", "У": "Y",
    # Greek upper
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I",
    "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T",
    "Υ": "Y", "Χ": "X",
    # Greek lower
    "ο": "o", "α": "a", "ι": "i", "κ": "k", "ν": "v", "ρ": "p",
    "υ": "u",
    # Other spaces
    " ": " ", " ": " ", " ": " ",
}


def normalize_for_detection(text: str) -> tuple[str, list[int]]:
    """Undo character-level evasion before scoring.

    Removes invisible characters and, if the text is predominantly Latin script,
    maps Cyrillic/Greek look-alikes to Latin. Returns the normalised text and
    ``index_map`` where ``index_map[k]`` is the original index of normalised
    character ``k``, plus a final sentinel equal to ``len(text)``.
    """
    letters = [c for c in text if c.isalpha()]
    genuine_foreign = sum(1 for c in letters if not c.isascii() and c not in _CONFUSABLES)
    map_confusables = not letters or genuine_foreign / len(letters) < 0.05
    out: list[str] = []
    index: list[int] = []
    for i, ch in enumerate(text):
        if ch in _INVISIBLE:
            continue
        if ch in _CONFUSABLES and (map_confusables or ch in "   "):
            ch = _CONFUSABLES[ch]
        out.append(ch)
        index.append(i)
    index.append(len(text))
    return "".join(out), index


def split_sentences_normalized(text: str, backend: str = "regex") -> tuple[list[Span], list[str]]:
    """Split after normalisation. Returns spans over the ORIGINAL text (for display)
    and the normalised sentence texts (for scoring)."""
    norm, index = normalize_for_detection(text)
    spans, scored = [], []
    for s in split_sentences(norm, backend=backend):
        start, end = index[s.start], index[s.end - 1] + 1
        spans.append(Span(text[start:end], start, end))
        scored.append(s.text)
    return spans, scored


def windows(items: list, size: int = 3) -> Iterator[list]:
    """Centred windows: for each index i, the items within size//2 on each side."""
    half = size // 2
    n = len(items)
    for i in range(n):
        yield items[max(0, i - half) : min(n, i + half + 1)]


def tokenize(text: str) -> list[str]:
    """Word tokens (letters/digits, internal apostrophes kept)."""
    return _WORD.findall(text)


def word_count(text: str) -> int:
    return len(tokenize(text))
