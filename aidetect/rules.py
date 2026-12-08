"""Lexicon-based rule engine: which AI-style markers a sentence contains, and a score."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from pathlib import Path

import yaml

__all__ = ["Rule", "Match", "RuleResult", "RuleEngine", "load_lexicon", "default_engine"]

CATEGORY_LABELS = {
    "vocab": ("AI-typical word", "AI-typical words"),
    "phrase": ("AI phrase", "AI phrases"),
    "hedge": ("hedge", "hedges"),
    "transition_opener": ("transition opener", "transition openers"),
    "structure": ("formulaic structure", "formulaic structures"),
}


@dataclass(frozen=True)
class Rule:
    pattern: str
    category: str
    weight: float
    regex: re.Pattern


@dataclass(frozen=True)
class Match:
    category: str
    pattern: str
    start: int
    end: int
    weight: float


@dataclass
class RuleResult:
    score: float
    matches: list[Match] = field(default_factory=list)

    def reasons(self) -> list[str]:
        """Human-readable reasons, grouped by category, e.g. "2 AI phrases: 'a', 'b'"."""
        by_cat: dict[str, list[str]] = {}
        for m in self.matches:
            by_cat.setdefault(m.category, [])
            if m.pattern not in by_cat[m.category]:
                by_cat[m.category].append(m.pattern)
        out = []
        for cat, pats in by_cat.items():
            one, many = CATEGORY_LABELS.get(cat, (cat, cat))
            label = one if len(pats) == 1 else many
            quoted = ", ".join(f"'{p}'" for p in pats)
            out.append(f"{len(pats)} {label}: {quoted}")
        return out


def _literal_regex(text: str) -> str:
    parts = []
    for ch in text:
        if ch.isspace():
            if not parts or parts[-1] != r"\s+":
                parts.append(r"\s+")
        elif ch in "'’":
            parts.append("['’]")
        elif ch == "-":
            parts.append(r"[-‐‑]")
        else:
            parts.append(re.escape(ch))
    body = "".join(parts)
    # Word boundaries only where the literal starts/ends with a word char.
    pre = r"\b" if text[:1].isalnum() else ""
    post = r"\b" if text[-1:].isalnum() else ""
    return pre + body + post


def _compile_entry(entry: dict) -> Rule:
    try:
        pattern = str(entry["pattern"])
        category = str(entry["category"])
        weight = float(entry["weight"])
    except KeyError as e:
        raise ValueError(f"lexicon entry missing {e}: {entry!r}") from None
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be in [0, 1]: {entry!r}")
    kind = entry.get("type", "word")
    if kind == "regex":
        flags = 0 if entry.get("case_sensitive") else re.IGNORECASE
        rx = re.compile(entry.get("regex", pattern), flags)
    elif kind in ("word", "phrase"):
        forms = [pattern, *entry.get("forms", [])]
        # Longest first so the alternation prefers the most specific form.
        forms.sort(key=len, reverse=True)
        rx = re.compile("|".join(_literal_regex(f) for f in forms), re.IGNORECASE)
    else:
        raise ValueError(f"unknown entry type {kind!r}: {entry!r}")
    return Rule(pattern, category, weight, rx)


def load_lexicon(path: str | Path | None = None) -> list[Rule]:
    """Load and compile a lexicon YAML (defaults to the packaged lexicon)."""
    if path is None:
        text = resources.files("aidetect").joinpath("lexicon.yaml").read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    return [_compile_entry(e) for e in data.get("entries", [])]


class RuleEngine:
    def __init__(self, rules: list[Rule] | None = None):
        self.rules = rules if rules is not None else load_lexicon()

    def find(self, sentence: str) -> list[Match]:
        found: list[Match] = []
        for rule in self.rules:
            m = rule.regex.search(sentence)  # each rule counts at most once per sentence
            if m:
                found.append(Match(rule.category, rule.pattern, m.start(), m.end(), rule.weight))
        return sorted(self._dedupe(found), key=lambda m: m.start)

    @staticmethod
    def _dedupe(found: list[Match]) -> list[Match]:
        """Count overlapping literal phrases once.

        - Overlapping phrase/hedge hits ("navigate the complexities" vs "the
          complexities of") keep only the highest-weight one.
        - Vocab hits inside a kept phrase/hedge/opener ("crucial" in "plays a
          crucial role") are dropped.
        """
        literal = sorted(
            (m for m in found if m.category in ("phrase", "hedge")),
            key=lambda m: (-m.weight, -(m.end - m.start)),
        )
        kept_lit: list[Match] = []
        for m in literal:
            if not any(m.start < k.end and k.start < m.end for k in kept_lit):
                kept_lit.append(m)
        covers = kept_lit + [m for m in found if m.category == "transition_opener"]
        out = list(kept_lit)
        for m in found:
            if m.category in ("phrase", "hedge"):
                continue
            if m.category == "vocab" and any(c.start <= m.start and m.end <= c.end for c in covers):
                continue
            out.append(m)
        return out

    def score_sentence(self, sentence: str) -> RuleResult:
        matches = self.find(sentence)
        # Noisy-OR: bounded in [0, 1]; more hits saturate rather than add linearly.
        p_none = 1.0
        for m in matches:
            p_none *= 1.0 - m.weight
        return RuleResult(score=round(1.0 - p_none, 6), matches=matches)

    def category_counts(self, sentence: str) -> Counter:
        return Counter(m.category for m in self.find(sentence))


@lru_cache(maxsize=1)
def default_engine() -> RuleEngine:
    return RuleEngine()
