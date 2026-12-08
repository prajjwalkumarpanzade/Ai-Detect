"""Stylometric features, per sentence and per window of sentences.

All features are pure Python and deterministic. Perplexity features are added
only when a trained :class:`aidetect.ngram_lm.KNTrigramLM` is supplied.

Bias note: low perplexity and low lexical variety (TTR) are also typical of
non-native English writers (Liang et al., 2023). Treat them as bias-risk
features and always evaluate FPR on non-native human text.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from functools import lru_cache
from importlib import resources
from typing import TYPE_CHECKING, Sequence

from .segment import tokenize

if TYPE_CHECKING:
    from .ngram_lm import KNTrigramLM

__all__ = [
    "TRANSITIONS",
    "count_syllables",
    "flesch_reading_ease",
    "sentence_features",
    "window_features",
    "function_words",
]

TRANSITIONS = (
    "additionally",
    "furthermore",
    "moreover",
    "in addition",
    "in conclusion",
    "overall",
    "however",
    "consequently",
    "therefore",
    "thus",
    "ultimately",
    "notably",
    "importantly",
    "similarly",
    "conversely",
    "nevertheless",
    "nonetheless",
    "in summary",
    "to summarize",
    "as a result",
    "on the other hand",
    "by doing so",
    "firstly",
    "secondly",
    "finally",
    "lastly",
)
_TRANSITION_RX = re.compile(
    r"^\W*(?:" + "|".join(re.escape(t) for t in TRANSITIONS) + r")\b", re.IGNORECASE
)
_VOWEL_GROUPS = re.compile(r"[aeiouy]+")
_DASHES = re.compile(r"—|–|(?<=\s)-(?=\s)|--")


@lru_cache(maxsize=1)
def function_words() -> frozenset[str]:
    text = resources.files("aidetect").joinpath("data/function_words.txt").read_text("utf-8")
    return frozenset(w.strip().lower() for w in text.splitlines() if w.strip())


def count_syllables(word: str) -> int:
    """Heuristic English syllable count (vowel groups, silent-e adjustment), min 1."""
    w = word.lower()
    w = re.sub(r"[^a-z]", "", w)
    if not w:
        return 0
    groups = len(_VOWEL_GROUPS.findall(w))
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and groups > 1:
        groups -= 1
    return max(1, groups)


def flesch_reading_ease(text: str, n_sentences: int = 1) -> float:
    """206.835 - 1.015 * words/sentence - 84.6 * syllables/word."""
    words = [w for w in tokenize(text) if re.search(r"[A-Za-z]", w)]
    if not words or n_sentences <= 0:
        return 0.0
    syllables = sum(count_syllables(w) for w in words)
    return 206.835 - 1.015 * (len(words) / n_sentences) - 84.6 * (syllables / len(words))


def sentence_features(sentence: str) -> dict[str, float]:
    tokens = tokenize(sentence)
    n = len(tokens)
    denom = max(n, 1)
    fw = function_words()
    return {
        "n_tokens": float(n),
        "mean_word_len": (sum(len(t) for t in tokens) / n) if n else 0.0,
        "comma_rate": sentence.count(",") / denom,
        "dash_rate": len(_DASHES.findall(sentence)) / denom,
        "semicolon_rate": sentence.count(";") / denom,
        "colon_rate": sentence.count(":") / denom,
        "starts_with_transition": 1.0 if _TRANSITION_RX.search(sentence) else 0.0,
        "flesch": flesch_reading_ease(sentence),
        "function_word_ratio": sum(1 for t in tokens if t.lower() in fw) / denom,
    }


def _std(xs: Sequence[float]) -> float:
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def window_features(
    sentences: Sequence[str], lm: "KNTrigramLM | None" = None
) -> dict[str, float]:
    """Features over a window of consecutive sentences."""
    lengths = [len(tokenize(s)) for s in sentences]
    tokens = [t.lower() for s in sentences for t in tokenize(s)]
    counts = Counter(tokens)
    n = len(tokens)
    mean_len = statistics.fmean(lengths) if lengths else 0.0
    feats = {
        "win_n_sentences": float(len(sentences)),
        "win_mean_len": mean_len,
        "burstiness": _std(lengths),
        # Coefficient of variation: burstiness normalised by mean sentence length.
        "burstiness_cv": (_std(lengths) / mean_len) if mean_len else 0.0,
        "ttr": (len(counts) / n) if n else 0.0,
        "hapax_ratio": (sum(1 for c in counts.values() if c == 1) / n) if n else 0.0,
    }
    if lm is not None:
        ppls = [lm.perplexity(s) for s in sentences if tokenize(s)]
        logs = [math.log(p) for p in ppls]
        feats["ppl_mean_log"] = statistics.fmean(logs) if logs else 0.0
        feats["ppl_std_log"] = _std(logs)
    return feats
