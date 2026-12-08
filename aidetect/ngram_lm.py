"""Pure-Python interpolated Kneser-Ney trigram language model.

Replaces KenLM (which has no reliable Windows wheel). Train it on *human* text
only; AI text then tends to score lower perplexity. Models are saved as gzipped
JSON (not pickle), so loading a downloaded model file cannot execute code.

Bias note: low perplexity is also typical of non-native writers; see features.py.
"""

from __future__ import annotations

import gzip
import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable

from .segment import tokenize

__all__ = ["KNTrigramLM", "BOS", "EOS", "UNK"]

BOS, EOS, UNK = "<s>", "</s>", "<unk>"
_SEP = "\x1f"


def _discount(counts: Iterable[int], default: float = 0.75) -> float:
    """Ney's estimate D = n1 / (n1 + 2 n2), clamped to a sane range."""
    c = Counter(counts)
    n1, n2 = c.get(1, 0), c.get(2, 0)
    if n1 == 0 or n2 == 0:
        return default
    return min(max(n1 / (n1 + 2 * n2), 0.1), 0.95)


class KNTrigramLM:
    def __init__(self, min_count: int = 2):
        self.min_count = min_count
        self.vocab: set[str] = set()
        self.tri: dict[tuple[str, str, str], int] = {}
        self.ctx2: dict[tuple[str, str], int] = {}
        self.ctx2_types: dict[tuple[str, str], int] = {}
        self.bi_cont: dict[tuple[str, str], int] = {}
        self.mid_tot: dict[str, int] = {}
        self.mid_types: dict[str, int] = {}
        self.uni_cont: dict[str, int] = {}
        self.uni_tot = 0
        self.d3 = self.d2 = self.d1 = 0.75

    # ------------------------------------------------------------------ train
    @staticmethod
    def _tokens(sentence: str) -> list[str]:
        return [t.lower() for t in tokenize(sentence)]

    def _map(self, toks: list[str]) -> list[str]:
        return [t if t in self.vocab else UNK for t in toks]

    def train(self, sentences: Iterable[str]) -> "KNTrigramLM":
        token_lists = [self._tokens(s) for s in sentences]
        freq = Counter(t for toks in token_lists for t in toks)
        self.vocab = {w for w, c in freq.items() if c >= self.min_count} | {EOS, UNK}

        tri: Counter = Counter()
        for toks in token_lists:
            if not toks:
                continue
            seq = [BOS, BOS, *self._map(toks), EOS]
            for i in range(2, len(seq)):
                tri[(seq[i - 2], seq[i - 1], seq[i])] += 1
        self.tri = dict(tri)
        self._finalize()
        return self

    def _finalize(self) -> None:
        ctx2: Counter = Counter()
        ctx2_types: Counter = Counter()
        bi_cont: Counter = Counter()
        for (u, v, w), c in self.tri.items():
            ctx2[(u, v)] += c
            ctx2_types[(u, v)] += 1
            # Trigram keys are unique, so counting them per (v, w) gives the
            # number of distinct preceding words N1+(. v w) without storing sets.
            bi_cont[(v, w)] += 1
        self.ctx2, self.ctx2_types = dict(ctx2), dict(ctx2_types)
        self.bi_cont = dict(bi_cont)

        mid_tot: Counter = Counter()
        mid_types: Counter = Counter()
        uni_cont: Counter = Counter()
        for (v, w), c in self.bi_cont.items():
            mid_tot[v] += c
            mid_types[v] += 1
            uni_cont[w] += 1
        self.mid_tot, self.mid_types, self.uni_cont = dict(mid_tot), dict(mid_types), dict(uni_cont)
        self.uni_tot = sum(self.uni_cont.values())

        self.d3 = _discount(self.tri.values())
        self.d2 = _discount(self.bi_cont.values())
        self.d1 = _discount(self.uni_cont.values())

    # ------------------------------------------------------------------ query
    def _p1(self, w: str) -> float:
        V = len(self.vocab)
        if self.uni_tot == 0:
            return 1.0 / V
        n_types = len(self.uni_cont)
        return (
            max(self.uni_cont.get(w, 0) - self.d1, 0.0) / self.uni_tot
            + self.d1 * n_types / self.uni_tot / V
        )

    def _p2(self, v: str, w: str) -> float:
        tot = self.mid_tot.get(v, 0)
        if tot == 0:
            return self._p1(w)
        return (
            max(self.bi_cont.get((v, w), 0) - self.d2, 0.0) / tot
            + self.d2 * self.mid_types[v] / tot * self._p1(w)
        )

    def prob(self, u: str, v: str, w: str) -> float:
        """P(w | u v) for already-mapped tokens (use UNK for OOV)."""
        tot = self.ctx2.get((u, v), 0)
        if tot == 0:
            return self._p2(v, w)
        return (
            max(self.tri.get((u, v, w), 0) - self.d3, 0.0) / tot
            + self.d3 * self.ctx2_types[(u, v)] / tot * self._p2(v, w)
        )

    def logprob(self, sentence: str) -> tuple[float, int]:
        """Natural-log probability of the sentence (incl. </s>) and the token count scored."""
        if not self.tri:
            raise RuntimeError("language model is not trained")
        seq = [BOS, BOS, *self._map(self._tokens(sentence)), EOS]
        lp = 0.0
        for i in range(2, len(seq)):
            lp += math.log(self.prob(seq[i - 2], seq[i - 1], seq[i]))
        return lp, len(seq) - 2

    def perplexity(self, sentence: str) -> float:
        lp, n = self.logprob(sentence)
        return math.exp(-lp / n)

    # ------------------------------------------------------------------ io
    def save(self, path: str | Path) -> None:
        state = {
            "format": "aidetect-kn3",
            "version": 1,
            "min_count": self.min_count,
            "vocab": sorted(self.vocab),
            "tri": {_SEP.join(k): c for k, c in self.tri.items()},
        }
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(state, f)

    @classmethod
    def load(cls, path: str | Path) -> "KNTrigramLM":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            state = json.load(f)
        if state.get("format") != "aidetect-kn3":
            raise ValueError(f"not an aidetect KN trigram model: {path}")
        lm = cls(min_count=state["min_count"])
        lm.vocab = set(state["vocab"])
        lm.tri = {tuple(k.split(_SEP)): c for k, c in state["tri"].items()}  # type: ignore[misc]
        lm._finalize()
        return lm
