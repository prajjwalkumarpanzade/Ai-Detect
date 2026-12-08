"""Per-sentence scoring, smoothing, colour bands, overall score and reasons.

INTERIM HEURISTIC: until the Phase 4 calibrated model exists, a sentence's raw
score is a noisy-OR of its rule score and a few stylometric signals with
hand-set weights (``SIGNAL_WEIGHTS``). These numbers are placeholders, not
calibrated probabilities. The output shape is final, so the API and UI can be
built against it now.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Protocol, Sequence

from .features import sentence_features, window_features
from .rules import RuleEngine, default_engine
from .segment import split_sentences_normalized, windows, word_count

if TYPE_CHECKING:
    from .ngram_lm import KNTrigramLM

__all__ = [
    "GREEN_MAX",
    "RED_MIN",
    "MIN_WORDS",
    "band",
    "smooth",
    "weighted_overall",
    "SentenceResult",
    "DetectionResult",
    "detect",
]

# Bands tuned on val (reports/highlight_tuning.md). At the original 0.4/0.7, 20% of
# human sentences were yellow and 6.2% red. At 0.5/0.8 that drops to 13.5% and 3.3%,
# while 62% of AI sentences are still red. Flagging a human is the costlier error.
GREEN_MAX = 0.5  # score < 0.5 -> green
RED_MIN = 0.8  # score > 0.8 -> red; otherwise yellow
MIN_WORDS = 80
WINDOW = 3
SMOOTH_KERNEL = (0.25, 0.5, 0.25)

# Placeholder weights: how strongly each fully-on signal raises the score.
SIGNAL_WEIGHTS = {
    "low_burstiness": 0.35,
    "transition_opener": 0.10,
    "high_comma_rate": 0.15,
    "low_lexical_variety": 0.15,
}
REASON_MIN_SIGNAL = 0.3
HEURISTIC_NOTE = "heuristic v0 (rules + stylometry); not a calibrated probability"


class SentenceModel(Protocol):
    name: str

    def predict_doc(self, sentences: Sequence[str], engine: RuleEngine) -> tuple[Sequence[float], list[list[str]]]: ...


def _clip01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def band(score: float) -> str:
    if score < GREEN_MAX:
        return "green"
    if score > RED_MIN:
        return "red"
    return "yellow"


def smooth(scores: list[float], kernel: tuple[float, ...] = SMOOTH_KERNEL) -> list[float]:
    """Centred weighted moving average; weights renormalised at the edges."""
    half = len(kernel) // 2
    n = len(scores)
    out = []
    for i in range(n):
        num = den = 0.0
        for k, w in enumerate(kernel):
            j = i + k - half
            if 0 <= j < n:
                num += w * scores[j]
                den += w
        out.append(num / den if den else 0.0)
    return out


def weighted_overall(scores: list[float], weights: list[int]) -> float:
    total = sum(weights)
    if total == 0:
        return 0.0
    return sum(s * w for s, w in zip(scores, weights)) / total


def _signals(sent_feats: dict, win_feats: dict) -> dict[str, tuple[float, str]]:
    """Signal strengths in [0, 1], each with a human-readable reason."""
    sig: dict[str, tuple[float, str]] = {}
    if win_feats["win_n_sentences"] >= 3 and win_feats["win_mean_len"] >= 8:
        cv = win_feats["burstiness_cv"]
        sig["low_burstiness"] = (
            _clip01((0.45 - cv) / 0.3),
            f"low burstiness (sentence lengths vary little: std {win_feats['burstiness']:.1f} words)",
        )
    sig["transition_opener"] = (sent_feats["starts_with_transition"], "opens with a transition word")
    sig["high_comma_rate"] = (
        _clip01((sent_feats["comma_rate"] - 0.07) / 0.08),
        f"many commas ({sent_feats['comma_rate'] * 100:.0f} per 100 words)",
    )
    if win_feats["win_mean_len"] * win_feats["win_n_sentences"] >= 30:
        sig["low_lexical_variety"] = (
            _clip01((0.68 - win_feats["ttr"]) / 0.15),
            f"low lexical variety (type-token ratio {win_feats['ttr']:.2f})",
        )
    return sig


def _heuristic_scores(
    texts: list[str], engine: RuleEngine, lm: "KNTrigramLM | None"
) -> tuple[list[float], list[list[str]]]:
    """Interim heuristic: noisy-OR of the rule score and weighted stylometric signals."""
    raw: list[float] = []
    reasons: list[list[str]] = []
    for sent, win in zip(texts, windows(texts, WINDOW)):
        rule = engine.score_sentence(sent)
        sf = sentence_features(sent)
        wf = window_features(win, lm=lm)
        p_none = 1.0 - rule.score
        why = rule.reasons()
        sigs = _signals(sf, wf)
        # Avoid double-counting openers already matched by the lexicon.
        if any(m.category == "transition_opener" for m in rule.matches):
            sigs.pop("transition_opener", None)
        for name, (strength, reason) in sorted(sigs.items(), key=lambda kv: -kv[1][0]):
            p_none *= 1.0 - SIGNAL_WEIGHTS[name] * strength
            if strength >= REASON_MIN_SIGNAL:
                why.append(reason)
        raw.append(1.0 - p_none)
        reasons.append(why)
    return raw, reasons


@dataclass
class SentenceResult:
    text: str
    start: int
    end: int
    score: float | None
    band: str
    reasons: list[str] = field(default_factory=list)


@dataclass
class DetectionResult:
    status: str  # "ok" | "insufficient_text"
    overall: float | None
    band: str | None
    word_count: int
    sentences: list[SentenceResult]
    note: str = HEURISTIC_NOTE

    def to_dict(self) -> dict:
        return asdict(self)


def detect(
    text: str,
    *,
    min_words: int = MIN_WORDS,
    engine: RuleEngine | None = None,
    lm: "KNTrigramLM | None" = None,
    backend: str = "regex",
    model: "SentenceModel | None" = None,
) -> DetectionResult:
    """Score every sentence of ``text``.

    ``model`` is any object with ``predict_doc(sentences, engine) -> (probs, reasons)``
    and a ``name``, e.g. :class:`aidetect.model.Detector`. If omitted, the interim
    heuristic is used.
    """
    engine = engine or default_engine()
    # Spans point into the original text (for display); `texts` are normalised
    # (invisible characters removed, homoglyphs mapped) for scoring.
    spans, texts = split_sentences_normalized(text, backend=backend)
    n_words = sum(word_count(t) for t in texts)

    if n_words < min_words or not spans:
        return DetectionResult(
            status="insufficient_text",
            overall=None,
            band=None,
            word_count=n_words,
            sentences=[SentenceResult(s.text, s.start, s.end, None, "none") for s in spans],
        )

    if model is not None:
        probs, reasons = model.predict_doc(texts, engine)
        raw = [_clip01(float(p)) for p in probs]
        note = f"model: {model.name}; per-sentence P(AI) calibrated on val"
    else:
        raw, reasons = _heuristic_scores(texts, engine, lm)
        note = HEURISTIC_NOTE

    smoothed = smooth(raw)
    lengths = [max(word_count(t), 1) for t in texts]
    overall = weighted_overall(smoothed, lengths)
    sentences = [
        SentenceResult(sp.text, sp.start, sp.end, round(sc, 4), band(sc), rs)
        for sp, sc, rs in zip(spans, smoothed, reasons)
    ]
    return DetectionResult(
        status="ok",
        overall=round(overall, 4),
        band=band(overall),
        word_count=n_words,
        sentences=sentences,
        note=note,
    )
