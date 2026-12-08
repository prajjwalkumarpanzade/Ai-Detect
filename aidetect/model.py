"""Trained detector: per-sentence features -> calibrated P(AI) + reasons.

Pipeline (trained by scripts/train_model.py):
  1. For every sentence, build features from the sentence, its 3-sentence window
     and a wider 7-sentence context (stylometry, rule hits, n-gram perplexity).
  2. A char n-gram TF-IDF + logistic regression scores the 3-sentence window text.
     Its probability is stacked in as one feature (`tfidf_lr`, out-of-fold during training).
  3. XGBoost on all features, calibrated with CalibratedClassifierCV (isotonic, on val).
  4. Reasons come from XGBoost TreeSHAP contributions (pred_contribs=True).

Bundles are written with joblib (pickle): only load bundles you trained yourself.
"""

from __future__ import annotations

import json
import math
import os
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .features import sentence_features
from .rules import RuleEngine, RuleResult
from .segment import tokenize

if TYPE_CHECKING:
    from .ngram_lm import KNTrigramLM

__all__ = [
    "RULE_CATS",
    "BIAS_RISK_FEATURES",
    "doc_examples",
    "Detector",
    "default_model_dir",
    "load_default_detector",
]

RULE_CATS = ("vocab", "phrase", "hedge", "transition_opener", "structure")
# Features that make non-native writing look AI-like (see notebooks/01_eda.ipynb, section 5).
BIAS_RISK_FEATURES = frozenset(
    {"ppl_mean_log", "ppl_std_log", "sent_log_ppl", "wide_ppl_mean_log", "ttr", "hapax_ratio"}
)
WINDOW, WIDE = 3, 7


@dataclass
class DocExamples:
    features: list[dict[str, float]]
    window_texts: list[str]
    rule_reasons: list[list[str]] = field(default_factory=list)


def _pstd(xs: Sequence[float]) -> float:
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def doc_examples(
    sentences: Sequence[str],
    engine: RuleEngine,
    lm: "KNTrigramLM | None" = None,
    centers: Sequence[int] | None = None,
) -> DocExamples:
    """Feature dicts for the given centre sentences (default: all) of one document.

    Per-sentence work (tokens, rules, perplexity) is done once and reused by every
    window that contains the sentence. Used identically in training and inference.
    """
    n = len(sentences)
    toks = [[t.lower() for t in tokenize(s)] for s in sentences]
    sfs = [sentence_features(s) for s in sentences]
    matches = [engine.find(s) for s in sentences]
    ppl = [
        math.log(lm.perplexity(s)) if lm is not None and toks[i] else math.nan
        for i, s in enumerate(sentences)
    ]
    centers = range(n) if centers is None else centers

    feats, texts, reasons = [], [], []
    for i in centers:
        lo, hi = max(0, i - WINDOW // 2), min(n, i + WINDOW // 2 + 1)
        wlo, whi = max(0, i - WIDE // 2), min(n, i + WIDE // 2 + 1)
        lens = [len(toks[j]) for j in range(lo, hi)]
        wide_lens = [len(toks[j]) for j in range(wlo, whi)]
        words = [t for j in range(lo, hi) for t in toks[j]]
        nw = max(len(words), 1)
        cnt = Counter(words)
        mean = statistics.fmean(lens) if lens else 0.0
        wide_mean = statistics.fmean(wide_lens) if wide_lens else 0.0

        f = dict(sfs[i])
        f.update(
            win_n_sentences=float(hi - lo),
            win_mean_len=mean,
            burstiness=_pstd(lens),
            burstiness_cv=_pstd(lens) / mean if mean else 0.0,
            wide_burstiness_cv=_pstd(wide_lens) / wide_mean if wide_mean else 0.0,
            ttr=len(cnt) / nw if words else 0.0,
            hapax_ratio=sum(1 for c in cnt.values() if c == 1) / nw if words else 0.0,
        )
        p_none = 1.0
        for m in matches[i]:
            p_none *= 1.0 - m.weight
        f["rule_score"] = 1.0 - p_none
        cats = Counter(m.category for j in range(lo, hi) for m in matches[j])
        for c in RULE_CATS:
            f[f"rule_{c}_100w"] = 100.0 * cats[c] / nw
        if lm is not None:
            win = [ppl[j] for j in range(lo, hi) if not math.isnan(ppl[j])]
            wide = [ppl[j] for j in range(wlo, whi) if not math.isnan(ppl[j])]
            f["sent_log_ppl"] = ppl[i]
            f["ppl_mean_log"] = statistics.fmean(win) if win else math.nan
            f["ppl_std_log"] = _pstd(win) if win else math.nan
            f["wide_ppl_mean_log"] = statistics.fmean(wide) if wide else math.nan
        feats.append(f)
        texts.append(" ".join(sentences[lo:hi]))
        reasons.append(RuleResult(f["rule_score"], matches[i]).reasons())
    return DocExamples(feats, texts, reasons)


# Human-readable names for reasons ("low burstiness (0.21)").
FEATURE_LABELS = {
    "burstiness": "burstiness",
    "burstiness_cv": "burstiness",
    "wide_burstiness_cv": "burstiness over the paragraph",
    "sent_log_ppl": "perplexity of this sentence",
    "ppl_mean_log": "perplexity",
    "wide_ppl_mean_log": "perplexity over the paragraph",
    "ppl_std_log": "variation in perplexity",
    "ttr": "lexical variety",
    "hapax_ratio": "share of once-used words",
    "comma_rate": "comma rate",
    "dash_rate": "dash rate",
    "semicolon_rate": "semicolon rate",
    "colon_rate": "colon rate",
    "flesch": "readability (Flesch)",
    "mean_word_len": "word length",
    "function_word_ratio": "function-word ratio",
    "n_tokens": "sentence length",
    "win_mean_len": "sentence length",
}


@dataclass
class Detector:
    xgb: object  # xgboost.XGBClassifier
    calibrated: object  # CalibratedClassifierCV(FrozenEstimator(xgb), method="isotonic")
    tfidf: object  # sklearn Pipeline(TfidfVectorizer, LogisticRegression)
    feature_names: list[str]
    medians: dict[str, float]
    lm: "KNTrigramLM | None" = None
    meta: dict = field(default_factory=dict)
    mode: str = "model"  # "model" | "tfidf" (baseline: TF-IDF LR only, uncalibrated)
    reason_min_contrib: float = 0.15
    max_reasons: int = 4

    @property
    def name(self) -> str:
        base = self.meta.get("name", "model")
        return f"{base} (tfidf-only)" if self.mode == "tfidf" else base

    # ---------------------------------------------------------------- predict
    def predict_doc(self, sentences: Sequence[str], engine: RuleEngine) -> tuple[np.ndarray, list[list[str]]]:
        """Calibrated P(AI) and reasons for every sentence of one document."""
        if not sentences:
            return np.zeros(0), []
        ex = doc_examples(sentences, engine, self.lm)
        tf = self.tfidf.predict_proba(ex.window_texts)[:, 1]
        if self.mode == "tfidf":
            return tf, [[f"character n-gram model: {p:.2f}"] for p in tf]
        X = self._frame(ex.features, tf)
        probs = self.calibrated.predict_proba(X)[:, 1]
        reasons = self._reasons(X, ex)
        return probs, reasons

    def _frame(self, feats: list[dict], tf: np.ndarray):
        import pandas as pd

        X = pd.DataFrame(feats)
        X["tfidf_lr"] = tf
        for c in self.feature_names:
            if c not in X:
                X[c] = np.nan
        return X[self.feature_names].astype("float32")

    def _reasons(self, X, ex: DocExamples) -> list[list[str]]:
        import xgboost as xgb

        contribs = self.xgb.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]
        out = []
        for row, (_, x), rule_reasons in zip(contribs, X.iterrows(), ex.rule_reasons):
            reasons: list[str] = []
            rule_done = False
            for k in np.argsort(-row):
                if row[k] < self.reason_min_contrib or len(reasons) >= self.max_reasons:
                    break
                name = self.feature_names[k]
                if name.startswith("rule_") or name == "starts_with_transition":
                    if not rule_done and rule_reasons:
                        reasons.extend(rule_reasons)
                        rule_done = True
                    elif name == "starts_with_transition" and x[name] > 0:
                        reasons.append("opens with a transition word")
                    continue
                if name == "tfidf_lr":
                    reasons.append(f"character n-gram model finds AI-like phrasing ({x[name]:.2f})")
                    continue
                label = FEATURE_LABELS.get(name, name)
                v = x[name]
                if v != v:  # NaN
                    continue
                side = "low" if v < self.medians.get(name, v) else "high"
                text = f"{side} {label} ({v:.2f})"
                if not any(label in r for r in reasons):
                    reasons.append(text)
            out.append(reasons)
        return out

    # ---------------------------------------------------------------- io
    def save(self, path: str | Path) -> None:
        import joblib

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "xgb": self.xgb,
                "calibrated": self.calibrated,
                "tfidf": self.tfidf,
                "feature_names": self.feature_names,
                "medians": self.medians,
            },
            path / "model.joblib",
            compress=3,
        )
        if self.lm is not None:
            self.lm.save(path / "lm.json.gz")
        (path / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, mode: str = "model") -> "Detector":
        import joblib

        from .ngram_lm import KNTrigramLM

        path = Path(path)
        d = joblib.load(path / "model.joblib")
        lm_path = path / "lm.json.gz"
        lm = KNTrigramLM.load(lm_path) if lm_path.exists() else None
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        return cls(d["xgb"], d["calibrated"], d["tfidf"], d["feature_names"], d["medians"], lm, meta, mode)


def default_model_dir() -> Path | None:
    """$AIDETECT_MODEL_DIR, else <repo>/models/detector, else the downloaded bundle."""
    from .download import user_model_dir

    env = os.environ.get("AIDETECT_MODEL_DIR")
    if env:
        return Path(env)
    for p in (Path(__file__).resolve().parent.parent / "models" / "detector", user_model_dir()):
        if (p / "model.joblib").exists():
            return p
    return None


def load_default_detector() -> Detector | None:
    d = default_model_dir()
    return Detector.load(d) if d else None
