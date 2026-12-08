import math
from pathlib import Path

import pytest

pytest.importorskip("xgboost")
pytest.importorskip("sklearn")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from aidetect.highlight import detect  # noqa: E402
from aidetect.model import BIAS_RISK_FEATURES, Detector, doc_examples  # noqa: E402
from aidetect.ngram_lm import KNTrigramLM  # noqa: E402
from aidetect.rules import RuleEngine  # noqa: E402
from aidetect.segment import split_sentences  # noqa: E402

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


@pytest.fixture(scope="module")
def engine():
    return RuleEngine()


@pytest.fixture(scope="module")
def sents():
    ai = [s.text for s in split_sentences((SAMPLES / "ai_sample.txt").read_text(encoding="utf-8"))]
    hu = [s.text for s in split_sentences((SAMPLES / "human_sample.txt").read_text(encoding="utf-8"))]
    return ai, hu


def test_doc_examples_shapes(engine, sents):
    ai, _ = sents
    lm = KNTrigramLM(min_count=1).train(ai)
    ex = doc_examples(ai, engine, lm)
    assert len(ex.features) == len(ex.window_texts) == len(ex.rule_reasons) == len(ai)
    f = ex.features[0]
    assert {"burstiness_cv", "wide_burstiness_cv", "rule_phrase_100w", "tfidf_lr"} - set(f) == {"tfidf_lr"}
    assert BIAS_RISK_FEATURES <= set(f)
    assert ex.window_texts[0] == " ".join(ai[:2])  # first window is clipped at the edge
    assert f["rule_phrase_100w"] > 0
    sub = doc_examples(ai, engine, None, centers=[2])
    assert len(sub.features) == 1 and "ppl_mean_log" not in sub.features[0]


def _toy_detector(engine, sents) -> Detector:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.frozen import FrozenEstimator
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from xgboost import XGBClassifier

    ai, hu = sents
    lm = KNTrigramLM(min_count=1).train(hu)
    rows, texts, y = [], [], []
    for label, doc in ((1, ai), (0, hu)):
        ex = doc_examples(doc, engine, lm)
        rows += ex.features
        texts += ex.window_texts
        y += [label] * len(doc)
    y = np.array(y)
    tfidf = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4)), LogisticRegression()).fit(texts, y)
    X = pd.DataFrame(rows).assign(tfidf_lr=tfidf.predict_proba(texts)[:, 1]).astype("float32")
    xgb = XGBClassifier(n_estimators=20, max_depth=2, n_jobs=1).fit(X, y)
    cal = CalibratedClassifierCV(FrozenEstimator(xgb), method="sigmoid").fit(X, y)
    return Detector(xgb, cal, tfidf, list(X.columns), X.median().to_dict(), lm, {"name": "toy"})


def test_detector_round_trip_and_detect(engine, sents, tmp_path):
    det = _toy_detector(engine, sents)
    ai, hu = sents
    p_ai, reasons = det.predict_doc(ai, engine)
    p_hu, _ = det.predict_doc(hu, engine)
    assert len(p_ai) == len(ai) and len(reasons) == len(ai)
    assert p_ai.mean() > p_hu.mean()
    assert all(0.0 <= p <= 1.0 for p in p_ai)

    det.save(tmp_path / "bundle")
    det2 = Detector.load(tmp_path / "bundle")
    p2, _ = det2.predict_doc(ai, engine)
    assert np.allclose(p_ai, p2)

    text = (SAMPLES / "ai_sample.txt").read_text(encoding="utf-8")
    res = detect(text, model=det2)
    assert res.status == "ok" and "toy" in res.note
    assert not math.isnan(res.overall)

    tf = Detector.load(tmp_path / "bundle", mode="tfidf")
    p_tf, r_tf = tf.predict_doc(ai, engine)
    assert len(p_tf) == len(ai) and "n-gram" in r_tf[0][0]


def test_predict_empty(engine, sents):
    det = _toy_detector(engine, sents)
    p, r = det.predict_doc([], engine)
    assert len(p) == 0 and r == []
