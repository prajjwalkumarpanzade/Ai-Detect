from pathlib import Path

import pytest

from aidetect.highlight import band, detect, smooth, weighted_overall

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def test_band_thresholds():
    assert band(0.0) == "green"
    assert band(0.499) == "green"
    assert band(0.5) == "yellow"
    assert band(0.8) == "yellow"
    assert band(0.801) == "red"


def test_smooth_kernel():
    assert smooth([0, 1, 0]) == pytest.approx([1 / 3, 0.5, 1 / 3])
    assert smooth([0.5]) == [0.5]
    assert smooth([]) == []


def test_weighted_overall():
    assert weighted_overall([1.0, 0.0], [3, 1]) == pytest.approx(0.75)
    assert weighted_overall([], []) == 0.0


def test_short_text_is_insufficient():
    res = detect("This is short. Only a few words here.")
    assert res.status == "insufficient_text"
    assert res.overall is None
    assert all(s.score is None for s in res.sentences)


def test_result_shape_and_offsets():
    text = (SAMPLES / "ai_sample.txt").read_text(encoding="utf-8")
    res = detect(text)
    d = res.to_dict()
    assert d["status"] == "ok"
    assert set(d) >= {"overall", "sentences", "band", "word_count"}
    for s in d["sentences"]:
        assert set(s) >= {"text", "start", "end", "score", "band", "reasons"}
        assert text[s["start"] : s["end"]] == s["text"]
        assert 0.0 <= s["score"] <= 1.0


def test_ai_sample_scores_higher_than_human_sample():
    ai = detect((SAMPLES / "ai_sample.txt").read_text(encoding="utf-8"))
    human = detect((SAMPLES / "human_sample.txt").read_text(encoding="utf-8"))
    assert ai.overall > human.overall
    assert ai.band in ("yellow", "red")
    assert human.band == "green"
    assert any(s.reasons for s in ai.sentences)


def test_model_hook():
    text = (SAMPLES / "human_sample.txt").read_text(encoding="utf-8")

    class FakeModel:
        name = "fake"
        seen: list = []

        def predict_doc(self, sentences, engine):
            self.seen.append(list(sentences))
            return [0.9] * len(sentences), [["fake reason"]] * len(sentences)

    m = FakeModel()
    res = detect(text, model=m)
    assert res.band == "red"
    assert res.sentences[0].reasons == ["fake reason"]
    assert "fake" in res.note
    assert len(m.seen[0]) == len(res.sentences)
