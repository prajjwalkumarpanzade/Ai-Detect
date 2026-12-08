import pytest

from aidetect.features import (
    count_syllables,
    flesch_reading_ease,
    function_words,
    sentence_features,
    window_features,
)


def test_syllables():
    assert count_syllables("cat") == 1
    assert count_syllables("table") == 2
    assert count_syllables("make") == 1
    assert count_syllables("beautiful") == 3
    assert count_syllables("") == 0


def test_flesch_reference():
    # 6 words, 6 syllables, 1 sentence: 206.835 - 1.015*6 - 84.6*1 = 116.145
    assert flesch_reading_ease("The cat sat on the mat.") == pytest.approx(116.145, abs=0.01)


def test_sentence_features():
    f = sentence_features("Moreover, the cat, the dog, and the bird slept; then: silence — calm.")
    assert f["starts_with_transition"] == 1.0
    assert f["n_tokens"] == 12
    assert f["comma_rate"] == pytest.approx(3 / 12)
    assert f["semicolon_rate"] == pytest.approx(1 / 12)
    assert f["colon_rate"] == pytest.approx(1 / 12)
    assert f["dash_rate"] == pytest.approx(1 / 12)
    assert 0 < f["function_word_ratio"] < 1
    assert sentence_features("The cat slept.")["starts_with_transition"] == 0.0


def test_function_words_loaded():
    fw = function_words()
    assert {"the", "of", "and"} <= fw and len(fw) > 100


def test_burstiness_zero_for_equal_lengths():
    w = window_features(["One two three.", "Four five six.", "Seven eight nine."])
    assert w["burstiness"] == 0.0
    assert w["burstiness_cv"] == 0.0


def test_burstiness_positive_for_varied_lengths():
    w = window_features(["Short.", "This one is a good deal longer than the first."])
    assert w["burstiness"] > 3


def test_ttr_and_hapax():
    w = window_features(["the cat the dog"])
    assert w["ttr"] == pytest.approx(3 / 4)
    assert w["hapax_ratio"] == pytest.approx(2 / 4)


def test_empty_window():
    w = window_features([])
    assert w["ttr"] == 0.0 and w["burstiness"] == 0.0
