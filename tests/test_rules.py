import pytest

from aidetect.rules import RuleEngine, _compile_entry, load_lexicon


@pytest.fixture(scope="module")
def engine():
    return RuleEngine()


def test_lexicon_loads_and_is_sizeable():
    rules = load_lexicon()
    assert len(rules) >= 90
    assert all(0 <= r.weight <= 1 for r in rules)


def test_phrase_match_with_curly_apostrophe(engine):
    res = engine.score_sentence("It’s important to note that results vary.")
    assert any(m.pattern == "it's important to note" for m in res.matches)
    assert res.score > 0.4


def test_word_boundaries(engine):
    # inflections listed in `forms` match ...
    assert any(m.pattern == "delve" for m in engine.find("We delved into the data."))
    # ... but substrings of other words do not
    assert not any(m.pattern == "realm" for m in engine.find("The overrealmed knight."))
    assert not any(m.pattern == "vital" for m in engine.find("Vitality matters."))


def test_vocab_inside_phrase_not_double_counted(engine):
    pats = [m.pattern for m in engine.find("Water plays a crucial role in life.")]
    assert "plays a crucial role" in pats
    assert "crucial" not in pats


def test_overlapping_phrases_counted_once(engine):
    pats = [m.pattern for m in engine.find("We must navigate the complexities of life.")]
    assert "navigate the complexities" in pats
    assert "the complexities of" not in pats


def test_opener_only_at_sentence_start(engine):
    assert any(m.category == "transition_opener" for m in engine.find("Additionally, it rained."))
    assert not any(m.category == "transition_opener" for m in engine.find("It rained additionally."))


def test_score_saturates_and_is_bounded(engine):
    heavy = (
        "In today's fast-paced world, it's important to note that this rich tapestry "
        "plays a pivotal role and stands as a testament to our ever-evolving landscape."
    )
    res = engine.score_sentence(heavy)
    assert 0.9 < res.score <= 1.0
    assert len(res.matches) >= 5


def test_clean_and_empty_sentences(engine):
    assert engine.score_sentence("").score == 0.0
    clean = engine.score_sentence("The cat sat on the mat and fell asleep.")
    assert clean.score == 0.0 and clean.matches == []


def test_noisy_or():
    rules = [
        _compile_entry({"pattern": "foo", "category": "vocab", "weight": 0.5}),
        _compile_entry({"pattern": "bar", "category": "vocab", "weight": 0.5}),
    ]
    assert RuleEngine(rules).score_sentence("foo bar foo").score == pytest.approx(0.75)


def test_reasons_grouped(engine):
    res = engine.score_sentence("We delve into a rich tapestry of ideas in the realm of art.")
    text = " | ".join(res.reasons())
    assert "AI phrase" in text
    assert "'delve'" in text


def test_bad_entry_rejected():
    with pytest.raises(ValueError):
        _compile_entry({"pattern": "x", "category": "vocab", "weight": 2})
    with pytest.raises(ValueError):
        _compile_entry({"pattern": "x", "category": "vocab"})
