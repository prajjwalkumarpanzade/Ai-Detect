import random

import pytest

from aidetect.features import window_features
from aidetect.ngram_lm import BOS, EOS, UNK, KNTrigramLM

CORPUS = [
    "the cat sat on the mat",
    "the dog sat on the rug",
    "a cat sat on a chair",
    "the dog ran to the park",
    "the cat ran to the door",
    "a dog sat on the mat",
    "the bird sat on the fence",
    "the cat sat on the fence",
] * 3


@pytest.fixture(scope="module")
def lm():
    return KNTrigramLM(min_count=2).train(CORPUS)


@pytest.mark.parametrize("ctx", [(BOS, BOS), ("the", "cat"), ("sat", "on"), ("zzz", "qqq"), (BOS, "the")])
def test_distribution_sums_to_one(lm, ctx):
    total = sum(lm.prob(ctx[0], ctx[1], w) for w in lm.vocab)
    assert total == pytest.approx(1.0, abs=1e-9)


def test_in_domain_lower_perplexity_than_shuffled(lm):
    s = "the cat sat on the mat"
    words = s.split()
    rng = random.Random(0)
    shuffled = words[:]
    while shuffled == words:
        rng.shuffle(shuffled)
    assert lm.perplexity(s) < lm.perplexity(" ".join(shuffled))


def test_oov_maps_to_unk(lm):
    assert UNK in lm.vocab and EOS in lm.vocab
    assert lm.perplexity("the xylophone sat on the mat") > 0


def test_untrained_raises():
    with pytest.raises(RuntimeError):
        KNTrigramLM().perplexity("hello")


def test_save_load_round_trip(lm, tmp_path):
    p = tmp_path / "lm.json.gz"
    lm.save(p)
    lm2 = KNTrigramLM.load(p)
    for s in ["the cat sat on the mat", "a bird ran to the rug"]:
        assert lm2.perplexity(s) == pytest.approx(lm.perplexity(s))


def test_window_features_with_lm(lm):
    w = window_features(["the cat sat on the mat.", "the dog ran to the park."], lm=lm)
    assert "ppl_mean_log" in w and "ppl_std_log" in w
