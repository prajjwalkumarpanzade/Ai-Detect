from aidetect.segment import split_sentences, tokenize, windows, word_count


def test_basic_split():
    spans = split_sentences("Hello there. How are you? I'm fine!")
    assert [s.text for s in spans] == ["Hello there.", "How are you?", "I'm fine!"]


def test_abbreviations_and_decimals_do_not_split():
    text = "Mr. Smith paid $3.50 for it, e.g. a coffee. Dr. J. Doe agreed. It costs 2.5 times more."
    texts = [s.text for s in split_sentences(text)]
    assert texts == [
        "Mr. Smith paid $3.50 for it, e.g. a coffee.",
        "Dr. J. Doe agreed.",
        "It costs 2.5 times more.",
    ]


def test_list_items_and_hashtags_split_on_newlines():
    text = (
        "Personal data is sitting in places nobody is watching:\n"
        "→ Debug logs storing full request bodies\n"
        "→ Staging databases copied from production\n"
        "- Customer records in chatbots\n"
        "1) Agents reading .env files\n"
        "👉 Personal accounts on company code\n"
        "Could your team tell?\n"
        "#DPDP #DataPrivacy"
    )
    spans = split_sentences(text)
    assert [s.text for s in spans] == [
        "Personal data is sitting in places nobody is watching:",
        "→ Debug logs storing full request bodies",
        "→ Staging databases copied from production",
        "- Customer records in chatbots",
        "1) Agents reading .env files",
        "👉 Personal accounts on company code",
        "Could your team tell?",
        "#DPDP #DataPrivacy",
    ]
    for s in spans:
        assert text[s.start : s.end] == s.text


def test_wrapped_prose_is_not_split_on_newlines():
    text = "This sentence is hard wrapped\nacross two lines and continues. Next one."
    assert [s.text for s in split_sentences(text)] == [
        "This sentence is hard wrapped\nacross two lines and continues.",
        "Next one.",
    ]


def test_common_words_are_not_abbreviations():
    texts = [s.text for s in split_sentences("We sat. I said no. The sun. Then we left.")]
    assert texts == ["We sat.", "I said no.", "The sun.", "Then we left."]


def test_lowercase_after_period_does_not_split():
    assert len(split_sentences("See fig. three for details. Next one.")) == 2


def test_quotes_and_paragraphs():
    text = 'He said "Stop." Then left.\n\nNew paragraph without period\n\nLast one.'
    texts = [s.text for s in split_sentences(text)]
    assert texts == ['He said "Stop."', "Then left.", "New paragraph without period", "Last one."]


def test_offsets_round_trip():
    text = "  First sentence here.   Second one?\nThird!  "
    for s in split_sentences(text):
        assert text[s.start : s.end] == s.text


def test_empty():
    assert split_sentences("") == []
    assert split_sentences("   \n\n  ") == []


def test_normalize_removes_zero_width_and_maps_homoglyphs():
    from aidetect.segment import normalize_for_detection, split_sentences_normalized

    attacked = "Thе cаt s​at. Тhe dоg ran."
    norm, idx = normalize_for_detection(attacked)
    assert norm == "The cat sat. The dog ran."
    assert len(idx) == len(norm) + 1
    spans, scored = split_sentences_normalized(attacked)
    assert scored == ["The cat sat.", "The dog ran."]
    for sp in spans:  # display spans still slice the original text
        assert attacked[sp.start : sp.end] == sp.text
    assert spans[0].text == "Thе cаt s​at."


def test_normalize_keeps_genuine_cyrillic():
    from aidetect.segment import normalize_for_detection

    russian = "Привет, как дела? Это обычный русский текст."
    assert normalize_for_detection(russian)[0] == russian


def test_windows_centred():
    assert list(windows([1, 2, 3, 4], 3)) == [[1, 2], [1, 2, 3], [2, 3, 4], [3, 4]]


def test_tokenize():
    assert tokenize("Don't stop—it's 2024, ok?") == ["Don't", "stop", "it's", "2024", "ok"]
    assert word_count("one two  three") == 3
