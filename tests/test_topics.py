from topics import compileTopics, matchTopics, normalizePhrase


def test_normalize_phrase_collapses_punctuation():
    assert normalizePhrase("  Two-Week   Wait! ") == "two week wait"
    assert normalizePhrase("BFP (Big Fat Positive)") == "bfp big fat positive"


def test_match_topics_requires_word_boundaries():
    compiled = compileTopics(["IVF", "TTC"])

    assert matchTopics("ivf journey", compiled) == ["IVF"]
    assert matchTopics("ivfx journey", compiled) == []
    assert matchTopics("ttc.", compiled) == ["TTC"]
    assert matchTopics("attc", compiled) == []


def test_match_topics_handles_punctuated_phrases():
    compiled = compileTopics(["two-week wait", "BFP (Big Fat Positive)"])

    assert matchTopics("any two week wait now", compiled) == ["two-week wait"]
    assert matchTopics("got a bfp big fat positive today", compiled) == [
        "BFP (Big Fat Positive)"
    ]


def test_match_topics_is_multi_label_and_case_insensitive():
    compiled = compileTopics(["IVF", "fertility", "in vitro fertilization"])

    matched = matchTopics(
        "Our IVF journey: in-vitro fertilization and FERTILITY support",
        compiled,
    )

    assert matched == ["IVF", "fertility", "in vitro fertilization"]


def test_compile_topics_dedupes_by_normalized_phrase():
    compiled = compileTopics(["IVF", "ivf", "  ivf  ", "TTC"])

    assert [keyword for keyword, _ in compiled] == ["IVF", "TTC"]


def test_match_topics_handles_empty_input():
    compiled = compileTopics(["IVF"])

    assert matchTopics("", compiled) == []
    assert matchTopics(None, compiled) == []
    assert matchTopics("anything", []) == []
