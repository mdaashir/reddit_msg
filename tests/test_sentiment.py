import pytest

from utils import SENTIMENT_COMPONENTS, getAnalyzer, sentimentAnalysis, sentimentComponents


@pytest.mark.parametrize("value", [None, "", "   ", "\n\t"])
def test_missing_text_has_no_components(value):
    assert sentimentComponents(value) is None


def test_components_are_rounded_vader_scores():
    components = sentimentComponents("I am so happy and excited about this")

    assert set(components) == set(SENTIMENT_COMPONENTS)
    assert components["compound"] > 0
    for value in components.values():
        assert isinstance(value, float)
        assert round(value, 4) == value
        assert -1.0 <= value <= 1.0


def test_analyzer_instance_is_shared():
    assert getAnalyzer() is getAnalyzer()


def test_negative_text_scores_below_zero():
    components = sentimentComponents("this is a horrible, painful and miserable day")

    assert components["compound"] < 0
    assert components["neg"] > 0


def test_legacy_tier_labels_still_work():
    score, label = sentimentAnalysis("")
    assert score == 0
    assert label == "You're Okay!"
