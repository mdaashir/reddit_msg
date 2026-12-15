import pytest

from config import loadKeywords, loadSubreddits


def test_default_configs_load():
    subreddits = loadSubreddits()
    keywords = loadKeywords()

    assert len(subreddits) == 14
    assert len(keywords) == 70
    assert "IVF" in subreddits
    assert "in vitro fertilization" in keywords


def test_load_subreddits_ignores_comments_blanks_and_duplicates(tmp_path):
    path = tmp_path / "subreddits.txt"
    path.write_text("# comment\n\nIVF\nivf\nPCOS\n", encoding="utf-8")

    assert loadSubreddits(path) == ["IVF", "PCOS"]


def test_load_subreddits_rejects_invalid_names(tmp_path):
    path = tmp_path / "subreddits.txt"
    path.write_text("IVF\nhigh-risk pregnancy\nab\n", encoding="utf-8")

    with pytest.raises(ValueError) as error:
        loadSubreddits(path)

    message = str(error.value)
    assert "high-risk pregnancy" in message
    assert "'ab'" in message


@pytest.mark.parametrize("content", ["", "# only a comment\n\n# another\n"])
def test_load_subreddits_rejects_empty_config(tmp_path, content):
    path = tmp_path / "subreddits.txt"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError) as error:
        loadSubreddits(path)

    message = str(error.value)
    assert str(path) in message
    assert "no subreddits are configured" in message


def test_load_keywords_trims_and_dedupes(tmp_path):
    path = tmp_path / "keywords.txt"
    path.write_text("pregnancy\n  Pregnancy \nIVF\n", encoding="utf-8")

    assert loadKeywords(path) == ["pregnancy", "IVF"]
