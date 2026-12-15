import pandas as pd
import pytest

from cli import main as cli_main
from dataset import (
    EXPORT_COLUMNS,
    SCHEMA,
    SCHEMA_VERSION_CURRENT,
    SCHEMA_VERSION_LEGACY,
    buildDataset,
    connect,
    exportDataset,
    naturalKey,
    parseRunFilename,
    postKey,
)

TIMESTAMP = "2023-01-10 16:52:43"
CREATED_ISO = "2023-01-10T16:52:43+00:00"

CORE_COLUMNS = ["Title", "Text", "Score", "Num_Comments", "Timestamp"]
CURRENT_COLUMNS = ["Id", "Author"] + CORE_COLUMNS
PROCESSED_COLUMNS = CORE_COLUMNS + ["Processed_Title", "Processed_Text"]
SCORED_COLUMNS = PROCESSED_COLUMNS + [
    "Sentiment_Title_Score",
    "Sentiment_Title_Label",
    "Sentiment_Text_Score",
    "Sentiment_Text_Label",
]
AUTHOR_SCORED_COLUMNS = ["Author"] + SCORED_COLUMNS
CURRENT_SCORED_COLUMNS = ["Id", "Author"] + SCORED_COLUMNS
PARTIAL_PROCESSED_COLUMNS = CORE_COLUMNS + ["Processed_Text"]


def writeRun(path, rows, columns):
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False, encoding="utf-8")


def legacyPost(title, text="Body", timestamp=TIMESTAMP):
    return {
        "Title": title,
        "Text": text,
        "Score": "10",
        "Num_Comments": "2",
        "Timestamp": timestamp,
    }


def currentPost(title, post_id, author="someone", text="Body", timestamp=TIMESTAMP):
    return {
        "Id": post_id,
        "Author": author,
        "Title": title,
        "Text": text,
        "Score": "10",
        "Num_Comments": "2",
        "Timestamp": timestamp,
    }


@pytest.mark.parametrize(
    "filename, subreddit, post_type",
    [
        ("IVF_2025-02-13_03-28-07.csv", "IVF", None),
        ("IVF_[top]_2025-02-13_10-14-46.csv", "IVF", "top"),
        ("high_risk_[new]_2025-02-13_05-00-33.csv", "high_risk", "new"),
    ],
)
def test_parse_run_filename_variants(filename, subreddit, post_type):
    provenance = parseRunFilename(filename)

    assert provenance.subreddit == subreddit
    assert provenance.post_type == post_type
    assert provenance.fetched_at.endswith("+00:00")


def test_parse_run_filename_rejects_unknown_pattern():
    with pytest.raises(ValueError):
        parseRunFilename("not-a-run.csv")


def test_post_key_prefers_id_and_falls_back_to_natural_key():
    fallback = naturalKey("Title", CREATED_ISO)

    assert postKey("abc123", fallback) == "id:abc123"
    assert postKey(None, fallback) == f"legacy:{fallback}"


def test_build_deduplicates_legacy_and_current_rows(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    writeRun(
        raw / "IVF_2025-02-13_03-28-07.csv",
        [legacyPost("Shared title"), legacyPost("Legacy only")],
        CORE_COLUMNS,
    )
    writeRun(
        raw / "IVF_[top]_2025-02-13_10-14-46.csv",
        [
            currentPost("Shared title", "abc1"),
            currentPost("Current only", "abc2"),
        ],
        CURRENT_COLUMNS,
    )

    stats = buildDataset(raw, tmp_path / "dataset.db", workers=1)

    assert stats.records_read == 4
    assert stats.duplicates_dropped == 1
    assert stats.rows_written == 3
    assert stats.legacy_posts == 1
    assert stats.current_posts == 2

    connection = connect(tmp_path / "dataset.db")
    rows = {
        row["title"]: row
        for row in connection.execute("SELECT * FROM posts").fetchall()
    }
    connection.close()

    shared = rows["Shared title"]
    assert shared["post_key"] == "id:abc1"
    assert shared["reddit_id"] == "abc1"
    assert shared["author"] == "someone"
    assert shared["schema_version"] == SCHEMA_VERSION_CURRENT
    assert shared["subreddit"] == "IVF"
    assert shared["post_type"] == "top"

    legacy = rows["Legacy only"]
    assert legacy["post_key"].startswith("legacy:")
    assert legacy["author"] is None
    assert legacy["schema_version"] == SCHEMA_VERSION_LEGACY
    assert legacy["created_utc"] == CREATED_ISO


def test_build_is_idempotent(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    writeRun(
        raw / "IVF_2025-02-13_03-28-07.csv",
        [legacyPost("First"), legacyPost("Second")],
        CORE_COLUMNS,
    )
    db = tmp_path / "dataset.db"

    first = buildDataset(raw, db, workers=1)
    second = buildDataset(raw, db, workers=1)

    assert first.rows_in_database == 2
    assert second.rows_in_database == 2


def test_all_historical_headers_normalize(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    writeRun(raw / "A_2025-02-13_03-28-07.csv", [legacyPost("A")], CORE_COLUMNS)
    writeRun(
        raw / "B_2025-02-13_03-28-07.csv",
        [
            {
                "Author": "u",
                **legacyPost("B"),
                "Processed_Title": "stale",
                "Processed_Text": "stale",
                "Sentiment_Title_Score": "0",
                "Sentiment_Title_Label": "You're Okay!",
                "Sentiment_Text_Score": "0",
                "Sentiment_Text_Label": "You're Okay!",
            }
        ],
        AUTHOR_SCORED_COLUMNS,
    )
    writeRun(
        raw / "C_[new]_2025-02-13_03-28-07.csv",
        [{**legacyPost("C"), "Processed_Text": ""}],
        PARTIAL_PROCESSED_COLUMNS,
    )
    writeRun(
        raw / "D_[hot]_2025-02-13_03-28-07.csv",
        [
            {
                **currentPost("D", "d1"),
                "Processed_Title": "stale",
                "Processed_Text": "stale",
                "Sentiment_Title_Score": "0",
                "Sentiment_Title_Label": "You're Okay!",
                "Sentiment_Text_Score": "0",
                "Sentiment_Text_Label": "You're Okay!",
            }
        ],
        CURRENT_SCORED_COLUMNS,
    )
    writeRun(
        raw / "E_[top]_2025-02-13_03-28-07.csv",
        [
            {
                **legacyPost("E"),
                "Processed_Title": "stale",
                "Processed_Text": "stale",
                "Sentiment_Title_Score": "0",
                "Sentiment_Title_Label": "You're Okay!",
                "Sentiment_Text_Score": "0",
                "Sentiment_Text_Label": "You're Okay!",
            }
        ],
        SCORED_COLUMNS,
    )

    stats = buildDataset(raw, tmp_path / "dataset.db", workers=1)

    assert stats.files_read == 5
    assert stats.rows_written == 5
    assert stats.current_posts == 1
    assert stats.legacy_posts == 4

    connection = connect(tmp_path / "dataset.db")
    stored_titles = {
        row["title"] for row in connection.execute("SELECT title FROM posts")
    }
    processed = connection.execute(
        "SELECT processed_title FROM posts WHERE title = 'D'"
    ).fetchone()[0]
    connection.close()

    assert stored_titles == {"A", "B", "C", "D", "E"}
    assert processed == "d"


def test_empty_selftext_has_null_text_sentiment(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    writeRun(
        raw / "IVF_2025-02-13_03-28-07.csv",
        [currentPost("Title with words", "abc1", text="")],
        CURRENT_COLUMNS,
    )

    buildDataset(raw, tmp_path / "dataset.db", workers=1)

    connection = connect(tmp_path / "dataset.db")
    row = connection.execute("SELECT * FROM posts").fetchone()
    connection.close()

    assert row["selftext"] is None
    assert row["processed_text"] is None
    assert row["text_neg"] is None
    assert row["text_compound"] is None
    assert row["title_compound"] is not None


def test_prefers_newest_fetch_for_fallback_rows(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    writeRun(
        raw / "IVF_2025-02-13_03-28-07.csv",
        [legacyPost("Same")],
        CORE_COLUMNS,
    )
    writeRun(
        raw / "IVF_2025-02-14_03-28-07.csv",
        [legacyPost("Same")],
        CORE_COLUMNS,
    )

    stats = buildDataset(raw, tmp_path / "dataset.db", workers=1)

    assert stats.duplicates_dropped == 1
    connection = connect(tmp_path / "dataset.db")
    row = connection.execute("SELECT * FROM posts").fetchone()
    connection.close()
    assert row["source_file"] == "IVF_2025-02-14_03-28-07.csv"
    assert row["fetched_at"].startswith("2025-02-14")


def test_incremental_build_does_not_overwrite_newer_row(tmp_path):
    newer = tmp_path / "newer"
    older = tmp_path / "older"
    newer.mkdir()
    older.mkdir()
    writeRun(
        newer / "IVF_2025-02-14_03-28-07.csv",
        [currentPost("Same", "abc1")],
        CURRENT_COLUMNS,
    )
    writeRun(
        older / "IVF_2025-02-13_03-28-07.csv",
        [currentPost("Same", "abc1", author="old")],
        CURRENT_COLUMNS,
    )
    db = tmp_path / "dataset.db"

    buildDataset(newer, db, workers=1)
    buildDataset(older, db, workers=1)

    connection = connect(db)
    row = connection.execute("SELECT * FROM posts").fetchone()
    connection.close()
    assert row["author"] == "someone"
    assert row["fetched_at"].startswith("2025-02-14")


def test_build_skips_unrecognized_filenames(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    writeRun(raw / "weird.csv", [legacyPost("Ignored")], CORE_COLUMNS)
    writeRun(raw / "IVF_2025-02-13_03-28-07.csv", [legacyPost("Kept")], CORE_COLUMNS)

    stats = buildDataset(raw, tmp_path / "dataset.db", workers=1)

    assert stats.files_skipped == 1
    assert stats.files_read == 1
    assert stats.rows_written == 1


def test_export_writes_fixed_columns(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    writeRun(
        raw / "IVF_2025-02-13_03-28-07.csv",
        [currentPost("Exported", "abc1")],
        CURRENT_COLUMNS,
    )
    db = tmp_path / "dataset.db"
    buildDataset(raw, db, workers=1)
    out = tmp_path / "export.csv"

    rows = exportDataset(db, out)

    exported = pd.read_csv(out)
    assert rows == 1
    assert list(exported.columns) == list(EXPORT_COLUMNS)
    assert exported.loc[0, "author"] == "someone"

    exportDataset(db, out, include_author=False)
    assert "author" not in pd.read_csv(out).columns


def test_cli_build_and_export(tmp_path, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    writeRun(raw / "IVF_2025-02-13_03-28-07.csv", [legacyPost("CLI row")], CORE_COLUMNS)
    db = tmp_path / "dataset.db"
    out = tmp_path / "export.csv"

    assert (
        cli_main(["build", "--raw-dir", str(raw), "--db", str(db), "--workers", "1"])
        == 0
    )
    assert "posts written: 1" in capsys.readouterr().out

    assert cli_main(["export", "--db", str(db), "--out", str(out)]) == 0
    assert "exported 1 rows" in capsys.readouterr().out
    assert out.exists()


def test_build_tags_posts_with_configured_keywords(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    writeRun(
        raw / "IVF_2025-02-13_03-28-07.csv",
        [
            currentPost("Our IVF journey", "abc1"),
            currentPost("Unrelated title", "abc2", text="mentions fertility treatment"),
        ],
        CURRENT_COLUMNS,
    )
    db = tmp_path / "dataset.db"

    stats = buildDataset(
        raw, db, workers=1, keywords=["IVF", "fertility", "ivf journey"]
    )

    assert stats.posts_tagged == 2
    connection = connect(db)
    rows = connection.execute(
        "SELECT post_key, keyword FROM post_topics ORDER BY post_key, keyword"
    ).fetchall()
    connection.close()
    assert [(row["post_key"], row["keyword"]) for row in rows] == [
        ("id:abc1", "IVF"),
        ("id:abc1", "ivf journey"),
        ("id:abc2", "fertility"),
    ]


def test_rebuild_replaces_topics_when_keywords_change(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    writeRun(
        raw / "IVF_2025-02-13_03-28-07.csv",
        [currentPost("Our IVF journey", "abc1")],
        CURRENT_COLUMNS,
    )
    db = tmp_path / "dataset.db"

    buildDataset(raw, db, workers=1, keywords=["IVF"])
    buildDataset(raw, db, workers=1, keywords=["fertility", "pregnancy"])

    connection = connect(db)
    keywords = [
        row["keyword"]
        for row in connection.execute("SELECT keyword FROM post_topics")
    ]
    connection.close()
    assert keywords == []


def test_legacy_upgrade_keeps_topics_on_id_key(tmp_path):
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    current = tmp_path / "current"
    current.mkdir()
    writeRun(
        legacy / "IVF_2025-02-13_03-28-07.csv",
        [legacyPost("IVF journey")],
        CORE_COLUMNS,
    )
    writeRun(
        current / "IVF_2025-02-14_03-28-07.csv",
        [currentPost("IVF journey", "abc1")],
        CURRENT_COLUMNS,
    )
    db = tmp_path / "dataset.db"

    buildDataset(legacy, db, workers=1, keywords=["IVF"])
    upgrade_stats = buildDataset(current, db, workers=1, keywords=["IVF"])

    # The legacy-to-id upgrade writes the tags on the id key, so it counts.
    assert upgrade_stats.posts_tagged == 1
    connection = connect(db)
    posts = [row["post_key"] for row in connection.execute("SELECT post_key FROM posts")]
    tags = [
        (row["post_key"], row["keyword"])
        for row in connection.execute("SELECT post_key, keyword FROM post_topics")
    ]
    connection.close()
    assert posts == ["id:abc1"]
    assert tags == [("id:abc1", "IVF")]


def test_older_fetch_does_not_overwrite_topics(tmp_path):
    newer = tmp_path / "newer"
    newer.mkdir()
    older = tmp_path / "older"
    older.mkdir()
    writeRun(
        newer / "IVF_2025-02-14_03-28-07.csv",
        [currentPost("IVF journey", "abc1")],
        CURRENT_COLUMNS,
    )
    writeRun(
        older / "IVF_2025-02-13_03-28-07.csv",
        [currentPost("IVF journey", "abc1")],
        CURRENT_COLUMNS,
    )
    db = tmp_path / "dataset.db"

    buildDataset(newer, db, workers=1, keywords=["IVF"])
    second_stats = buildDataset(older, db, workers=1, keywords=["TTC"])

    assert second_stats.posts_tagged == 0
    connection = connect(db)
    tags = [row["keyword"] for row in connection.execute("SELECT keyword FROM post_topics")]
    connection.close()
    assert tags == ["IVF"]


def test_older_fetch_matching_keywords_does_not_count_as_tagged(tmp_path):
    # Probe scenario: the first build tags nothing, then an older fetch whose
    # keywords do match must not report a tagged post, because the
    # older-fetch guard skips the row and no tags are written.
    newer = tmp_path / "newer"
    newer.mkdir()
    older = tmp_path / "older"
    older.mkdir()
    writeRun(
        newer / "IVF_2025-02-14_03-28-07.csv",
        [currentPost("IVF journey", "abc1")],
        CURRENT_COLUMNS,
    )
    writeRun(
        older / "IVF_2025-02-13_03-28-07.csv",
        [currentPost("IVF journey", "abc1")],
        CURRENT_COLUMNS,
    )
    db = tmp_path / "dataset.db"

    first_stats = buildDataset(newer, db, workers=1, keywords=["TTC"])
    second_stats = buildDataset(older, db, workers=1, keywords=["IVF"])

    assert first_stats.posts_tagged == 0
    assert second_stats.posts_tagged == 0
    connection = connect(db)
    tags = [
        row["keyword"] for row in connection.execute("SELECT keyword FROM post_topics")
    ]
    connection.close()
    assert tags == []


def test_legacy_row_skipped_for_id_row_does_not_count_as_tagged(tmp_path):
    # A legacy row arriving after its id row exists is skipped by upsertPosts;
    # its matching keywords must not count as tagged.
    current = tmp_path / "current"
    current.mkdir()
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    writeRun(
        current / "IVF_2025-02-14_03-28-07.csv",
        [currentPost("IVF journey", "abc1")],
        CURRENT_COLUMNS,
    )
    writeRun(
        legacy / "IVF_2025-02-13_03-28-07.csv",
        [legacyPost("IVF journey")],
        CORE_COLUMNS,
    )
    db = tmp_path / "dataset.db"

    buildDataset(current, db, workers=1, keywords=["IVF"])
    second_stats = buildDataset(legacy, db, workers=1, keywords=["IVF"])

    assert second_stats.posts_tagged == 0
    connection = connect(db)
    tags = [
        (row["post_key"], row["keyword"])
        for row in connection.execute(
            "SELECT post_key, keyword FROM post_topics ORDER BY keyword"
        )
    ]
    connection.close()
    assert tags == [("id:abc1", "IVF")]


def test_export_includes_semicolon_topics(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    writeRun(
        raw / "IVF_2025-02-13_03-28-07.csv",
        [
            currentPost("alpha beta treatment", "abc1"),
            currentPost("nothing here", "abc2"),
        ],
        CURRENT_COLUMNS,
    )
    db = tmp_path / "dataset.db"
    buildDataset(raw, db, workers=1, keywords=["alpha", "beta"])
    out = tmp_path / "export.csv"

    exportDataset(db, out)

    exported = pd.read_csv(out, keep_default_na=False).set_index("reddit_id")
    assert exported.loc["abc1", "topics"] == "alpha;beta"
    assert exported.loc["abc2", "topics"] == ""


def test_export_succeeds_on_database_without_post_topics(tmp_path):
    # A database created before post_topics existed has only the posts table;
    # export must succeed with an empty topics column instead of failing.
    db = tmp_path / "dataset.db"
    connection = connect(db)
    old_schema = SCHEMA.split("CREATE TABLE IF NOT EXISTS post_topics")[0]
    connection.executescript(old_schema)
    connection.execute(
        "INSERT INTO posts (post_key, natural_key, reddit_id, subreddit, fetched_at,"
        " schema_version, title, created_utc)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "id:abc1",
            naturalKey("Exported title", CREATED_ISO),
            "abc1",
            "IVF",
            "2025-02-13T03:28:07+00:00",
            SCHEMA_VERSION_CURRENT,
            "Exported title",
            CREATED_ISO,
        ),
    )
    connection.commit()
    tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    connection.close()
    assert "posts" in tables
    assert "post_topics" not in tables

    out = tmp_path / "export.csv"
    rows = exportDataset(db, out)

    assert rows == 1
    exported = pd.read_csv(out, keep_default_na=False)
    assert list(exported.columns) == list(EXPORT_COLUMNS)
    assert exported.loc[0, "reddit_id"] == "abc1"
    assert exported.loc[0, "topics"] == ""


def test_cli_build_uses_keywords_file(tmp_path, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    writeRun(
        raw / "IVF_2025-02-13_03-28-07.csv",
        [currentPost("Our IVF journey", "abc1")],
        CURRENT_COLUMNS,
    )
    keywords = tmp_path / "keywords.txt"
    keywords.write_text("IVF\nTTC\n", encoding="utf-8")
    db = tmp_path / "dataset.db"

    code = cli_main(
        [
            "build",
            "--raw-dir",
            str(raw),
            "--db",
            str(db),
            "--workers",
            "1",
            "--keywords",
            str(keywords),
        ]
    )

    assert code == 0
    assert "posts tagged: 1" in capsys.readouterr().out
    connection = connect(db)
    tags = [row["keyword"] for row in connection.execute("SELECT keyword FROM post_topics")]
    connection.close()
    assert tags == ["IVF"]


def test_cli_build_missing_keywords_file_returns_error(tmp_path, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    missing = tmp_path / "missing.txt"

    code = cli_main(
        [
            "build",
            "--raw-dir",
            str(raw),
            "--db",
            str(tmp_path / "dataset.db"),
            "--workers",
            "1",
            "--keywords",
            str(missing),
        ]
    )

    assert code == 1
    assert "error:" in capsys.readouterr().err
