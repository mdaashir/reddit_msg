import logging
from datetime import datetime, timezone

import pandas as pd
import pytest

import cli
import ingest
from dataset import parseRunFilename, readRun
from ingest import (
    RUN_COLUMNS,
    filterSince,
    ingestSubreddits,
    parseSince,
    writeRun,
)


class FakeResponse:
    def __init__(self, status_code):
        self.status_code = status_code


class FakeHTTPError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.response = FakeResponse(status_code)


class FakeAuthor:
    def __init__(self, name):
        self.name = name


class FakePost:
    def __init__(self, post_id, created_utc=1700000000.0, author="alice"):
        self.id = post_id
        self.author = FakeAuthor(author) if author is not None else None
        self.title = f"Title {post_id}"
        self.selftext = "Some body text"
        self.score = 10
        self.num_comments = 2
        self.created_utc = created_utc


class FakeLister:
    def __init__(self, outcome):
        self.outcome = outcome
        self.calls = 0

    def __call__(self, limit=None):
        self.calls += 1
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


class FakeSubreddit:
    def __init__(self, outcome):
        self.top = FakeLister(outcome)
        self.new = FakeLister(outcome)
        self.hot = FakeLister(outcome)


class FakeReddit:
    def __init__(self, mapping):
        self.mapping = mapping

    def subreddit(self, name):
        return self.mapping[name]


def runPost(post_id, timestamp="2023-01-10T16:52:43+00:00"):
    return {
        "Id": post_id,
        "Author": "alice",
        "Title": "Title with words",
        "Text": "Some body text",
        "Score": 10,
        "Num_Comments": 2,
        "Timestamp": timestamp,
    }


def test_write_run_round_trips_through_dataset_parser(tmp_path):
    fetched = datetime(2025, 2, 13, 10, 14, 46, tzinfo=timezone.utc)

    path = writeRun(tmp_path, "IVF", "top", [runPost("abc1")], fetched_at=fetched)

    assert path.name == "IVF_[top]_2025-02-13_10-14-46.csv"
    assert list(pd.read_csv(path).columns) == list(RUN_COLUMNS)

    provenance = parseRunFilename(path)
    assert provenance.subreddit == "IVF"
    assert provenance.post_type == "top"
    assert provenance.fetched_at == "2025-02-13T10:14:46+00:00"

    rows, skipped = readRun(path)
    assert skipped == 0
    assert len(rows) == 1
    row = rows[0]
    assert row["post_key"] == "id:abc1"
    assert row["subreddit"] == "IVF"
    assert row["created_utc"] == "2023-01-10T16:52:43+00:00"
    assert row["processed_title"] == "title with words"


def test_write_run_does_not_overwrite_same_second(tmp_path):
    fetched = datetime(2025, 2, 13, 10, 14, 46, tzinfo=timezone.utc)

    first = writeRun(tmp_path, "IVF", "top", [runPost("first")], fetched_at=fetched)
    second = writeRun(tmp_path, "IVF", "top", [runPost("second")], fetched_at=fetched)

    assert first != second
    assert first.name == "IVF_[top]_2025-02-13_10-14-46.csv"
    assert second.name == "IVF_[top]_2025-02-13_10-14-47.csv"
    assert parseRunFilename(second).fetched_at == "2025-02-13T10:14:47+00:00"
    assert len(list(tmp_path.glob("IVF_*.csv"))) == 2
    assert pd.read_csv(first).loc[0, "Id"] == "first"
    assert pd.read_csv(second).loc[0, "Id"] == "second"

    # A third write at the original instant advances past both taken stamps.
    third = writeRun(tmp_path, "IVF", "top", [runPost("third")], fetched_at=fetched)
    assert third.name == "IVF_[top]_2025-02-13_10-14-48.csv"
    assert pd.read_csv(third).loc[0, "Id"] == "third"


def test_parse_since_defaults_to_utc():
    since = parseSince("2024-03-01")

    assert since == datetime(2024, 3, 1, tzinfo=timezone.utc)
    assert parseSince(None) is None


def test_filter_since_uses_timestamp():
    posts = [
        {"Timestamp": "2024-01-01T00:00:00+00:00"},
        {"Timestamp": "2024-06-01T00:00:00+00:00"},
    ]

    kept = filterSince(posts, parseSince("2024-03-01"))

    assert [post["Timestamp"] for post in kept] == ["2024-06-01T00:00:00+00:00"]
    assert filterSince(posts, None) == posts


def test_ingest_skips_invalid_subreddit_and_continues(tmp_path):
    reddit = FakeReddit(
        {
            "Bad": FakeSubreddit(FakeHTTPError(404)),
            "Good": FakeSubreddit([FakePost("p1")]),
        }
    )
    sleeps = []

    stats = ingestSubreddits(
        ["Bad", "Good"],
        tmp_path,
        sort="top",
        limit=5,
        reddit=reddit,
        sleep=sleeps.append,
    )

    assert stats.subreddits_skipped == 1
    assert stats.runs_written == 1
    assert stats.posts_written == 1
    assert len(list(tmp_path.glob("Good_*.csv"))) == 1
    assert not list(tmp_path.glob("Bad_*.csv"))


def test_ingest_applies_since_before_writing(tmp_path):
    reddit = FakeReddit(
        {
            "Good": FakeSubreddit(
                [
                    FakePost("old", created_utc=1672531200.0),
                    FakePost("new", created_utc=1717200000.0),
                ]
            )
        }
    )

    stats = ingestSubreddits(
        ["Good"],
        tmp_path,
        since=parseSince("2024-03-01"),
        reddit=reddit,
        sleep=lambda seconds: None,
    )

    assert stats.posts_written == 1
    written = list(tmp_path.glob("Good_*.csv"))
    assert len(written) == 1
    assert pd.read_csv(written[0]).loc[0, "Id"] == "new"


def test_ingest_pauses_between_runs(tmp_path):
    reddit = FakeReddit(
        {
            "One": FakeSubreddit([FakePost("p1")]),
            "Two": FakeSubreddit([FakePost("p2")]),
        }
    )
    sleeps = []

    ingestSubreddits(
        ["One", "Two"],
        tmp_path,
        pause=1.5,
        reddit=reddit,
        sleep=sleeps.append,
    )

    assert sleeps == [1.5, 1.5]


def test_cli_ingest_writes_run(tmp_path, monkeypatch, capsys):
    reddit = FakeReddit({"IVF": FakeSubreddit([FakePost("p1")])})
    monkeypatch.setattr(ingest, "buildRedditClient", lambda: reddit)
    subreddits = tmp_path / "subreddits.txt"
    subreddits.write_text("IVF\n", encoding="utf-8")
    out = tmp_path / "raw"

    code = cli.main(
        [
            "ingest",
            "--subreddits",
            str(subreddits),
            "--out-dir",
            str(out),
            "--limit",
            "5",
            "--pause",
            "0",
        ]
    )

    assert code == 0
    assert "posts written: 1" in capsys.readouterr().out
    assert len(list(out.glob("IVF_*.csv"))) == 1


def test_ingest_continues_when_write_run_raises(tmp_path, monkeypatch, caplog):
    reddit = FakeReddit(
        {
            "One": FakeSubreddit([FakePost("p1")]),
            "Two": FakeSubreddit([FakePost("p2")]),
        }
    )
    real_write_run = ingest.writeRun

    def flaky_write_run(out_dir, subreddit, sort, posts, fetched_at=None):
        if subreddit == "One":
            raise OSError("disk full")
        return real_write_run(out_dir, subreddit, sort, posts, fetched_at=fetched_at)

    monkeypatch.setattr(ingest, "writeRun", flaky_write_run)

    with caplog.at_level(logging.ERROR, logger="ingest"):
        stats = ingestSubreddits(
            ["One", "Two"],
            tmp_path,
            sort="top",
            limit=5,
            reddit=reddit,
            sleep=lambda seconds: None,
        )

    assert stats.runs_written == 1
    assert stats.posts_written == 1
    assert stats.subreddits_skipped == 1
    assert "r/One" in caplog.text
    assert not list(tmp_path.glob("One_*.csv"))
    assert len(list(tmp_path.glob("Two_*.csv"))) == 1


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--limit", "0"],
        ["--retries", "0"],
        ["--pause", "-1"],
    ],
)
def test_cli_ingest_rejects_invalid_numeric_flags(extra_args):
    with pytest.raises(SystemExit) as error:
        cli.main(["ingest", *extra_args])

    assert error.value.code == 2


def test_cli_ingest_returns_error_when_all_subreddits_fail(tmp_path, monkeypatch, capsys):
    reddit = FakeReddit({"Bad": FakeSubreddit(FakeHTTPError(404))})
    monkeypatch.setattr(ingest, "buildRedditClient", lambda: reddit)
    subreddits = tmp_path / "subreddits.txt"
    subreddits.write_text("Bad\n", encoding="utf-8")
    out = tmp_path / "raw"

    code = cli.main(
        [
            "ingest",
            "--subreddits",
            str(subreddits),
            "--out-dir",
            str(out),
            "--pause",
            "0",
        ]
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "runs written: 0" in captured.out
    assert "error:" in captured.err
    assert not out.exists() or not list(out.glob("*.csv"))


def test_cli_ingest_missing_subreddits_file_returns_error(tmp_path, capsys):
    missing = tmp_path / "missing.txt"
    out = tmp_path / "raw"

    code = cli.main(
        ["ingest", "--subreddits", str(missing), "--out-dir", str(out), "--pause", "0"]
    )

    captured = capsys.readouterr()
    assert code == 1
    assert "error:" in captured.err
    assert str(missing) in captured.err or "missing.txt" in captured.err


def test_cli_ingest_rejects_invalid_config(tmp_path, capsys):
    subreddits = tmp_path / "subreddits.txt"
    subreddits.write_text("high-risk pregnancy\n", encoding="utf-8")
    out = tmp_path / "raw"

    code = cli.main(
        ["ingest", "--subreddits", str(subreddits), "--out-dir", str(out)]
    )

    assert code == 1
    assert "invalid subreddit" in capsys.readouterr().err
    assert not out.exists()
