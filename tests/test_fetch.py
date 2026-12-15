import types

import praw
import pytest

from fetch import (
    FetchFailedError,
    InvalidSubredditError,
    buildRedditClient,
    fetchPosts,
    fetchWithRetry,
    isTransient,
)


class FakeResponse:
    def __init__(self, status_code):
        self.status_code = status_code


class FakeHTTPError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.response = FakeResponse(status_code)


class FakePost:
    def __init__(
        self,
        post_id,
        created_utc=1700000000.0,
        author="user",
        title=None,
        selftext="body",
        score=5,
        num_comments=1,
    ):
        self.id = post_id
        self.author = types.SimpleNamespace(name=author) if author is not None else None
        self.title = title if title is not None else f"Title {post_id}"
        self.selftext = selftext
        self.score = score
        self.num_comments = num_comments
        self.created_utc = created_utc


class FakeLister:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, limit=None):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeSubreddit:
    def __init__(self, outcomes):
        self.top = FakeLister(outcomes)
        self.new = FakeLister(outcomes)
        self.hot = FakeLister(outcomes)


class FakeReddit:
    def __init__(self, mapping):
        self.mapping = mapping

    def subreddit(self, name):
        return self.mapping[name]


def test_fetch_posts_maps_fields_and_dedupes():
    listing = [FakePost("a"), FakePost("b", author=None), FakePost("a")]
    reddit = FakeReddit({"IVF": FakeSubreddit([listing])})

    posts = fetchPosts(reddit, "IVF", sort="top", limit=10)

    assert [post["Id"] for post in posts] == ["a", "b"]
    assert posts[0]["Author"] == "user"
    assert posts[1]["Author"] is None
    assert posts[0]["Title"] == "Title a"
    assert posts[0]["Text"] == "body"
    assert posts[0]["Score"] == 5
    assert posts[0]["Num_Comments"] == 1
    assert posts[0]["Timestamp"] == "2023-11-14T22:13:20+00:00"


def test_fetch_posts_dispatches_requested_sort():
    subreddit = FakeSubreddit([[FakePost("a")]])
    reddit = FakeReddit({"IVF": subreddit})

    fetchPosts(reddit, "IVF", sort="new", limit=3)

    assert subreddit.new.calls == 1
    assert subreddit.top.calls == 0


def test_fetch_posts_rejects_unknown_sort():
    reddit = FakeReddit({})

    with pytest.raises(ValueError):
        fetchPosts(reddit, "IVF", sort="controversial")


def test_fetch_retries_transient_errors_with_backoff():
    subreddit = FakeSubreddit(
        [ConnectionError("boom"), FakeHTTPError(503), [FakePost("a")]]
    )
    reddit = FakeReddit({"IVF": subreddit})
    sleeps = []

    posts = fetchWithRetry(
        reddit,
        "IVF",
        retries=3,
        base_delay=2.0,
        sleep=sleeps.append,
        jitter=lambda: 1.0,
    )

    assert [post["Id"] for post in posts] == ["a"]
    assert subreddit.top.calls == 3
    assert sleeps == [2.0, 4.0]


def test_fetch_gives_up_after_retries():
    subreddit = FakeSubreddit([ConnectionError("boom")] * 3)
    reddit = FakeReddit({"IVF": subreddit})
    sleeps = []

    with pytest.raises(FetchFailedError):
        fetchWithRetry(
            reddit,
            "IVF",
            retries=3,
            base_delay=2.0,
            sleep=sleeps.append,
            jitter=lambda: 1.0,
        )

    assert subreddit.top.calls == 3
    assert len(sleeps) == 2


def test_fetch_with_zero_retries_makes_one_attempt():
    subreddit = FakeSubreddit([ConnectionError("boom")] * 3)
    reddit = FakeReddit({"IVF": subreddit})
    sleeps = []

    with pytest.raises(FetchFailedError) as error:
        fetchWithRetry(
            reddit,
            "IVF",
            retries=0,
            base_delay=2.0,
            sleep=sleeps.append,
            jitter=lambda: 1.0,
        )

    assert subreddit.top.calls == 1
    assert sleeps == []
    assert "0 attempts" not in str(error.value)
    assert "after 1 attempts" in str(error.value)


def test_fetch_does_not_retry_missing_subreddit():
    subreddit = FakeSubreddit([FakeHTTPError(404)])
    reddit = FakeReddit({"IVF": subreddit})
    sleeps = []

    with pytest.raises(InvalidSubredditError):
        fetchWithRetry(reddit, "IVF", retries=3, sleep=sleeps.append)

    assert subreddit.top.calls == 1
    assert sleeps == []


def test_fetch_does_not_retry_forbidden():
    subreddit = FakeSubreddit([FakeHTTPError(403)])
    reddit = FakeReddit({"IVF": subreddit})
    sleeps = []

    with pytest.raises(FakeHTTPError):
        fetchWithRetry(reddit, "IVF", retries=3, sleep=sleeps.append)

    assert subreddit.top.calls == 1
    assert sleeps == []


def test_fetch_returns_empty_listing_without_retry():
    subreddit = FakeSubreddit([[]])
    reddit = FakeReddit({"IVF": subreddit})

    assert fetchWithRetry(reddit, "IVF", retries=3) == []
    assert subreddit.top.calls == 1


@pytest.mark.parametrize(
    "error, expected",
    [
        (FakeHTTPError(429), True),
        (FakeHTTPError(500), True),
        (FakeHTTPError(503), True),
        (FakeHTTPError(403), False),
        (FakeHTTPError(404), False),
        (ConnectionError("x"), True),
        (TimeoutError("x"), True),
        (ValueError("x"), False),
    ],
)
def test_is_transient_classification(error, expected):
    assert isTransient(error) is expected


def test_build_client_requires_credentials(monkeypatch):
    for name in ("CLIENT_ID", "CLIENT_SECRET", "USER_AGENT"):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValueError) as error:
        buildRedditClient()

    assert "CLIENT_ID" in str(error.value)


def test_build_client_uses_environment(monkeypatch):
    monkeypatch.setenv("CLIENT_ID", "id")
    monkeypatch.setenv("CLIENT_SECRET", "secret")
    monkeypatch.setenv("USER_AGENT", "agent/1.0")

    client = buildRedditClient()

    assert isinstance(client, praw.Reddit)
