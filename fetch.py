"""Fetch Reddit posts with transient-error retries and backoff."""

from __future__ import annotations

import logging
import os
import random
import time
from datetime import datetime, timezone

import praw
import prawcore

LOGGER = logging.getLogger(__name__)

SORT_CHOICES = ("top", "new", "hot")
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


class InvalidSubredditError(Exception):
    """Raised when a subreddit does not exist or is not accessible."""


class FetchFailedError(Exception):
    """Raised when transient failures exhaust the configured retries."""


def buildRedditClient():
    credentials = {
        "CLIENT_ID": os.getenv("CLIENT_ID"),
        "CLIENT_SECRET": os.getenv("CLIENT_SECRET"),
        "USER_AGENT": os.getenv("USER_AGENT"),
    }
    missing = [name for name, value in credentials.items() if not value]
    if missing:
        raise ValueError(
            f"Missing Reddit credentials in environment: {', '.join(missing)}"
        )
    return praw.Reddit(
        client_id=credentials["CLIENT_ID"],
        client_secret=credentials["CLIENT_SECRET"],
        user_agent=credentials["USER_AGENT"],
    )


def fetchPosts(reddit, subreddit_name, sort="top", limit=None):
    if sort not in SORT_CHOICES:
        raise ValueError(f"Unsupported sort order: {sort}")
    listing = getattr(reddit.subreddit(subreddit_name), sort)(limit=limit)
    posts = []
    seen = set()
    for post in listing:
        if post.id in seen:
            continue
        seen.add(post.id)
        author = getattr(post, "author", None)
        created = datetime.fromtimestamp(post.created_utc, tz=timezone.utc)
        posts.append(
            {
                "Id": post.id,
                "Author": author.name if author is not None else None,
                "Title": post.title,
                "Text": post.selftext or "",
                "Score": post.score,
                "Num_Comments": post.num_comments,
                "Timestamp": created.isoformat(),
            }
        )
    return posts


def _statusCode(error):
    response = getattr(error, "response", None)
    return getattr(response, "status_code", None)


def isInvalidSubreddit(error):
    return _statusCode(error) == 404 or isinstance(error, prawcore.exceptions.NotFound)


def isTransient(error):
    status = _statusCode(error)
    if status is not None:
        return status in RETRYABLE_STATUS or status >= 500
    return isinstance(
        error,
        (ConnectionError, TimeoutError, prawcore.exceptions.RequestException),
    )


def fetchWithRetry(
    reddit,
    subreddit_name,
    sort="top",
    limit=None,
    retries=3,
    base_delay=2.0,
    sleep=time.sleep,
    jitter=random.random,
):
    attempts = max(1, retries)
    attempt = 0
    while True:
        attempt += 1
        try:
            return fetchPosts(reddit, subreddit_name, sort=sort, limit=limit)
        except Exception as error:
            if isInvalidSubreddit(error):
                raise InvalidSubredditError(
                    f"r/{subreddit_name} was not found"
                ) from error
            if not isTransient(error):
                raise
            if attempt >= attempts:
                raise FetchFailedError(
                    f"Failed to fetch r/{subreddit_name} after {attempts} attempts: {error}"
                ) from error
            delay = base_delay * (2 ** (attempt - 1)) * (0.5 + jitter() * 0.5)
            LOGGER.warning(
                "Transient error for r/%s (attempt %d/%d): %s; retrying in %.1fs",
                subreddit_name,
                attempt,
                attempts,
                error,
                delay,
            )
            sleep(delay)
