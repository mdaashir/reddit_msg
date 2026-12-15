"""Write fetched posts as raw run CSVs that the dataset build consumes."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from fetch import InvalidSubredditError, buildRedditClient, fetchWithRetry

LOGGER = logging.getLogger(__name__)

RUN_COLUMNS = (
    "Id",
    "Author",
    "Title",
    "Text",
    "Score",
    "Num_Comments",
    "Timestamp",
)


@dataclass
class IngestStats:
    runs_written: int = 0
    posts_written: int = 0
    subreddits_skipped: int = 0


def parseSince(value):
    if value is None:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def filterSince(posts, since):
    if since is None:
        return posts
    return [
        post for post in posts if datetime.fromisoformat(post["Timestamp"]) >= since
    ]


def writeRun(out_dir, subreddit, sort, posts, fetched_at=None):
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    fetched = fetched_at or datetime.now(timezone.utc)
    while True:
        stamp = fetched.strftime("%Y-%m-%d_%H-%M-%S")
        path = directory / f"{subreddit}_[{sort}]_{stamp}.csv"
        if not path.exists():
            break
        fetched += timedelta(seconds=1)
    pd.DataFrame(posts, columns=list(RUN_COLUMNS)).to_csv(
        path, index=False, encoding="utf-8"
    )
    return path


def ingestSubreddits(
    subreddits,
    out_dir,
    sort="top",
    limit=None,
    since=None,
    pause=0.0,
    retries=3,
    reddit=None,
    sleep=time.sleep,
):
    client = reddit if reddit is not None else buildRedditClient()
    stats = IngestStats()
    for name in subreddits:
        try:
            posts = fetchWithRetry(
                client, name, sort=sort, limit=limit, retries=retries, sleep=sleep
            )
        except InvalidSubredditError as error:
            LOGGER.error("Skipping r/%s: %s", name, error)
            stats.subreddits_skipped += 1
            continue
        except Exception as error:
            LOGGER.error("Skipping r/%s after fetch failure: %s", name, error)
            stats.subreddits_skipped += 1
            continue
        try:
            posts = filterSince(posts, since)
            if not posts:
                LOGGER.info("No posts for r/%s (%s) to write", name, sort)
                continue
            path = writeRun(out_dir, name, sort, posts)
        except Exception as error:
            LOGGER.error("Skipping r/%s after write failure: %s", name, error)
            stats.subreddits_skipped += 1
            continue
        stats.runs_written += 1
        stats.posts_written += len(posts)
        LOGGER.info("Wrote %d posts to %s", len(posts), path)
        if pause:
            sleep(pause)
    return stats
