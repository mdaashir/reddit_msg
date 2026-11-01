"""Normalize raw Reddit scrape runs into one reproducible dataset."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

LOGGER = logging.getLogger(__name__)

SCHEMA_VERSION_LEGACY = 1
SCHEMA_VERSION_CURRENT = 2

_RUN_STEM = re.compile(
    r"^(?P<subreddit>.+?)(?:_\[(?P<post_type>top|new|hot)\])?"
    r"_(?P<timestamp>\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RunProvenance:
    subreddit: str
    post_type: str | None
    fetched_at: str


def parseRunFilename(path):
    # Reads subreddit, post type and fetch time from the raw run filename.
    stem = Path(path).stem
    match = _RUN_STEM.match(stem)
    if match is None:
        raise ValueError(f"Unrecognized run filename: {Path(path).name}")
    subreddit = match.group("subreddit").strip()
    if not subreddit:
        raise ValueError(f"Missing subreddit in run filename: {Path(path).name}")
    post_type = (match.group("post_type") or "").lower() or None
    fetched = datetime.strptime(match.group("timestamp"), "%Y-%m-%d_%H-%M-%S")
    fetched_at = fetched.replace(tzinfo=timezone.utc).isoformat()
    return RunProvenance(subreddit=subreddit, post_type=post_type, fetched_at=fetched_at)


def naturalKey(title, created_utc, author):
    # Identity that survives schema changes and re-scrapes without a Reddit id.
    parts = [title or "", created_utc or "", author or ""]
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()


def postKey(reddit_id, natural_key):
    # Prefers the Reddit id and falls back to the natural key when none was stored.
    identifier = (reddit_id or "").strip()
    if identifier:
        return f"id:{identifier}"
    return f"legacy:{natural_key}"
