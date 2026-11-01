"""Normalize raw Reddit scrape runs into one reproducible dataset."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from utils import preprocessText, sentimentComponents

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


SENTIMENT_NAMES = ("neg", "neu", "pos", "compound")

REQUIRED_RAW_COLUMNS = ("Title", "Timestamp")


def _cleanText(value):
    # Trimmed string, or None when the value is empty.
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def _toInteger(value):
    text = _cleanText(value)
    if text is None:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _toIsoTimestamp(value):
    text = _cleanText(value)
    if text is None:
        return None
    parsed = pd.to_datetime(text, errors="coerce", utc=True)
    if pd.isna(parsed):
        return None
    return parsed.isoformat()


def _readFrame(path):
    try:
        return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    except UnicodeDecodeError:
        LOGGER.warning("Replacing undecodable bytes while reading %s", Path(path).name)
        return pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8",
            encoding_errors="replace",
        )


def readRun(path):
    # Reads one raw run and returns normalized rows plus a skipped-row count.
    frame = _readFrame(path)
    provenance = parseRunFilename(path)
    missing = [column for column in REQUIRED_RAW_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{Path(path).name} is missing required columns: {', '.join(missing)}"
        )
    schema_version = (
        SCHEMA_VERSION_CURRENT if "Id" in frame.columns else SCHEMA_VERSION_LEGACY
    )
    rows = []
    skipped = 0
    for record in frame.to_dict("records"):
        row = normalizeRecord(record, provenance, Path(path).name, schema_version)
        if row is None:
            skipped += 1
            continue
        rows.append(row)
    return rows, skipped


def normalizeRecord(record, provenance, source_file, schema_version):
    # Maps one raw record onto the canonical schema; stored derived fields are ignored.
    title = _cleanText(record.get("Title"))
    created_utc = _toIsoTimestamp(record.get("Timestamp"))
    if not title or not created_utc:
        return None
    selftext = _cleanText(record.get("Text"))
    author = _cleanText(record.get("Author"))
    reddit_id = _cleanText(record.get("Id"))
    natural_key = naturalKey(title, created_utc, author)
    processed_title = preprocessText(title)
    processed_text = preprocessText(selftext) if selftext else None
    title_sentiment = sentimentComponents(processed_title) or {}
    text_sentiment = sentimentComponents(processed_text) or {}
    row = {
        "post_key": postKey(reddit_id, natural_key),
        "natural_key": natural_key,
        "reddit_id": reddit_id,
        "subreddit": provenance.subreddit,
        "post_type": provenance.post_type,
        "fetched_at": provenance.fetched_at,
        "schema_version": schema_version,
        "source_file": source_file,
        "author": author,
        "title": title,
        "selftext": selftext,
        "score": _toInteger(record.get("Score")),
        "num_comments": _toInteger(record.get("Num_Comments")),
        "created_utc": created_utc,
        "processed_title": processed_title,
        "processed_text": processed_text,
    }
    for name in SENTIMENT_NAMES:
        row[f"title_{name}"] = title_sentiment.get(name)
        row[f"text_{name}"] = text_sentiment.get(name)
    return row
