"""Normalize raw Reddit scrape runs into one reproducible dataset."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from config import loadKeywords
from topics import compileTopics, matchTopics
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


def naturalKey(title, created_utc):
    # Identity that survives schema changes and re-scrapes without a Reddit id.
    # Author is excluded because older runs never stored it.
    parts = [title or "", created_utc or ""]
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
    natural_key = naturalKey(title, created_utc)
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


POST_FIELDS = (
    "post_key",
    "natural_key",
    "reddit_id",
    "subreddit",
    "post_type",
    "fetched_at",
    "schema_version",
    "source_file",
    "author",
    "title",
    "selftext",
    "score",
    "num_comments",
    "created_utc",
    "processed_title",
    "processed_text",
    "title_neg",
    "title_neu",
    "title_pos",
    "title_compound",
    "text_neg",
    "text_neu",
    "text_pos",
    "text_compound",
)

EXPORT_COLUMNS = (
    "post_key",
    "reddit_id",
    "subreddit",
    "post_type",
    "fetched_at",
    "schema_version",
    "source_file",
    "author",
    "title",
    "selftext",
    "score",
    "num_comments",
    "created_utc",
    "processed_title",
    "processed_text",
    "title_neg",
    "title_neu",
    "title_pos",
    "title_compound",
    "text_neg",
    "text_neu",
    "text_pos",
    "text_compound",
    "topics",
)

POST_EXPORT_COLUMNS = tuple(
    column for column in EXPORT_COLUMNS if column != "topics"
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS posts (
    post_key TEXT PRIMARY KEY,
    natural_key TEXT NOT NULL,
    reddit_id TEXT,
    subreddit TEXT NOT NULL,
    post_type TEXT,
    fetched_at TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    source_file TEXT,
    author TEXT,
    title TEXT NOT NULL,
    selftext TEXT,
    score INTEGER,
    num_comments INTEGER,
    created_utc TEXT NOT NULL,
    processed_title TEXT,
    processed_text TEXT,
    title_neg REAL,
    title_neu REAL,
    title_pos REAL,
    title_compound REAL,
    text_neg REAL,
    text_neu REAL,
    text_pos REAL,
    text_compound REAL
);
CREATE INDEX IF NOT EXISTS idx_posts_natural_key ON posts(natural_key);
CREATE INDEX IF NOT EXISTS idx_posts_subreddit ON posts(subreddit);
CREATE INDEX IF NOT EXISTS idx_posts_created_utc ON posts(created_utc);
CREATE TABLE IF NOT EXISTS post_topics (
    post_key TEXT NOT NULL REFERENCES posts(post_key) ON DELETE CASCADE,
    keyword TEXT NOT NULL,
    PRIMARY KEY (post_key, keyword)
);
CREATE INDEX IF NOT EXISTS idx_post_topics_keyword ON post_topics(keyword);
"""

UPDATED_FIELDS = ", ".join(
    f"{field}=excluded.{field}" for field in POST_FIELDS if field != "post_key"
)

INSERT_SQL = (
    f"INSERT INTO posts ({', '.join(POST_FIELDS)}) "
    f"VALUES ({', '.join(':' + field for field in POST_FIELDS)}) "
    f"ON CONFLICT(post_key) DO UPDATE SET {UPDATED_FIELDS} "
    "WHERE excluded.fetched_at >= posts.fetched_at"
)


@dataclass
class BuildStats:
    files_read: int = 0
    files_skipped: int = 0
    records_read: int = 0
    records_skipped: int = 0
    duplicates_dropped: int = 0
    legacy_posts: int = 0
    current_posts: int = 0
    rows_written: int = 0
    rows_in_database: int = 0
    posts_tagged: int = 0


def iterRunFiles(raw_dir):
    # Deterministic order keeps rebuilds reproducible.
    return sorted(Path(raw_dir).glob("*.csv"), key=lambda path: path.name)


def _prefer(candidate, existing):
    # Prefers rows that carry a Reddit id, then the freshest fetch, then real text.
    candidate_has_id = candidate["reddit_id"] is not None
    existing_has_id = existing["reddit_id"] is not None
    if candidate_has_id != existing_has_id:
        return candidate_has_id
    if candidate["fetched_at"] != existing["fetched_at"]:
        return candidate["fetched_at"] > existing["fetched_at"]
    if bool(candidate["selftext"]) != bool(existing["selftext"]):
        return bool(candidate["selftext"])
    return False


def deduplicate(rows):
    # One row per post, matched across runs and across schema generations.
    chosen = {}
    for row in rows:
        key = row["natural_key"]
        existing = chosen.get(key)
        if existing is None or _prefer(row, existing):
            chosen[key] = row
    return chosen


def connect(db_path):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initSchema(connection):
    connection.executescript(SCHEMA)
    connection.commit()


def upsertPosts(connection, rows, row_topics=None):
    # Keeps exactly one row per post and replaces legacy rows once an id arrives.
    # Returns the number of posts whose topics were actually written: rows
    # skipped by either continue guard below never reach the write, so they
    # must not count as tagged.
    topics = row_topics or {}
    posts_tagged = 0
    for row in rows:
        if row["reddit_id"] is not None:
            connection.execute(
                "DELETE FROM posts WHERE natural_key = ? AND post_key LIKE 'legacy:%'",
                (row["natural_key"],),
            )
        elif connection.execute(
            "SELECT 1 FROM posts WHERE natural_key = ? "
            "AND post_key LIKE 'id:%' LIMIT 1",
            (row["natural_key"],),
        ).fetchone():
            continue
        cursor = connection.execute(INSERT_SQL, row)
        if cursor.rowcount == 0:
            continue
        connection.execute(
            "DELETE FROM post_topics WHERE post_key = ?", (row["post_key"],)
        )
        for keyword in topics.get(row["post_key"], ()):
            connection.execute(
                "INSERT OR IGNORE INTO post_topics (post_key, keyword) VALUES (?, ?)",
                (row["post_key"], keyword),
            )
        if topics.get(row["post_key"]):
            posts_tagged += 1
    connection.commit()
    return posts_tagged


def _readRunTask(path):
    try:
        run_rows, skipped = readRun(path)
    except ValueError as error:
        return path, None, 0, str(error)
    return path, run_rows, skipped, None


def _collectRuns(paths, workers):
    if workers <= 1 or len(paths) <= 1:
        return [_readRunTask(path) for path in paths]
    with ProcessPoolExecutor(max_workers=min(workers, len(paths))) as pool:
        return list(pool.map(_readRunTask, paths))


def buildDataset(raw_dir, db_path, workers=None, keywords=None):
    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    if keywords is None:
        keywords = loadKeywords()
    stats = BuildStats()
    rows = []
    for path, run_rows, skipped, error in _collectRuns(iterRunFiles(raw_dir), workers):
        if error is not None:
            LOGGER.error("Skipping %s: %s", path.name, error)
            stats.files_skipped += 1
            continue
        stats.files_read += 1
        stats.records_read += len(run_rows) + skipped
        stats.records_skipped += skipped
        rows.extend(run_rows)

    chosen = deduplicate(rows)
    stats.duplicates_dropped = len(rows) - len(chosen)
    unique_rows = list(chosen.values())
    stats.rows_written = len(unique_rows)
    stats.legacy_posts = sum(
        1 for row in unique_rows if row["schema_version"] == SCHEMA_VERSION_LEGACY
    )
    stats.current_posts = len(unique_rows) - stats.legacy_posts

    compiled = compileTopics(keywords)
    row_topics = {}
    for row in unique_rows:
        text = " ".join(
            part for part in (row["processed_title"], row["processed_text"]) if part
        )
        row_topics[row["post_key"]] = matchTopics(text, compiled)

    connection = connect(db_path)
    try:
        initSchema(connection)
        stats.posts_tagged = upsertPosts(connection, unique_rows, row_topics)
        stats.rows_in_database = connection.execute(
            "SELECT COUNT(*) FROM posts"
        ).fetchone()[0]
    finally:
        connection.close()
    return stats


def exportDataset(db_path, out_path, include_author=True):
    columns = [c for c in POST_EXPORT_COLUMNS if include_author or c != "author"]
    connection = connect(db_path)
    try:
        frame = pd.read_sql_query(
            f"SELECT {', '.join(columns)} FROM posts ORDER BY created_utc, post_key",
            connection,
        )
        # Databases created before post_topics existed have no such table;
        # create it narrowly (same definition as in SCHEMA) so the export
        # below yields an empty topics column instead of failing. Running
        # this after the posts query keeps a missing-posts database an error.
        connection.execute(
            "CREATE TABLE IF NOT EXISTS post_topics ("
            "post_key TEXT NOT NULL REFERENCES posts(post_key) ON DELETE CASCADE, "
            "keyword TEXT NOT NULL, "
            "PRIMARY KEY (post_key, keyword))"
        )
        connection.commit()
        topic_rows = pd.read_sql_query(
            "SELECT post_key, keyword FROM post_topics "
            "ORDER BY post_key, keyword",
            connection,
        )
    finally:
        connection.close()
    if topic_rows.empty:
        frame["topics"] = ""
    else:
        grouped = topic_rows.groupby("post_key")["keyword"].apply(";".join)
        frame["topics"] = frame["post_key"].map(grouped).fillna("")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False, encoding="utf-8")
    return len(frame)
