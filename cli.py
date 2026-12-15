"""Command line entry point for building and exporting the dataset."""

from __future__ import annotations

import argparse
import logging
import sys

from config import (
    DEFAULT_KEYWORDS,
    DEFAULT_SUBREDDITS,
    loadKeywords,
    loadSubreddits,
)
from dataset import buildDataset, exportDataset
from dotenv import load_dotenv
from fetch import SORT_CHOICES
from ingest import ingestSubreddits, parseSince

DEFAULT_RAW_DIR = "output"
DEFAULT_DB = "dataset.db"
DEFAULT_EXPORT = "final_output_processed.csv"


def _positiveInt(value):
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"value must be at least 1: {value!r}")
    return number


def _nonNegativeFloat(value):
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid float value: {value!r}") from None
    if number < 0:
        raise argparse.ArgumentTypeError(f"value must be at least 0: {value!r}")
    return number


def _ingestCommand(args):
    load_dotenv()
    try:
        subreddits = loadSubreddits(args.subreddits)
        since = parseSince(args.since)
        stats = ingestSubreddits(
            subreddits,
            args.out_dir,
            sort=args.sort,
            limit=args.limit,
            since=since,
            pause=args.pause,
            retries=args.retries,
        )
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"runs written: {stats.runs_written}")
    print(f"posts written: {stats.posts_written}")
    print(f"subreddits skipped: {stats.subreddits_skipped}")
    if stats.runs_written == 0:
        print(
            f"error: no runs written; {stats.subreddits_skipped} subreddit(s) skipped",
            file=sys.stderr,
        )
        return 1
    return 0


def _buildCommand(args):
    try:
        keywords = loadKeywords(args.keywords)
        stats = buildDataset(
            args.raw_dir, args.db, workers=args.workers, keywords=keywords
        )
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"files read: {stats.files_read} (skipped {stats.files_skipped})")
    print(f"records read: {stats.records_read} (skipped {stats.records_skipped})")
    print(f"duplicates dropped: {stats.duplicates_dropped}")
    print(f"posts written: {stats.rows_written}")
    print(f"legacy posts: {stats.legacy_posts}")
    print(f"current posts: {stats.current_posts}")
    print(f"rows in database: {stats.rows_in_database}")
    print(f"posts tagged: {stats.posts_tagged}")
    return 0


def _exportCommand(args):
    rows = exportDataset(args.db, args.out, include_author=not args.no_author)
    print(f"exported {rows} rows to {args.out}")
    return 0


def buildParser():
    parser = argparse.ArgumentParser(prog="reddit_msg")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest", help="Fetch posts from configured subreddits into raw runs"
    )
    ingest_parser.add_argument("--subreddits", default=str(DEFAULT_SUBREDDITS))
    ingest_parser.add_argument("--out-dir", default=DEFAULT_RAW_DIR)
    ingest_parser.add_argument("--limit", type=_positiveInt, default=None)
    ingest_parser.add_argument("--sort", choices=SORT_CHOICES, default="top")
    ingest_parser.add_argument("--since", default=None)
    ingest_parser.add_argument("--pause", type=_nonNegativeFloat, default=2.0)
    ingest_parser.add_argument("--retries", type=_positiveInt, default=3)
    ingest_parser.set_defaults(handler=_ingestCommand)

    build_parser = subparsers.add_parser(
        "build", help="Normalize raw runs into the SQLite dataset"
    )
    build_parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    build_parser.add_argument("--db", default=DEFAULT_DB)
    build_parser.add_argument("--workers", type=int, default=None)
    build_parser.add_argument("--keywords", default=str(DEFAULT_KEYWORDS))
    build_parser.set_defaults(handler=_buildCommand)

    export_parser = subparsers.add_parser(
        "export", help="Export the SQLite dataset to CSV"
    )
    export_parser.add_argument("--db", default=DEFAULT_DB)
    export_parser.add_argument("--out", default=DEFAULT_EXPORT)
    export_parser.add_argument(
        "--no-author", action="store_true", help="Omit the author column"
    )
    export_parser.set_defaults(handler=_exportCommand)
    return parser


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")
    args = buildParser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
