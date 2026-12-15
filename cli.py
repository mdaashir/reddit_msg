"""Command line entry point for building and exporting the dataset."""

from __future__ import annotations

import argparse
import logging

from dataset import buildDataset, exportDataset

DEFAULT_RAW_DIR = "output"
DEFAULT_DB = "dataset.db"
DEFAULT_EXPORT = "final_output_processed.csv"


def _buildCommand(args):
    stats = buildDataset(args.raw_dir, args.db, workers=args.workers)
    print(f"files read: {stats.files_read} (skipped {stats.files_skipped})")
    print(f"records read: {stats.records_read} (skipped {stats.records_skipped})")
    print(f"duplicates dropped: {stats.duplicates_dropped}")
    print(f"posts written: {stats.rows_written}")
    print(f"legacy posts: {stats.legacy_posts}")
    print(f"current posts: {stats.current_posts}")
    print(f"rows in database: {stats.rows_in_database}")
    return 0


def _exportCommand(args):
    rows = exportDataset(args.db, args.out, include_author=not args.no_author)
    print(f"exported {rows} rows to {args.out}")
    return 0


def buildParser():
    parser = argparse.ArgumentParser(prog="reddit_msg")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser(
        "build", help="Normalize raw runs into the SQLite dataset"
    )
    build_parser.add_argument("--raw-dir", default=DEFAULT_RAW_DIR)
    build_parser.add_argument("--db", default=DEFAULT_DB)
    build_parser.add_argument("--workers", type=int, default=None)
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
