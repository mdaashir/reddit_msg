"""Load and validate configured subreddits and keywords."""

from __future__ import annotations

import re
from pathlib import Path

SUBREDDIT_NAME = re.compile(r"^[A-Za-z0-9_]{3,21}$")

DEFAULT_SUBREDDITS = Path("config") / "subreddits.txt"
DEFAULT_KEYWORDS = Path("config") / "keywords.txt"


def _readEntries(path):
    text = Path(path).read_text(encoding="utf-8")
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _dedupe(entries):
    seen = {}
    for entry in entries:
        seen.setdefault(entry.lower(), entry)
    return list(seen.values())


def loadSubreddits(path=DEFAULT_SUBREDDITS):
    entries = _readEntries(path)
    if not entries:
        raise ValueError(
            f"{path}: no subreddits are configured "
            "(file is empty or contains only comments)"
        )
    invalid = [entry for entry in entries if not SUBREDDIT_NAME.fullmatch(entry)]
    if invalid:
        raise ValueError(
            f"{len(invalid)} invalid subreddit name(s) in {path}: "
            + ", ".join(repr(entry) for entry in invalid)
        )
    return _dedupe(entries)


def loadKeywords(path=DEFAULT_KEYWORDS):
    return _dedupe(_readEntries(path))
