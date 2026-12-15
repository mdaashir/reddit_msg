"""Match configured keyword phrases against post text."""

from __future__ import annotations

import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalizePhrase(text):
    # Lowercases and collapses any run of non-alphanumeric characters to a space.
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def compileTopics(keywords):
    # Precompiles whole-phrase word-boundary patterns, deduped by normalized phrase.
    compiled = []
    seen = set()
    for keyword in keywords:
        phrase = normalizePhrase(keyword)
        if not phrase or phrase in seen:
            continue
        seen.add(phrase)
        pattern = re.compile(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])")
        compiled.append((keyword, pattern))
    return compiled


def matchTopics(text, compiled):
    # Returns configured keyword spelling for every phrase found in the text.
    if not text or not compiled:
        return []
    normalized = normalizePhrase(text)
    if not normalized:
        return []
    return [keyword for keyword, pattern in compiled if pattern.search(normalized)]
