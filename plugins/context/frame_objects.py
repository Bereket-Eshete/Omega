"""Bounded, local E5 comparison of the objects of two scoped assignments."""
from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable

Embed = Callable[[list[str]], list[list[float]]]
Pair = tuple[str, str]


def _word_check(left: str, right: str) -> tuple[str, str, float, float, float] | None:
    """Choose the words to contrast and the minimum whole, contextual and word scores."""
    if re.findall(r"\d+", left) != re.findall(r"\d+", right):
        return None
    a, b = sorted((left.split(), right.split()), key=len)
    if a[-1].casefold() == b[-1].casefold():
        # A shared noun can hide a different restriction. Compare the one
        # changed modifier independently of the words surrounding it.
        if len(a) == len(b):
            changes = [(x, y) for x, y in zip(a, b) if x.casefold() != y.casefold()]
            if len(changes) == 1:
                x, y = changes[0]
                return x, y, .965, .970, .92
        return None
    if len(b) > 2 or (len(a) == 2 and a[0].casefold() != b[0].casefold()):
        return None
    if len(a) == len(b):
        return a[-1], b[-1], .93, .97, .87
    if a[0].casefold() == b[0].casefold():
        # The copied word inflates the full score, even for a different artifact.
        return a[0], b[-1], .95, .97, .87
    if len(a[0]) >= 2 and a[0].isalpha() and a[0].isupper():
        return a[0], b[-1], .90, .95, .87
    return None


def _vectors(texts: list[str], embed: Embed) -> dict[str, list[float]]:
    rows = embed(texts)
    result = {}
    for text, row in zip(texts, rows, strict=True):
        length = math.hypot(*row)
        if not math.isfinite(length) or not length or len(row) != len(rows[0]):
            raise ValueError("Invalid object embedding")
        result[text] = [value / length for value in row]
    return result


def compare(pairs: set[Pair], embed: Embed | None) -> tuple[set[Pair], set[Pair]]:
    """Return strong matches and possible competitors. Only a strong match can win."""
    # An unchecked rival can veto a literal owner, but cannot win itself.
    if not pairs or embed is None:
        return set(), pairs

    checks = {pair: _word_check(*pair) for pair in pairs}
    objects = {obj for pair in pairs for obj in pair}
    words = {word for check in checks.values() if check for word in check[:2]}
    texts = {f"query: {obj}" for obj in objects | words}
    texts.update(f"query: The requested output is {obj}." for obj in objects)
    # Never truncate the set of rivals to fit a batch. Withhold an inferred
    # owner if the session is too large or a comparison is incomplete.
    if len(texts) > 64:
        return set(), pairs
    try:
        vectors = _vectors(sorted(texts), embed)
    except Exception as exc:
        logging.getLogger(__name__).warning("Object comparison unavailable (%s)", type(exc).__name__)
        return set(), pairs

    def cosine(x: str, y: str) -> float:
        return sum(a * b for a, b in zip(vectors[x], vectors[y]))

    strong, possible = set(), set()
    for (x, y), check in checks.items():
        whole = cosine(f"query: {x}", f"query: {y}")
        context = cosine(f"query: The requested output is {x}.", f"query: The requested output is {y}.")
        same_spelling = x.replace(" ", "").casefold() == y.replace(" ", "").casefold()
        if same_spelling or (whole >= .88 and context >= .93):
            possible.add((x, y))
        if check and not same_spelling:
            a, b, min_whole, min_context, min_word = check
            if (whole >= min_whole and context >= min_context
                    and cosine(f"query: {a}", f"query: {b}") >= min_word):
                strong.add((x, y))
    return strong, possible
