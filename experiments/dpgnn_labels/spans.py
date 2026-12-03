"""Quote location and offset validation against EXACT source text.

Offsets are Unicode code-point indexes into the exact source string (the pinned Parquet field,
never a normalized copy). A judge's quote may differ from the source in whitespace, curly quotes,
dashes or case; when it is found that way the canonical quote that is stored is always the
original ``text[start:end]`` (not the judge's spelling). Quotes that cannot be found are
rejected, never repaired or fuzzily matched.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

STRIP_CHARS = " \t\r\n.,;:!\"'()[]"
_FOLD = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-",
    " ": " ",
}  # fmt: skip


@dataclass(frozen=True)
class SpanMatch:
    start: int
    end: int
    quote: str  # exact source[start:end]
    match_kind: str  # "exact" | "normalized"
    occurrences: int  # how many places the (normalized) quote occurs; >1 means ambiguous


def word_count(s: str) -> int:
    return len(re.findall(r"\S+", s or ""))


def _fold_char(ch: str) -> str:
    ch = _FOLD.get(ch, ch)
    low = ch.lower()
    return low if len(low) == 1 else ch


def _normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Fold case/quotes/dashes and collapse whitespace runs. ``map[i]`` = original index."""
    out: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(text):
        if ch.isspace() or ch == " ":
            if out and out[-1] != " ":
                out.append(" ")
                idx.append(i)
            continue
        out.append(_fold_char(ch))
        idx.append(i)
    return "".join(out), idx


def clean_quote(quote: str) -> str:
    return (quote or "").strip(STRIP_CHARS)


def quote_problem(quote, *, min_chars=3, min_words=1, max_words=None) -> str | None:
    """Return a stable reason code when a quote is unusable, else None."""
    if not isinstance(quote, str):
        return "quote_not_text"
    q = clean_quote(quote)
    if len(q) < min_chars:
        return "quote_too_short"
    if "..." in q or "…" in q:
        return "quote_has_ellipsis"
    n = word_count(q)
    if n < min_words:
        return "quote_too_few_words"
    if max_words is not None and n > max_words:
        return "quote_too_many_words"
    return None


def locate_quote(text: str, quote: str, *, prefer_last=False) -> SpanMatch | None:
    """Find ``quote`` in ``text``. Exact first; then whitespace/quote/dash/case-insensitive."""
    q = clean_quote(quote)
    if not q or not isinstance(text, str):
        return None
    pos = text.find(q)
    if pos >= 0:
        count, nxt = 0, text.find(q)
        first = last = pos
        while nxt >= 0:
            count += 1
            last = nxt
            nxt = text.find(q, nxt + 1)
        start = last if prefer_last else first
        return SpanMatch(start, start + len(q), text[start : start + len(q)], "exact", count)
    ntext, imap = _normalize_with_map(text)
    nq, _ = _normalize_with_map(q)
    nq = nq.strip()
    if not nq:
        return None
    hits, p = [], ntext.find(nq)
    while p >= 0:
        hits.append(p)
        p = ntext.find(nq, p + 1)
    if not hits:
        return None
    p = hits[-1] if prefer_last else hits[0]
    start = imap[p]
    end = imap[p + len(nq) - 1] + 1
    return SpanMatch(start, end, text[start:end], "normalized", len(hits))


def validate_span(text: str, quote: str, start, end) -> bool:
    """Contract check: integer offsets inside the text and ``text[start:end] == quote``."""
    return (
        type(start) is int
        and type(end) is int
        and isinstance(quote, str)
        and bool(quote)
        and 0 <= start < end <= len(text)
        and text[start:end] == quote
    )


def mask_spans(text: str, spans, *, fill: str = "█") -> str:
    """Replace each (start, end) span by an equal-length mask so every offset stays valid.

    Used to hide a candidate's stated preferences from employer-direction judges without
    changing the position of any other character.
    """
    chars = list(text)
    for start, end in spans:
        if not 0 <= start <= end <= len(chars):
            raise ValueError("mask_span_out_of_range")
        n = end - start
        if n >= 2:
            label = "[" + fill * (n - 2) + "]"
            chars[start:end] = list(label)
        else:
            chars[start:end] = [fill] * n
    return "".join(chars)
