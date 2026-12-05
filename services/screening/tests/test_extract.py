"""Span handling: BIO decoding, segmentation that keeps character offsets and short lines, and punctuation-only
spans dropped (carried over from the study's tests)."""
from screening.extract import Span, bio_spans, extract, segments


def test_bio_spans():
    assert bio_spans(["B", "I", "O", "B", "B", "I", "I"]) == [(0, 2), (3, 4), (4, 7)]
    assert bio_spans(["I", "I", "O"]) == [(0, 2)]  # a span may start with I, as seqeval reads it
    assert bio_spans(["O", "O"]) == [] and bio_spans([]) == []


def test_segments_keep_offsets_and_short_lines():
    text = "Skills:\nPython, SQL\nBuilt REST APIs with Django. Led a team of 5 in C++ and C#."
    segs = segments(text)
    assert [w for w, _, _ in segs[1]] == ["Python", ",", "SQL"]
    assert all(text[s:e] == w for seg in segs for w, s, e in seg)
    assert ["C++", "C#"] == [w for seg in segs for w, _, _ in seg if w.startswith("C")]


class _FixedTagger:
    def __init__(self, spans):
        self._spans = spans

    def spans(self, texts):
        return [self._spans]


def test_extract_drops_punctuation_only_spans():
    kept = Span(0, 6, "Python", "knowledge")
    out = extract(["Python ."], [_FixedTagger([kept, Span(7, 8, ".", "knowledge")])])
    assert out == [[kept]]
