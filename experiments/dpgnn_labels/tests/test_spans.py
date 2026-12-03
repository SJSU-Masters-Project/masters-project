"""Span location, offset validation and equal-length masking (SYNTHETIC texts)."""

import pytest
from dpgnn_labels import schema as S
from dpgnn_labels.sources import employer_view_cv, locate_preference
from dpgnn_labels.spans import locate_quote, mask_spans, quote_problem, validate_span

TEXT = "Backend developer with 6 years of Python.  Built “REST” APIs—fast. Python again."


def test_exact_match_returns_original_offsets_and_counts_occurrences():
    m = locate_quote(TEXT, "Python")
    assert (m.match_kind, m.occurrences) == ("exact", 2)
    assert TEXT[m.start : m.end] == m.quote == "Python"
    last = locate_quote(TEXT, "Python", prefer_last=True)
    assert last.start > m.start and TEXT[last.start : last.end] == "Python"


def test_normalized_match_stores_the_exact_source_spelling_not_the_judges():
    m = locate_quote(TEXT, 'built "rest" apis-fast')  # straight quotes, hyphen, wrong case
    assert m is not None and m.match_kind == "normalized"
    assert m.quote == TEXT[m.start : m.end] == "Built “REST” APIs—fast"
    assert validate_span(TEXT, m.quote, m.start, m.end)


def test_whitespace_runs_are_matched_but_offsets_point_at_the_original():
    m = locate_quote(TEXT, "Python. Built")  # source has TWO spaces after the period
    assert m is not None and TEXT[m.start : m.end].count("  ") == 1


def test_missing_or_altered_quotes_are_rejected_not_repaired():
    assert locate_quote(TEXT, "Java experience") is None
    assert locate_quote(TEXT, "Backend developer with 7 years") is None
    assert locate_quote("", "x y z") is None


@pytest.mark.parametrize(
    "quote,expected",
    [("ab", "quote_too_short"), ("some ... text", "quote_has_ellipsis"),
     ("one two three four five six", "quote_too_many_words"), (None, "quote_not_text"),
     ("two words", None)],
)  # fmt: skip
def test_quote_problems(quote, expected):
    assert quote_problem(quote, max_words=5) == expected


def test_validate_span_requires_exact_equality_and_bounds():
    assert validate_span(TEXT, "Backend", 0, 7)
    assert not validate_span(TEXT, "backend", 0, 7)
    assert not validate_span(TEXT, "Backend", 1, 8)
    assert not validate_span(TEXT, "Backend", 0, 10_000)
    assert not validate_span(TEXT, "", 3, 3)
    assert not validate_span(TEXT, "Backend", 0.0, 7)  # offsets must be ints
    assert not validate_span(TEXT, "Backend", True, 7)


def test_mask_keeps_every_other_offset_valid():
    masked = mask_spans(TEXT, [(0, 7)])
    assert len(masked) == len(TEXT) and masked[7:] == TEXT[7:]
    assert "Backend" not in masked and masked.startswith("[")
    assert locate_quote(masked, "Backend") is None  # a judge cannot quote masked text
    with pytest.raises(ValueError):
        mask_spans(TEXT, [(0, len(TEXT) + 1)])


def test_preference_span_is_found_inside_cv_and_masked_for_employer_judges(store):
    prof = store.profile("P1")
    span = locate_preference(prof["CV"], prof["Looking For"])
    assert prof["CV"][span.start : span.end] == prof["Looking For"] and span.occurrences == 1
    view, span2 = employer_view_cv(prof)
    assert span2 == span and len(view) == len(prof["CV"])
    assert "remote" not in view[span.start :] and view[: span.start] == prof["CV"][: span.start]
    assert employer_view_cv(store.profile("P2"))[1] is None  # no preference -> nothing masked
    assert locate_preference("abc", "zzz") is None and locate_preference("abc", "   ") is None


def test_evidence_validation_catches_hash_and_offset_errors(ctx):
    from dpgnn_labels.sources import text_sha256

    def resolve(src):
        return ctx.resolve_text(src)

    ok = S.evidence_item(field="CV", entity="profile", entity_id="P1", quote=ctx.cv[0:7], start=0,
                         end=7, text_sha256=text_sha256(ctx.cv), role="support", relation="meets")  # fmt: skip
    assert S.validate_evidence_item(ok, resolve) == []
    bad_hash = dict(ok, text_sha256="0" * 64)
    assert "evidence_hash_mismatch" in S.validate_evidence_item(bad_hash, resolve)
    bad_off = dict(ok, start=1, end=8)
    assert "evidence_offsets_do_not_match_source" in S.validate_evidence_item(bad_off, resolve)
    foreign = dict(ok, source={"entity": "profile", "entity_id": "P999", "field": "CV"})
    assert S.validate_evidence_item(foreign, resolve) == ["evidence_source_unresolvable"]


def test_every_copy_of_a_duplicated_preference_is_masked_and_cannot_be_cited(store):
    """Regression: a real pilot profile stated its preference twice; only the last copy was masked."""
    from dpgnn_labels import votes as V
    from dpgnn_labels.sources import DictStore, preference_occurrences

    pref = "Remote role only in a product company"
    cv = f"{pref}. Backend developer with 6 years of Python and Django experience. Built SQL services. {pref}"
    st = DictStore({"J1": store.job("J1")}, {"P9": {"CV": cv, "Looking For": pref}})
    assert len(preference_occurrences(cv, pref)) == 2
    view, span = employer_view_cv(st.profile("P9"))
    assert pref not in view and len(view) == len(cv) and span.occurrences == 2
    ctx = V.PairContext.build(st, "J1", "P9")
    assert len(ctx.masked_spans) == 2
    answer = {"verdict": 1, "reason_code": "requirements_met_direct", "reason": "x", "requirements": [
        {"requirement": "Strong Python experience with Django", "importance": "core", "main": True,
         "evidence": "Remote role only in a product company", "evidence_kind": "direct", "met": True}]}  # fmt: skip
    v = V.parse_employer_vote(answer, ctx, "j")
    assert not v.valid and "evidence_in_masked_preference_region" in v.problems
