"""Vote validation, label derivation and aggregation (SYNTHETIC texts and answers)."""

import copy

import pytest
from dpgnn_labels import schema as S
from dpgnn_labels import votes as V
from dpgnn_labels.votes import PairContext

REQ_PY = {"requirement": "Strong Python experience with Django", "importance": "core", "main": True,
          "evidence": "6 years of Python and Django experience", "evidence_kind": "direct", "met": True}  # fmt: skip
REQ_SQL = {"requirement": "SQL database skills", "importance": "core", "main": False,
           "evidence": "Built SQL reporting services", "evidence_kind": "direct", "met": True}  # fmt: skip
EMP_OK = {"verdict": 1, "reason_code": "requirements_met_direct", "reason": "ok",
          "requirements": [REQ_PY, REQ_SQL]}  # fmt: skip
PREF_REMOTE = {"dimension": "work_mode", "strength": "soft", "preference": "a remote backend Python role",
               "posting_evidence": "We offer remote work", "relation": "satisfied"}  # fmt: skip
PREF_OUTSOURCE = {"dimension": "company_type", "strength": "soft", "preference": "Not interested in outsourcing",
                  "posting_evidence": None, "relation": "posting_silent"}  # fmt: skip
CAND_OK = {"verdict": 1, "reason_code": "stated_preferences_satisfied", "reason": "ok",
           "preferences": [PREF_REMOTE, PREF_OUTSOURCE]}  # fmt: skip


def emp(entry, ctx):
    return V.parse_employer_vote(entry, ctx, "j1")


def cand(entry, ctx):
    return V.parse_candidate_vote(entry, ctx, "j1")


# --------------------------------------------------------------------------- employer
def test_valid_employer_positive_has_located_requirement_and_support_spans(ctx):
    v = emp(EMP_OK, ctx)
    assert v.valid and v.label == 1 and v.problems == []
    roles = sorted(e["role"] for e in v.evidence)
    assert roles == ["requirement", "requirement", "support", "support"]
    for e in v.evidence:
        text = ctx.resolve_text(e["source"])
        assert text[e["start"] : e["end"]] == e["quote"]
        assert S.validate_evidence_item(e, ctx.resolve_text) == []


def test_evidence_inside_the_masked_preference_region_is_rejected(ctx):
    bad = copy.deepcopy(EMP_OK)
    bad["requirements"][1].update(evidence="remote backend Python role in a product company")
    v = emp(bad, ctx)
    assert not v.valid and "evidence_in_masked_preference_region" in v.problems


@pytest.mark.parametrize(
    "mutate,problem",
    [
        (lambda e: e["requirements"][0].update(requirement="Needs Rust and Go"), "requirement_not_in_posting"),
        (lambda e: e["requirements"][0].update(evidence="10 years of Java"), "evidence_not_in_resume"),
        (lambda e: e["requirements"][0].update(evidence=None), "met_without_valid_evidence"),
        (lambda e: e.update(reason_code="role_family_mismatch"), "reason_code_invalid_for_verdict"),
        (lambda e: e.update(verdict=0, reason_code="core_requirement_missing"), "verdict_inconsistent_with_assessments"),
        (lambda e: e["requirements"][0].update(requirement="Strong ... Django"), "requirement_quote_has_ellipsis"),
        (lambda e: e.update(verdict="maybe"), "verdict_invalid"),
    ],
)  # fmt: skip
def test_invalid_employer_answers_are_rejected_with_a_stable_code(ctx, mutate, problem):
    e = copy.deepcopy(EMP_OK)
    mutate(e)
    v = emp(e, ctx)
    assert not v.valid and problem in v.problems, v.problems


def test_employer_negative_when_main_requirement_unmet_and_transfer_is_flagged(ctx):
    neg = {"verdict": 0, "reason_code": "core_requirement_missing", "reason": "x",
           "requirements": [dict(REQ_PY, met=False, evidence=None, evidence_kind="none"), REQ_SQL]}  # fmt: skip
    v = emp(neg, ctx)
    assert v.valid and v.label == 0
    tr = {"verdict": 1, "reason_code": "requirements_met_with_transfer", "reason": "x",
          "requirements": [dict(REQ_PY, evidence="Backend developer with 6 years", evidence_kind="transfer"), REQ_SQL]}  # fmt: skip
    v = emp(tr, ctx)
    assert v.valid and v.transfer_used and v.label == 1


def test_employer_unknown_needs_an_unknown_reason_code(ctx):
    ok = emp({"verdict": "unknown", "reason_code": "resume_insufficient", "requirements": []}, ctx)
    assert ok.valid and ok.label is None
    bad = emp({"verdict": "unknown", "reason_code": "requirements_met_direct", "requirements": []}, ctx)
    assert not bad.valid


def test_employer_derivation_rules():
    core = lambda met, main=False, kind="direct": {
        "importance": "core",
        "main": main,
        "met": met,
        "evidence_kind": kind,
    }  # noqa: E731
    assert V.derive_employer_label([]) == (None, "posting_requirements_unassessable")
    assert V.derive_employer_label([core(True)], "two_plus") == (0, "seniority_mismatch")
    assert V.derive_employer_label([core(False, True), core(True), core(True)])[0] == 0
    assert V.derive_employer_label([core(True), core(False)])[0] == 1  # 50% counts
    assert V.derive_employer_label([core(True, kind="transfer")])[1] == "requirements_met_with_transfer"


# ------------------------------------------------------------------------- candidate
def test_valid_candidate_positive_cites_the_preference_inside_the_cv(ctx):
    v = cand(CAND_OK, ctx)
    assert v.valid and v.label == 1, v.problems
    pref = next(e for e in v.evidence if e["role"] == "preference")
    assert ctx.cv[pref["start"] : pref["end"]] == pref["quote"]  # absolute offsets in the CV
    assert pref["start"] >= ctx.pref_span.start and pref["end"] <= ctx.pref_span.end


def test_candidate_hard_conflict_is_negative_and_silent_hard_is_unknown(store):
    ctx2 = PairContext.build(store, "J2", "P1")
    conflict = {"dimension": "work_mode", "strength": "hard", "preference": "a remote backend Python role",
                "posting_evidence": "Must work on site five days a week", "relation": "conflict"}  # fmt: skip
    v = cand(
        {
            "verdict": 0,
            "reason_code": "hard_preference_conflict",
            "reason": "x",
            "preferences": [conflict],
        },
        ctx2,
    )
    assert v.valid and v.label == 0
    silent_hard = dict(PREF_OUTSOURCE, strength="hard")
    v = cand(
        {
            "verdict": "unknown",
            "reason_code": "hard_preference_unassessable",
            "preferences": [silent_hard],
        },
        ctx2,
    )
    assert v.valid and v.label is None
    wrong = cand(
        {"verdict": 1, "reason_code": "stated_preferences_satisfied", "preferences": [silent_hard]},
        ctx2,
    )
    assert not wrong.valid and "verdict_inconsistent_with_assessments" in wrong.problems


def test_missing_preferences_are_unknown_and_inventing_one_is_invalid(store):
    ctx_p2 = PairContext.build(store, "J1", "P2")
    assert ctx_p2.preference_text == "" and ctx_p2.pref_span is None
    ok = cand({"verdict": "unknown", "reason_code": "no_stated_preference", "preferences": []}, ctx_p2)
    assert ok.valid and ok.label is None
    invented = cand(
        {"verdict": 1, "reason_code": "stated_preferences_satisfied", "preferences": [PREF_REMOTE]},
        ctx_p2,
    )
    assert not invented.valid and "preferences_cited_but_candidate_states_none" in invented.problems


@pytest.mark.parametrize(
    "mutate,problem",
    [
        (lambda e: e["preferences"][0].update(preference="open to any remote role anywhere"), "preference_not_in_candidate_preference_text"),
        (lambda e: e["preferences"][0].update(posting_evidence="free pizza fridays"), "posting_evidence_not_in_posting"),
        (lambda e: e["preferences"][0].update(posting_evidence=None), "relation_without_valid_posting_evidence"),
        (lambda e: e["preferences"][1].update(posting_evidence="We offer remote work"), "silent_relation_with_posting_quote"),
        (lambda e: e["preferences"][0].update(dimension="salary"), "preference_fields_invalid"),
    ],
)  # fmt: skip
def test_invalid_candidate_answers_are_rejected(ctx, mutate, problem):
    e = copy.deepcopy(CAND_OK)
    mutate(e)
    v = cand(e, ctx)
    assert not v.valid and problem in v.problems, v.problems


def test_candidate_quote_cannot_come_from_the_cv_body_only_from_the_preference_text(ctx):
    e = copy.deepcopy(CAND_OK)
    e["preferences"][0]["preference"] = "6 years of Python and Django experience"  # CV body, not a want
    assert not cand(e, ctx).valid


def test_candidate_derivation_rules():
    p = lambda dim, strength, rel: {"dimension": dim, "strength": strength, "relation": rel}  # noqa: E731
    assert V.derive_candidate_label([]) == (None, "no_stated_preference")
    assert V.derive_candidate_label([p("role", "soft", "conflict")])[0] == 0  # primary dimension
    assert V.derive_candidate_label([p("compensation", "soft", "conflict"), p("work_mode", "soft", "satisfied")])[0] == 0
    assert V.derive_candidate_label([p("work_mode", "soft", "satisfied"), p("location", "soft", "satisfied"),
                                     p("compensation", "soft", "conflict")])[0] == 1  # fmt: skip
    assert V.derive_candidate_label([p("work_mode", "soft", "posting_silent")]) == (
        None,
        "posting_silent_on_stated_preferences",
    )
    assert V.derive_candidate_label([p("work_mode", "hard", "ambiguous")])[1] == "hard_preference_unassessable"


# ------------------------------------------------------------------------- aggregation
def vote(label, valid=True, judge="j"):
    return V.Vote("J", "P", S.EMPLOYER, judge, label=label, valid=valid)


@pytest.mark.parametrize(
    "labels,label,status",
    [
        ([1, 1, 1], 1, "unanimous"),
        ([0, 0, 0], 0, "unanimous"),
        ([1, 1, 0], 1, "majority"),
        ([1, 1, None], 1, "majority"),
        ([None, None, None], None, "consensus_unknown"),
        ([None, None, 1], None, "consensus_unknown"),
        ([1, 0, None], None, "unresolved"),
        ([1, 0], None, "unresolved"),
        ([1], None, "insufficient_valid_votes"),
    ],
)
def test_aggregation_rules(labels, label, status):
    r = V.aggregate_direction([vote(x) for x in labels])
    assert (r["label"], r["status"]) == (label, status)


def test_invalid_votes_never_count_and_never_become_rejections():
    votes = [vote(1), vote(1), vote(0, valid=False), vote(0, valid=False)]
    r = V.aggregate_direction(votes)
    assert r["label"] == 1 and r["counts"]["invalid"] == 2 and r["counts"]["0"] == 0
    only_invalid = V.aggregate_direction([vote(0, valid=False)] * 3)
    assert only_invalid["label"] is None and only_invalid["status"] == "insufficient_valid_votes"


def test_human_adjudication_overrides_and_can_be_unknown():
    votes = [vote(1), vote(1), vote(1)]
    assert V.aggregate_direction(votes, human=0) == {
        "label": 0,
        "status": "human_adjudicated",
        "counts": {"1": 3, "0": 0, "unknown": 0, "invalid": 0},
    }
    assert V.aggregate_direction(votes, human="unknown")["label"] is None
    assert V.aggregate_direction(votes, human=None)["status"] == "unanimous"


def test_directions_are_aggregated_independently_and_pair_status_keeps_unknown_distinct():
    ev = [V.Vote("J", "P", S.EMPLOYER, f"j{i}", label=1, valid=True) for i in range(3)]
    cv_unknown = [V.Vote("J", "P", S.CANDIDATE, f"j{i}", label=None, valid=True) for i in range(3)]
    cv_neg = [V.Vote("J", "P", S.CANDIDATE, f"j{i}", label=0, valid=True) for i in range(3)]
    a = V.pair_labels({S.EMPLOYER: ev, S.CANDIDATE: cv_unknown})
    b = V.pair_labels({S.EMPLOYER: ev, S.CANDIDATE: cv_neg})
    assert a["pair_status"] == "employer_positive_candidate_unknown" and not a["confirmed_one_sided"]
    assert b["pair_status"] == "confirmed_one_sided_employer" and b["confirmed_one_sided"]
    assert a[S.CANDIDATE]["status"] == "consensus_unknown"


def test_pair_status_table_is_complete_and_rejects_bad_values():
    assert len(set(S.PAIR_STATUS.values())) == 9
    for bad in (2, "1", True):
        with pytest.raises(ValueError):
            S.classify_pair(bad, None)
    assert S.is_fully_judged(1, 0) and not S.is_fully_judged(1, None)


def test_order_flip_rate_counts_only_valid_matching_votes():
    a = [
        V.Vote("J", "P1", S.EMPLOYER, "j", label=1, valid=True),
        V.Vote("J", "P2", S.EMPLOYER, "j", label=0, valid=True),
    ]
    b = [
        V.Vote("J", "P1", S.EMPLOYER, "j", label=0, valid=True),
        V.Vote("J", "P2", S.EMPLOYER, "j", label=0, valid=True),
    ]
    assert V.order_flip_rate(a, b) == {"compared": 2, "flips": 1, "flip_rate": 0.5}


def test_extract_json_tolerates_fences_and_chatter():
    out = 'Sure!\n```json\n{"a": {"b": "}"}, "c": [1, 2]}\n```\nthanks'
    assert V.extract_json(out) == {"a": {"b": "}"}, "c": [1, 2]}
    with pytest.raises(ValueError):
        V.extract_json("no json here")
