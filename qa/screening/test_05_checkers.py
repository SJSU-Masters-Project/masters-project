"""Negative controls for the independent checkers (SYNTHETIC result dicts, clearly labelled).

If a checker cannot flag a deliberately broken result, passing it on a live result would prove
nothing. These tests run without any server, worker or model.
"""

import copy
import hashlib
import sys
from pathlib import Path

import pytest
import qs_lib as qs


def _sha(t):
    return hashlib.sha256(t.encode()).hexdigest()


JOB_TEXT = "We need Python and SQL experience."
CV_TEXT = "Built services in Python. Also used SQL daily."
SOURCES = [
    {"kind": "resume", "source_id": "r1", "text": CV_TEXT, "text_sha256": _sha(CV_TEXT)},
    {"kind": "job", "source_id": "j1", "text": JOB_TEXT, "text_sha256": _sha(JOB_TEXT)},
]


def _q(kind, sid, text, quote):
    s = text.index(quote)
    return {"source_kind": kind, "source_id": sid, "text_sha256": _sha(text), "quote": quote,
            "start": s, "end": s + len(quote)}  # fmt: skip


def synthetic_result():
    """SYNTHETIC but valid: req1 weight 1 covered by B(1.0); req2 optional 0.5 by T_base(0.5)."""
    ev = [
        {"evidence_id": "e1", "origin": "B", "uri": "u:py", "credit": 1.0, "status": "accepted",
         "source": _q("resume", "r1", CV_TEXT, "Python"), "relation": None,
         "supporting_uri": None, "call_id": None, "knowledge_citation": None},
        {"evidence_id": "e2", "origin": "T_base", "uri": "u:sql", "credit": 0.5,
         "status": "accepted", "source": _q("resume", "r1", CV_TEXT, "SQL"),
         "relation": "sibling", "supporting_uri": "u:db", "call_id": "c1",
         "knowledge_citation": None},
        {"evidence_id": "e3", "origin": "T_both", "uri": "u:sql", "credit": 0.0,
         "status": "rejected_quote", "source": None, "relation": None, "supporting_uri": None,
         "call_id": "c2", "knowledge_citation": None},
    ]  # fmt: skip
    return {
        "schema_version": "screening.v1", "execution_mode": "live",
        "method": "weighted_requirement_coverage", "threshold": 0.25, "omega": 0.5,
        "configurations": {
            "B": {"status": "ready", "score": 1.0 / 1.5, "advances": True},
            "BU": {"status": "ready", "score": 1.0 / 1.5, "advances": True},
            "BT": {"status": "ready", "score": 1.25 / 1.5, "advances": True},
            "BTU": {"status": "ready", "score": 1.25 / 1.5, "advances": True},
        },
        "stages": {k: {"status": "ready", "reason": None} for k in ("B", "U", "T_base", "T_both")},
        "requirements": [
            {"uri": "u:py", "label": "Python", "weight": 1.0,
             "source_mentions": [_q("job", "j1", JOB_TEXT, "Python")]},
            {"uri": "u:sql", "label": "SQL", "weight": 0.5,
             "source_mentions": [_q("job", "j1", JOB_TEXT, "SQL")]},
        ],
        "evidence": ev,
        "contributions": [
            {"requirement_uri": "u:py", "requirement_weight": 1.0,
             "credits": {"B": 1.0, "BU": 1.0, "BT": 1.0, "BTU": 1.0}},
            {"requirement_uri": "u:sql", "requirement_weight": 0.5,
             "credits": {"B": 0.0, "BU": 0.0, "BT": 0.5, "BTU": 0.5}},
        ],
        "provenance": {}, "limitations": [],
    }  # fmt: skip


def shared_validator(result):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))
    from api.screening_contract import validate_screening_result

    return validate_screening_result(result, SOURCES)


def test_valid_synthetic_result_passes_both_checkers():
    r = synthetic_result()
    assert qs.check_result_equations(r) == []
    assert qs.check_quotes(r, SOURCES) == []
    assert shared_validator(r) is True
    assert qs.recompute_score(r, "BT") == pytest.approx(1.25 / 1.5)


def _mut(fn):
    r = copy.deepcopy(synthetic_result())
    fn(r)
    return r


def test_summed_credit_instead_of_max_is_detected():
    def add_second_accepted(r):  # two accepted pieces of evidence for u:sql, credit summed to 1.0
        extra = copy.deepcopy(r["evidence"][1]) | {"evidence_id": "e4", "origin": "T_both"}
        r["evidence"].append(extra)
        r["contributions"][1]["credits"]["BTU"] = 1.0  # 0.5 + 0.5, wrong: should stay max=0.5

    r = _mut(add_second_accepted)
    assert "BTU:credit_not_max_of_accepted_evidence" in qs.check_result_equations(r)


def test_wrong_weighted_score_is_detected():
    r = _mut(lambda r: r["configurations"]["BT"].update(score=0.99, advances=True))
    assert "BT:score_not_weighted_contribution_mean" in qs.check_result_equations(r)


def test_rejected_inference_credit_is_detected():
    r = _mut(lambda r: r["evidence"][2].update(credit=0.5))
    assert "rejected_evidence_credited" in qs.check_result_equations(r)


def test_rejected_inference_must_not_raise_a_configuration_credit():
    def credit_from_rejected(r):
        r["contributions"][1]["credits"]["BTU"] = (
            0.5  # T_both is rejected, T_base not in BTU? it is
        )
        r["evidence"][1]["status"] = "rejected_quote"
        r["evidence"][1]["credit"] = 0.0  # only accepted evidence may justify credit

    r = _mut(credit_from_rejected)
    bad = qs.check_result_equations(r)
    assert (
        "BTU:credit_not_max_of_accepted_evidence" in bad
        and "BT:credit_not_max_of_accepted_evidence" in bad
    )


def test_credit_values_other_than_one_or_omega_are_detected():
    r = _mut(lambda r: r["evidence"][1].update(credit=0.75))
    assert "accepted_credit_not_1_or_omega" in qs.check_result_equations(r)


def test_unscorable_and_zero_semantics():
    def no_requirements(r):
        r["requirements"], r["contributions"], r["evidence"] = [], [], []

    assert "B:ready_without_requirements" in qs.check_result_equations(_mut(no_requirements))

    def unscorable_with_reqs(r):
        r["configurations"]["B"] = {"status": "unscorable", "score": None, "advances": None}

    assert "B:unscorable_with_requirements" in qs.check_result_equations(_mut(unscorable_with_reqs))

    def unavailable_but_scored(r):
        r["configurations"]["BU"] = {"status": "unavailable", "score": 0.0, "advances": False}

    assert "BU:non_ready_has_score_or_advance" in qs.check_result_equations(
        _mut(unavailable_but_scored)
    )


def test_nesting_violation_is_detected():
    def break_nesting(r):
        r["configurations"]["BU"]["score"] = 0.1
        r["configurations"]["BU"]["advances"] = False

    assert any(b.startswith("nesting:") for b in qs.check_result_equations(_mut(break_nesting)))


def test_quote_checks_catch_offset_hash_and_foreign_source_errors():
    def shift(r):
        r["evidence"][0]["source"]["start"] += 1

    assert "quote_offsets_do_not_match_source" in qs.check_quotes(_mut(shift), SOURCES)

    def rehash(r):
        r["evidence"][0]["source"]["text_sha256"] = "0" * 64

    assert "quote_hash_mismatch" in qs.check_quotes(_mut(rehash), SOURCES)

    def foreign(r):
        r["evidence"][0]["source"]["source_id"] = "someone-elses-resume"

    assert "quote_source_not_in_this_pair" in qs.check_quotes(_mut(foreign), SOURCES)


def test_shared_validator_agrees_on_the_same_broken_results():
    for broken in (
        _mut(lambda r: r["configurations"]["BT"].update(score=0.99)),
        _mut(lambda r: r["evidence"][2].update(credit=0.5)),
    ):
        with pytest.raises(ValueError):
            shared_validator(broken)


def test_classification_never_counts_not_needed_or_unavailable_as_full_live():
    r = synthetic_result()
    assert qs.classify_live_acceptance(r, proxy_calls=5)["verdict"] == "full_live_ut"
    assert qs.classify_live_acceptance(r, proxy_calls=0)["verdict"] != "full_live_ut"  # no LLM seen
    nn = copy.deepcopy(r)
    for k in ("U", "T_base", "T_both"):
        nn["stages"][k]["status"] = "not_needed"
    for e in nn["evidence"]:
        e["call_id"] = None
    assert qs.classify_live_acceptance(nn, 0)["verdict"] == "not_needed_no_llm"
    unav = copy.deepcopy(r)
    unav["stages"]["T_both"]["status"] = "unavailable"
    assert qs.classify_live_acceptance(unav, 3)["verdict"] == "partial_live"
    b_down = copy.deepcopy(r)
    b_down["stages"]["B"]["status"] = "unavailable"
    assert qs.classify_live_acceptance(b_down, 3)["verdict"] == "b_unavailable"
    no_ids = copy.deepcopy(r)
    for e in no_ids["evidence"]:
        e["call_id"] = None
    assert qs.classify_live_acceptance(no_ids, 3)["verdict"] != "full_live_ut"


def test_database_guard_refuses_foreign_databases():
    for bad in ("careers", "career_portal", "careers_matching_qa_x", "admin", ""):
        with pytest.raises(qs.DatabaseGuardError):
            qs.guard_db_name(bad)
    assert qs.guard_db_name("careers_screening_qa_1_2") == "careers_screening_qa_1_2"
