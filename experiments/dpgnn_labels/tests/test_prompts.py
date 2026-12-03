"""Prompt blindness, shuffling and batch parsing (SYNTHETIC texts)."""

import json

from conftest import CV, LOOKING_FOR  # synthetic fixtures
from dpgnn_labels import prompts as P
from dpgnn_labels import schema as S
from dpgnn_labels.votes import extract_json


def test_employer_prompt_never_shows_the_preference_statement(store):
    bp = P.build_batch_prompt(S.EMPLOYER, store, "J1", ["P1", "P2"], seed=7)
    assert LOOKING_FOR not in bp.prompt and "remote backend Python role" not in bp.prompt
    assert "█" in bp.prompt  # the masked region is visible as masked, not silently dropped
    assert "6 years of Python and Django" in bp.prompt  # the actual résumé content is there
    assert P.prompt_blindness_problems(bp, store) == []


def test_candidate_prompt_shows_only_the_preference_not_the_resume_body(store):
    bp = P.build_batch_prompt(S.CANDIDATE, store, "J1", ["P1", "P2"], seed=7)
    assert LOOKING_FOR in bp.prompt
    assert "6 years of Python and Django" not in bp.prompt and "Docker" not in bp.prompt
    assert "(the candidate states no preference)" in bp.prompt  # P2 has none
    assert P.prompt_blindness_problems(bp, store) == []


def test_native_candidate_ids_and_other_direction_never_appear(store):
    for d in S.DIRECTIONS:
        bp = P.build_batch_prompt(d, store, "J1", ["P1", "P2"], seed=1)
        assert not any(pid in bp.candidate_map for pid in ("P1", "P2"))  # keys are C1, C2
        assert set(bp.candidate_map.values()) == {"P1", "P2"}
        for pid in ("P1", "P2"):
            assert f"Candidate {pid}" not in bp.prompt
        for word in ("employer_label", "candidate_label", "retrieval", "BM25", "baseline"):
            assert word.lower() not in bp.prompt.lower().split("## job", 1)[0]


def test_blindness_audit_detects_a_leaky_prompt(store):
    bp = P.build_batch_prompt(S.EMPLOYER, store, "J1", ["P1"], seed=1)
    bp.prompt += "\n" + LOOKING_FOR
    assert any(p.startswith("preference_text_visible_to_employer_judge") for p in P.prompt_blindness_problems(bp, store))
    bp2 = P.build_batch_prompt(S.CANDIDATE, store, "J1", ["P1"], seed=1)
    bp2.prompt += "\n" + CV[:260]
    assert any(p.startswith("resume_body_visible") for p in P.prompt_blindness_problems(bp2, store))
    bp3 = P.build_batch_prompt(S.EMPLOYER, store, "J1", ["P1"], seed=1)
    bp3.prompt += "\nP1"
    assert "native_profile_id_leaked:C1" in P.prompt_blindness_problems(bp3, store)


def test_presentation_order_is_seeded_and_recorded(store):
    a = P.build_batch_prompt(S.EMPLOYER, store, "J1", ["P1", "P2"], seed=1)
    b = P.build_batch_prompt(S.EMPLOYER, store, "J1", ["P1", "P2"], seed=1)
    assert a.prompt == b.prompt and a.prompt_sha256 == b.prompt_sha256
    orders = {
        tuple(P.build_batch_prompt(S.EMPLOYER, store, "J1", ["P1", "P2"], seed=s).candidate_map.values()) for s in range(12)
    }
    assert orders == {("P1", "P2"), ("P2", "P1")}  # both orders occur across seeds
    assert a.rubric_version == "employer_to_candidate.v1" and len(a.rubric_sha256) == 64
    assert P.shuffle_stability_seeds(5) == [5, 1005]


def test_directions_use_different_rubrics():
    e, c = P.rubric_text(S.EMPLOYER), P.rubric_text(S.CANDIDATE)
    assert e != c and P.rubric_sha256(S.EMPLOYER) != P.rubric_sha256(S.CANDIDATE)
    assert "employer to candidate" in e.lower() and "candidate to job" in c.lower()
    assert "unknown" in e and "unknown" in c


def test_batch_answer_round_trip_and_missing_entries(store):
    bp = P.build_batch_prompt(S.CANDIDATE, store, "J1", ["P1", "P2"], seed=3)
    by_pid = {pid: cid for cid, pid in bp.candidate_map.items()}
    answer = {"job_id": "J1", "candidates": [
        {"candidate_id": by_pid["P1"], "verdict": 1, "reason_code": "stated_preferences_satisfied", "reason": "ok",
         "preferences": [{"dimension": "work_mode", "strength": "soft", "preference": "a remote backend Python role",
                          "posting_evidence": "We offer remote work", "relation": "satisfied"}]},
    ]}  # fmt: skip
    votes = P.parse_batch_answer(bp, extract_json(json.dumps(answer)), store, "judge-a")
    byp = {v.profile_id: v for v in votes}
    assert byp["P1"].valid and byp["P1"].label == 1
    assert not byp["P2"].valid and byp["P2"].problems == ["missing_entry"]
    assert sorted(v.presentation_index for v in votes) == [0, 1]


def test_long_documents_are_truncated_visibly_in_the_provenance(store):
    store._jobs["J1"]["Long Description"] = "word " * 5000
    bp = P.build_batch_prompt(S.EMPLOYER, store, "J1", ["P1"], seed=1, max_chars=1000)
    assert bp.truncations["job"] is True and bp.truncations["C1"] is False
