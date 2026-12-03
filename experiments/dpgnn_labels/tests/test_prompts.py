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
    orders = {tuple(P.build_batch_prompt(S.EMPLOYER, store, "J1", ["P1", "P2"], seed=s).candidate_map.values()) for s in range(12)}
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


# ---------------------------------------------------------------------------- panel runner
import sys  # noqa: E402

import pytest  # noqa: E402
from dpgnn_labels import panel as PL  # noqa: E402

FAKE_JUDGE = r"""
import json, re, sys
p = sys.stdin.read()
cands = re.findall(r"### Candidate (C\d+)\n#### ([^\n]+)\n(.*?)(?=\n### Candidate |\n*\Z)", p, re.S)
emp = "Résumé" in p.split("## Candidates")[1]
out = []
for cid, head, body in cands:
    if emp:
        out.append({"candidate_id": cid, "verdict": 1, "reason_code": "requirements_met_direct", "reason": "ok",
                    "requirements": [{"requirement": "Strong Python experience with Django", "importance": "core", "main": True,
                                      "evidence": "6 years of Python and Django experience", "evidence_kind": "direct", "met": True}]})
    elif "remote backend Python role" in body:
        out.append({"candidate_id": cid, "verdict": 1, "reason_code": "stated_preferences_satisfied", "reason": "ok",
                    "preferences": [{"dimension": "work_mode", "strength": "soft", "preference": "a remote backend Python role",
                                     "posting_evidence": "We offer remote work", "relation": "satisfied"}]})
    else:
        out.append({"candidate_id": cid, "verdict": "unknown", "reason_code": "no_stated_preference", "reason": "none", "preferences": []})
print(json.dumps({"job_id": "J1", "candidates": out}))
"""


def fake_judges(external=False):
    # SYNTHETIC fixture judge: a deterministic local script, never used outside tests.
    return [{"name": f"fake{i}", "model_family": "synthetic", "model_version": "t", "cmd": [sys.executable, "-c", FAKE_JUDGE],
             "input": "stdin", "timeout": 60, "external": external} for i in (1, 2, 3)]  # fmt: skip


def test_dry_run_renders_and_audits_without_any_model_call(store):
    r = PL.dry_run([("J1", "P1"), ("J1", "P2")], store, repetitions=2)
    assert r["ok"] and set(r["directions"]) == set(S.DIRECTIONS)
    assert r["directions"][S.EMPLOYER]["batches"] == 2  # one batch per repetition for one job


def test_real_runs_are_refused_without_explicit_approval(store, tmp_path):
    pairs = [("J1", "P1")]
    with pytest.raises(PL.ApprovalRequired):
        PL.run_panel(pairs, store, fake_judges(), tmp_path)
    with pytest.raises(PL.ApprovalRequired):
        PL.run_panel(pairs, store, fake_judges(external=True), tmp_path, approved_by_user=True)
    assert not (tmp_path / "votes").exists()  # nothing was even created


def test_panel_end_to_end_with_a_synthetic_local_judge(store, tmp_path):
    pairs = [("J1", "P1"), ("J1", "P2")]
    summary = PL.run_panel(pairs, store, fake_judges(), tmp_path, approved_by_user=True, repetitions=2)
    assert summary == {"batches_ok": 3 * 2 * 2} and len(list((tmp_path / "votes").glob("*.jsonl"))) == 3
    again = PL.run_panel(pairs, store, fake_judges(), tmp_path, approved_by_user=True, repetitions=2)
    assert again == {}  # resumable: finished batches are not repeated
    res = PL.aggregate_votes(tmp_path / "votes", {p: "train" for p in pairs}, tmp_path)
    rows = {(r["job_id"], r["profile_id"]): r for r in __import__("dpgnn_labels.export", fromlist=["x"]).read_rows(tmp_path / "panel_directional_labels.jsonl")}
    p1, p2 = rows[("J1", "P1")], rows[("J1", "P2")]
    assert (p1["employer_label"], p1["candidate_label"], p1["pair_status"]) == (1, 1, "mutual_positive")
    # P2's CV does not contain the evidence the (synthetic) judges cited: those votes are INVALID, so the
    # employer side stays unknown instead of becoming a positive label.
    assert p2["candidate_label"] is None and p2["employer_label"] is None and p2["pair_status"] == "both_unknown"
    assert p2["label_status"][S.EMPLOYER] == "insufficient_valid_votes"
    assert res["stats"]["order_flip_rate"][S.EMPLOYER]["flip_rate"] == 0.0
    assert res["stats"]["judge_valid_rate"]["fake1"]["rate"] == 0.75  # 2 of 8 votes rejected (evidence not in P2's CV)
    assert ("evidence_not_in_resume", 2) in res["stats"]["judge_valid_rate"]["fake1"]["top_problems"]
    from dpgnn_labels.export import validate_export

    assert validate_export(tmp_path / "panel_directional_labels.jsonl", store)["ok"]


def test_judge_records_carry_provenance_and_raw_replies_stay_separate(store, tmp_path):
    PL.run_panel([("J1", "P1")], store, fake_judges()[:1], tmp_path, approved_by_user=True, repetitions=1)
    rec = json.loads((tmp_path / "votes" / "fake1.jsonl").read_text().splitlines()[0])
    for k in ("judge", "model_family", "model_version", "rubric_version", "rubric_sha256", "prompt_sha256", "seed", "direction"):
        assert rec[k] not in (None, "")
    assert "raw" not in rec and (tmp_path / "raw" / "fake1.jsonl").exists()
    assert rec["votes"][0]["presentation_index"] == 0


def test_a_failing_judge_is_recorded_and_never_counted(store, tmp_path):
    bad = [{"name": "broken", "cmd": [sys.executable, "-c", "print('not json at all')"], "input": "stdin", "timeout": 30}]
    s = PL.run_panel([("J1", "P1")], store, bad, tmp_path, approved_by_user=True, repetitions=1)
    assert s == {"batches_error": 2} and PL.load_votes(tmp_path / "votes") == []
