"""AC3/AC4: exact source quotations, source honesty, and rejection of stale / mixed / partial data.

Tamper tests inject a fault into one stored row, assert the *reader* refuses to present it as
current, then restore the row. They prove defensive behaviour of the API; they never replace
the worker (every row under test was produced by the real worker in test_10_flow's run).
"""

import contextlib
import copy

import pytest
import qa_lib as q
from bson import ObjectId


def _required(stack, job_id):
    doc = stack.db.jobs.find_one({"_id": q.oid(job_id)})
    req = [s["name"] for s in doc["skills"] if s["required"]]
    opt = [s["name"] for s in doc["skills"] if not s["required"]]
    return req, opt


def _exp_doc(stack, run_id, job_id, user_id):
    return stack.db.explanations.find_one(
        {"run_id": q.oid(run_id), "job_id": q.oid(job_id), "candidate_user_id": q.oid(user_id)}
    )


@contextlib.contextmanager
def patched(col, flt, updates):
    """Apply $set updates to one document, always restoring the original document."""
    original = col.find_one(flt)
    assert original is not None, f"nothing to tamper with: {flt}"
    col.update_one({"_id": original["_id"]}, {"$set": updates})
    try:
        yield original
    finally:
        col.replace_one({"_id": original["_id"]}, original)


@pytest.fixture(scope="module")
def explanations(stack, A, first_run):
    out = {}
    for item in q.all_matches(stack, A["user"], first_run["run_id"]):
        jid = item["job"]["id"]
        r = q.explanation(stack, A["user"], first_run["run_id"], jid, A["user_id"])
        assert r.status == 200, (jid, r.raw)
        out[jid] = r.body
    return out


def test_every_explanation_belongs_to_the_same_run_candidate_and_job(explanations, first_run, A):
    for jid, e in explanations.items():
        assert e["run_id"] == first_run["run_id"]
        assert e["candidate_id"] == A["user_id"] and e["job_id"] == jid
        assert e["model"]["name"] == q.DEFAULT_MODEL


def test_every_quote_matches_its_source_text_offsets_and_hash(stack, A, explanations):
    n_items = 0
    for jid, e in explanations.items():
        for ev in e["evidence"]:
            n_items += 1
            text = q.source_text(stack.db, ev["source_kind"], ev["source_id"], A["user_id"])
            assert text is not None, (jid, ev["source_kind"], ev["source_id"])
            assert ev["text_sha256"] == q.sha(text), "stored hash is not the source's hash"
            assert type(ev["start"]) is int and type(ev["end"]) is int
            assert 0 <= ev["start"] < ev["end"] <= len(text)
            assert text[ev["start"] : ev["end"]] == ev["quote"], "quote != source[start:end]"
    assert n_items > 0, "no evidence produced at all; the check above would be vacuous"


def test_matched_and_not_evidenced_partition_the_required_skills(stack, explanations):
    for jid, e in explanations.items():
        required, optional = _required(stack, jid)
        assert sorted(e["matched_skills"] + e["not_evidenced_skills"]) == sorted(required)
        assert not set(e["matched_skills"]) & set(e["not_evidenced_skills"])
        assert {ev["requirement"] for ev in e["evidence"]} <= set(required)
        # optional / non-required skills are never promoted to requirements
        promoted = {ev["skill"] for ev in e["evidence"]} & (set(optional) - set(required))
        assert not promoted, promoted
        for ev in e["evidence"]:
            assert ev["quote"], "evidence without a quote"


def test_profile_declarations_are_never_reported_as_resume_text(stack, world, s_run):
    """Synthetic fixture S declares a skill ONLY as a profile chip; real CV text lacks it."""
    S, probe = world.synthetic, world.probe
    r = q.explanation(stack, S["user"], s_run, probe["portal_id"], S["user_id"])
    assert r.status == 200, r.raw
    resume_text = stack.db.resumes.find_one({"_id": q.oid(S["resume_id"])})["text"]
    assert not q.skill_regex(probe["profile_only"]).search(resume_text), "fixture invalid"
    evidence = r.body["evidence"]
    for ev in evidence:
        text = q.source_text(stack.db, ev["source_kind"], ev["source_id"], S["user_id"])
        assert text[ev["start"] : ev["end"]] == ev["quote"]
        if ev["skill"].lower() == probe["profile_only"].lower():
            assert ev["source_kind"] == "profile", "profile chip presented as resume evidence"
            assert ev["source_id"] != S["resume_id"]
    in_cv = [ev for ev in evidence if ev["skill"].lower() == probe["in_cv"].lower()]
    assert in_cv and in_cv[0]["source_kind"] == "resume" and in_cv[0]["source_id"] == S["resume_id"]
    assert all(e["source_kind"] != "job" for e in evidence), "job text is not candidate evidence"


def test_p0_attribution_labels_are_truthful(explanations):
    for e in explanations.values():
        assert e["evidence_kind"] == "document_evidence"
        assert e["attribution_method"] == "not_computed"
        assert e["graph_paths"] == []
        assert e["explanation_status"] in ("ready", "no_direct_evidence", "unavailable")
        blob = str({k: v for k, v in e.items() if k != "evidence"}).lower()
        assert not any(w in blob for w in ("confidence", "probab", "caused", "contribution"))


# ----------------------------------------------------------------------- tamper / mixed-run
def _job_with_evidence(explanations):
    return next(j for j, e in explanations.items() if e["evidence"])


def test_poisoned_quote_is_rejected_and_never_returned(stack, A, first_run, explanations):
    jid = _job_with_evidence(explanations)
    flt = {"run_id": q.oid(first_run["run_id"]), "job_id": q.oid(jid)}
    poisoned = copy.deepcopy(_exp_doc(stack, first_run["run_id"], jid, A["user_id"])["evidence"])
    poisoned[0]["quote"] = "POISONED-QUOTE-QA"
    with patched(stack.db.explanations, flt, {"evidence": poisoned}):
        r = q.explanation(stack, A["user"], first_run["run_id"], jid, A["user_id"])
    assert r.status == 409, r.raw
    assert r.body["error"]["code"] == "matching_evidence_invalid"
    assert "POISONED-QUOTE-QA" not in r.raw


def test_shifted_offset_is_rejected(stack, A, first_run, explanations):
    jid = _job_with_evidence(explanations)
    flt = {"run_id": q.oid(first_run["run_id"]), "job_id": q.oid(jid)}
    ev = copy.deepcopy(_exp_doc(stack, first_run["run_id"], jid, A["user_id"])["evidence"])
    ev[0]["start"] += 1
    ev[0]["end"] += 1
    with patched(stack.db.explanations, flt, {"evidence": ev}):
        r = q.explanation(stack, A["user"], first_run["run_id"], jid, A["user_id"])
    assert r.status == 409 and r.body["error"]["code"] == "matching_evidence_invalid", r.raw


@pytest.mark.parametrize("field", ["job_revision", "candidate_revision"])
def test_mixed_revision_explanation_is_stale_not_ready(stack, A, first_run, explanations, field):
    jid = next(iter(explanations))
    flt = {"run_id": q.oid(first_run["run_id"]), "job_id": q.oid(jid)}
    with patched(stack.db.explanations, flt, {field: "f" * 64}):
        r = q.explanation(stack, A["user"], first_run["run_id"], jid, A["user_id"])
    assert r.status == 409 and r.body["error"]["code"] == "matching_result_stale", r.raw


def test_score_row_with_foreign_revision_is_not_shown_as_current(stack, A, first_run):
    items = q.all_matches(stack, A["user"], first_run["run_id"])
    jid = items[0]["job"]["id"]
    flt = {"run_id": q.oid(first_run["run_id"]), "job_id": q.oid(jid)}
    with patched(stack.db.match_scores, flt, {"job_revision": "e" * 64}):
        url = f"/v1/me/matches?run_id={first_run['run_id']}&limit=100"
        r = stack.client.get(url, user=A["user"])
    assert r.status == 200
    shown = any(i["job"]["id"] == jid for i in r.body["items"])
    assert not (r.body["status"] == "done" and shown)


def test_done_run_with_missing_result_rows_is_not_presented_as_complete(stack, A, first_run):
    items = q.all_matches(stack, A["user"], first_run["run_id"])
    jid = items[-1]["job"]["id"]
    flt = {"run_id": q.oid(first_run["run_id"]), "job_id": q.oid(jid)}
    original = stack.db.match_scores.find_one(flt)
    stack.db.match_scores.delete_one({"_id": original["_id"]})
    try:
        run = stack.client.get(f"/v1/me/matching-runs/{first_run['run_id']}", user=A["user"]).body
        url = f"/v1/me/matches?run_id={first_run['run_id']}&limit=100"
        r = stack.client.get(url, user=A["user"])
        assert not (r.body["status"] == "done" and r.body["total"] != run["result_count"]), (
            "partial result set presented as a completed run"
        )
    finally:
        stack.db.match_scores.insert_one(original)


def _clone_run(stack, first_run, status, error=None):
    """Insert an unfinished run that already left a few score rows behind (a crashed worker)."""
    run = stack.db.score_runs.find_one({"_id": q.oid(first_run["run_id"])})
    new = {**run, "_id": ObjectId(), "status": status, "error": error, "result_count": 0}
    new["finished_at"] = None
    if status == "running":
        new["job_pool_revision"] = None
    stack.db.score_runs.insert_one(new)
    for row in list(stack.db.match_scores.find({"run_id": run["_id"]}).limit(3)):
        stack.db.match_scores.insert_one({**row, "_id": ObjectId(), "run_id": new["_id"]})
    return new["_id"]


@pytest.mark.parametrize(
    "status,error",
    [("running", None), ("failed", {"code": "internal_error", "message": "Matching failed."})],
)
def test_partial_writes_from_unfinished_runs_are_invisible(stack, A, first_run, status, error):
    new_id = _clone_run(stack, first_run, status, error)
    try:
        r = stack.client.get(f"/v1/me/matches?run_id={new_id}", user=A["user"])
        assert r.status == 200, r.raw
        assert r.body["status"] == status and r.body["items"] == [] and r.body["total"] == 0
        # default view stays on the last *completed* run
        d = stack.client.get("/v1/me/matches", user=A["user"]).body
        assert d["run_id"] == first_run["run_id"] and d["status"] == "done"
        jid = q.all_matches(stack, A["user"], first_run["run_id"])[0]["job"]["id"]
        e = q.explanation(stack, A["user"], str(new_id), jid, A["user_id"])
        assert e.status in (404, 409) or e.body.get("explanation_status") == "pending", e.raw
        if status == "failed":
            assert e.status in (404, 409)
    finally:
        stack.db.match_scores.delete_many({"run_id": new_id})
        stack.db.score_runs.delete_one({"_id": new_id})
