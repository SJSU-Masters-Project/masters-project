"""AC2/AC3: changed inputs force a new source revision and real recomputation; closed jobs,
stale sources, failed runs. Runs LAST (it mutates the shared pool) and uses candidate C only.

Order matters inside this module: each test builds on the state left by the previous one.
"""

import time

import qa_lib as q
from conftest import independent_scores

STATE: dict = {}

# SYNTHETIC fault-injection edits: user-controlled profile headlines used only to change a
# scoring input of an imported local copy (a software-refresh test, never a benchmark label).
SYNTHETIC_EDIT_1 = "SYNTHETIC edit 1"
SYNTHETIC_EDIT_2 = "SYNTHETIC edit 2 (after request, before claim)"


def _rotate(text: str) -> str:
    """Reorder original text (second half first). No words are invented: the edit is a pure
    reordering of the Djinni document, which moves content into MiniLM's 256-token window."""
    cut = text.index(" ", len(text) // 2)
    return text[cut + 1 :] + " " + text[:cut]


def _scores(stack, run_id):
    return {str(r["job_id"]): r for r in stack.db.match_scores.find({"run_id": q.oid(run_id)})}


def _put_profile(stack, C, **career_changes):
    cur = stack.client.get("/v1/profiles/me", user=C["user"]).body
    body = {
        "personal": cur["personal"],
        "career": {**cur["career"], **career_changes},
        "jobPreferences": cur["jobPreferences"],
    }
    r = stack.client.put("/v1/profiles/me", user=C["user"], body=body)
    assert r.status == 200, r.raw


def test_01_baseline_run_for_C(stack, C):
    run_id, run, cp = q.run_and_wait(stack, C["user"])
    assert cp.returncode == 0, cp.stderr[-1500:]
    assert run.body["status"] == "done", run.raw
    STATE["run1"] = run_id
    STATE["rows1"] = _scores(stack, run_id)
    assert len(STATE["rows1"]) == run.body["result_count"] > 0


def test_02_profile_edit_makes_old_run_stale_and_hides_old_results(stack, C):
    _put_profile(stack, C, headline=SYNTHETIC_EDIT_1)
    r = stack.client.get(f"/v1/me/matching-runs/{STATE['run1']}", user=C["user"])
    assert r.body["status"] == "stale", r.raw
    m = stack.client.get(f"/v1/me/matches?run_id={STATE['run1']}", user=C["user"])
    assert m.body["status"] == "stale" and m.body["items"] == []
    d = stack.client.get("/v1/me/matches", user=C["user"])
    assert d.body["items"] == [], "stale results must not be silently shown as current"


def test_03_rerun_has_new_revision_and_genuinely_recomputed_scores(stack, cfg, C):
    time.sleep(1.1)  # distinct created_at at second resolution
    run_id, run, cp = q.run_and_wait(stack, C["user"])
    assert cp.returncode == 0 and run.body["status"] == "done", (run.raw, cp.stderr[-1500:])
    assert run_id != STATE["run1"]
    rows2 = _scores(stack, run_id)
    rows1 = STATE["rows1"]
    assert set(rows2) == set(rows1)
    old_rev = {r["candidate_revision"] for r in rows1.values()}
    new_rev = {r["candidate_revision"] for r in rows2.values()}
    assert len(old_rev) == len(new_rev) == 1 and old_rev != new_rev, "source revision unchanged"
    # old run's rows were not overwritten in place
    assert {j: r["score"] for j, r in _scores(stack, STATE["run1"]).items()} == {
        j: r["score"] for j, r in rows1.items()
    }
    # new numbers equal an independent recompute from the *current* sources
    ref = independent_scores(stack, cfg, C["user_id"], list(rows2))
    worst = max(abs(rows2[j]["score"] - ref["scores"][j]) for j in rows2)
    assert worst < 1e-4, worst
    changed = sum(abs(rows2[j]["score"] - rows1[j]["score"]) > 1e-7 for j in rows2)
    q.note(f"candidate edit: {changed}/{len(rows2)} scores moved numerically")
    STATE.update(run2=run_id, rows2=rows2)


def test_03b_swapping_to_an_edited_resume_changes_revision_and_moves_scores(stack, cfg, C):
    """A user uploads a reordered copy of their CV (same words) and selects it as primary."""
    cur = stack.db.resumes.find_one({"_id": q.oid(C["resume_id"])})
    edited = _rotate(cur["text"])
    up = stack.client.post(
        "/v1/resumes",
        user=C["user"],
        files={"file": ("edited.docx", q.make_docx(edited), "application/octet-stream")},
    )
    assert up.status == 201 and up.body["text_status"] == "done", up.raw
    _put_profile(stack, C, resumeId=up.body["id"])
    time.sleep(1.1)
    run_id, run, cp = q.run_and_wait(stack, C["user"])
    assert run.body["status"] == "done", (run.raw, cp.stderr[-1500:])
    rows, before = _scores(stack, run_id), STATE["rows2"]
    assert {r["candidate_revision"] for r in rows.values()} != {
        r["candidate_revision"] for r in before.values()
    }
    ref = independent_scores(stack, cfg, C["user_id"], list(rows))
    assert max(abs(rows[j]["score"] - ref["scores"][j]) for j in rows) < 1e-4
    moved = sum(abs(rows[j]["score"] - before[j]["score"]) > 1e-4 for j in rows)
    assert moved >= 1, "resume text changed inside the model window but no score moved"
    q.note(f"resume swap: {moved}/{len(rows)} scores moved")
    STATE.update(run2=run_id, rows2=rows, resume_id=up.body["id"])


def test_04_job_description_edit_changes_job_revision_and_recomputes(stack, cfg, world, C):
    jid = world.jobs[1]["portal_id"]
    old = stack.db.jobs.find_one({"_id": q.oid(jid)})["description"]
    new = _rotate(old)
    r = stack.client.patch(f"/v1/jobs/{jid}", user=world.employer, body={"description": new})
    assert r.status == 200, r.raw
    run = stack.client.get(f"/v1/me/matching-runs/{STATE['run2']}", user=C["user"])
    assert run.body["status"] == "stale", "pool revision change must stale the previous run"
    time.sleep(1.1)
    run3, got, cp = q.run_and_wait(stack, C["user"])
    assert got.body["status"] == "done", (got.raw, cp.stderr[-1500:])
    rows3, rows2 = _scores(stack, run3), STATE["rows2"]
    assert rows3[jid]["job_revision"] != rows2[jid]["job_revision"]
    others = [j for j in rows3 if j != jid]
    assert all(rows3[j]["job_revision"] == rows2[j]["job_revision"] for j in others)
    ref = independent_scores(stack, cfg, C["user_id"], [jid])
    assert abs(rows3[jid]["score"] - ref["scores"][jid]) < 1e-4
    moved = abs(rows3[jid]["score"] - rows2[jid]["score"])
    assert moved > 1e-4, "edited job text inside the model window did not change its score"
    STATE.update(run3=run3, rows3=rows3)


def test_05_changed_source_text_invalidates_old_quotes(stack, C):
    """Explanation quotes bound to the old resume text must not survive a source change."""
    run3 = STATE["run3"]
    item = next(
        i
        for i in q.all_matches(stack, C["user"], run3)
        if q.explanation(stack, C["user"], run3, i["job"]["id"], C["user_id"]).body["evidence"]
    )
    jid = item["job"]["id"]
    ok = q.explanation(stack, C["user"], run3, jid, C["user_id"])
    assert ok.status == 200
    resume = stack.db.resumes.find_one({"_id": q.oid(STATE["resume_id"])})
    stack.db.resumes.update_one({"_id": resume["_id"]}, {"$set": {"text": "X" + resume["text"]}})
    try:
        r = q.explanation(stack, C["user"], run3, jid, C["user_id"])
        assert r.status == 409 and r.body["error"]["code"] == "matching_result_stale", r.raw
        m = stack.client.get(f"/v1/me/matches?run_id={run3}", user=C["user"])
        assert m.body["status"] == "stale" and m.body["items"] == []
    finally:
        stack.db.resumes.replace_one({"_id": resume["_id"]}, resume)


def test_06_closed_job_leaves_recommendations_and_old_runs(stack, world, C):
    run3 = STATE["run3"]
    jid = world.jobs[2]["portal_id"]
    assert jid in {i["job"]["id"] for i in q.all_matches(stack, C["user"], run3)}
    assert stack.client.post(f"/v1/jobs/{jid}/close", user=world.employer).status == 200
    # explicit old run: no longer current, closed job not shown as a current recommendation
    old = stack.client.get(f"/v1/me/matches?run_id={run3}&limit=100", user=C["user"])
    assert not (old.body["status"] == "done" and jid in {i["job"]["id"] for i in old.body["items"]})
    e = q.explanation(stack, C["user"], run3, jid, C["user_id"])
    assert not (e.status == 200 and e.body.get("explanation_status") == "ready")
    time.sleep(1.1)
    run4, got, cp = q.run_and_wait(stack, C["user"])
    assert got.body["status"] == "done", (got.raw, cp.stderr[-1500:])
    ids = {i["job"]["id"] for i in q.all_matches(stack, C["user"], run4)}
    assert jid not in ids and len(ids) == len(STATE["rows3"]) - 1
    assert q.explanation(stack, C["user"], run4, jid, C["user_id"]).status == 404
    STATE["run4"] = run4


def test_07_input_changed_during_wait_fails_the_run_cleanly(stack, C):
    time.sleep(1.1)
    req = q.request_run(stack, C["user"])
    assert req.status == 202, req.raw
    rid = req.body["run_id"]
    _put_profile(stack, C, headline=SYNTHETIC_EDIT_2)
    cp = stack.run_worker("--drain")
    run = stack.client.get(f"/v1/me/matching-runs/{rid}", user=C["user"]).body
    assert run["status"] == "failed", (run, cp.stderr[-800:])
    assert run["error"]["code"] == "input_changed"
    assert "/Users/" not in str(run) and "Traceback" not in str(run)
    assert stack.db.match_scores.count_documents({"run_id": q.oid(rid)}) == 0
    m = stack.client.get(f"/v1/me/matches?run_id={rid}", user=C["user"])
    assert m.body["status"] == "failed" and m.body["items"] == []
    assert stack.client.get("/v1/me/matches", user=C["user"]).body["run_id"] != rid
    jid = next(iter(STATE["rows3"]))
    e = q.explanation(stack, C["user"], rid, jid, C["user_id"])
    assert e.status == 409 and e.body["error"]["code"] == "matching_run_failed", e.raw


def test_08_model_failure_is_a_failed_run_with_sanitized_error(stack, C):
    time.sleep(1.1)
    req = q.request_run(stack, C["user"])
    assert req.status == 202, req.raw
    rid = req.body["run_id"]
    bogus = "/nonexistent/qa-bogus-minilm-checkpoint"
    cp = stack.run_worker("--drain", MATCHING_MINILM_PATH=bogus)
    run = stack.client.get(f"/v1/me/matching-runs/{rid}", user=C["user"]).body
    assert run["status"] == "failed", (run, cp.stderr[-800:])
    assert run["error"]["code"]
    leaked = [s for s in (bogus, "/Users/", "Traceback", "qa-bogus") if s in str(run)]
    assert not leaked, leaked
    assert stack.db.match_scores.count_documents({"run_id": q.oid(rid)}) == 0
    # no silent fallback to cached/other-model scores under the requested name
    assert stack.client.get(f"/v1/me/matches?run_id={rid}", user=C["user"]).body["items"] == []
    # a later healthy run still works (the failure did not wedge the queue / active-run index)
    _, got, _ = q.run_and_wait(stack, C["user"])
    assert got.body["status"] == "done", got.raw


def test_09_deleted_resume_makes_prior_results_stale(stack, C):
    cur = stack.client.get("/v1/me/matches", user=C["user"]).body
    assert cur["status"] == "done"
    rid = cur["run_id"]
    d = stack.client.request("DELETE", f"/v1/resumes/{STATE['resume_id']}", user=C["user"])
    assert d.status == 204, d.raw
    r = stack.client.get(f"/v1/me/matching-runs/{rid}", user=C["user"]).body
    assert r["status"] == "stale", r
    assert stack.client.get("/v1/me/matches", user=C["user"]).body["items"] == []
