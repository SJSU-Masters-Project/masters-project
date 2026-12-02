"""Freshness, lease/failure behaviour and read-time validation of stored results.

Real worker + real API. Direct Mongo writes below are labelled FAULT INJECTION: they damage or
age a stored row to prove the *reader/worker* reacts honestly; they never create the result
under test (every result under test was produced by the real engine).
"""

import contextlib
import copy
import time
from datetime import UTC, datetime, timedelta

import pytest
import qs_lib as qs

HINT = "stage-B runtime unavailable: no result to test (runtime blocker, not a pass)"


@pytest.fixture(scope="module")
def fresh(stack, world, cfg):
    cands = {}
    for label, row in zip(("F1", "F2"), qs.m.pick_cvs(cfg, 6)[4:6], strict=True):
        user = (f"qs-fresh-{label.lower()}@example.test", "candidate")
        cands[label] = qs.m.upload_candidate(stack, user, row, label)
    return cands


def _result_or_fail(resp):
    b = resp.body
    assert b["status"] in qs.TERMINAL, b
    assert b["result"] is not None, f"{HINT}; status={b['status']} error={b.get('error')}"
    return b["result"]


@pytest.fixture(scope="module")
def base(stack, world, fresh, worker_env):
    f1, job = fresh["F1"], world["jobs"][0]
    rid, resp, cp = qs.request_and_run(stack, f1["user"], job["portal_id"], **worker_env)
    return {"run_id": rid, "resp": resp, "cp": cp, "cand": f1, "job": job}


def _rotate(text):
    cut = text.index(" ", len(text) // 2)
    return text[cut + 1 :] + " " + text[:cut]  # pure reordering of original Djinni text


@contextlib.contextmanager
def patched_run(stack, run_id, mutate):
    """FAULT INJECTION: mutate the stored result of a terminal run, always restore."""
    col = stack.db.screening_runs
    original = col.find_one({"_id": qs.oid(run_id)})
    doc = copy.deepcopy(original)
    mutate(doc["result"])
    col.replace_one({"_id": original["_id"]}, doc)
    try:
        yield
    finally:
        col.replace_one({"_id": original["_id"]}, original)


# ------------------------------------------------------------------- source edit -> stale
def test_baseline_run_is_terminal_and_current(base, stack, worker_env):
    assert base["cp"].returncode == 0, base["cp"].stderr[-1500:]
    r = _result_or_fail(base["resp"])
    assert base["resp"].body["status"] in ("done", "partial") and r["execution_mode"] == "live"


def test_candidate_source_edit_marks_old_run_stale_and_rerun_binds_new_revisions(
    stack, base, worker_env
):
    f1, job, old = base["cand"], base["job"], base["resp"].body
    cur = stack.db.resumes.find_one({"_id": qs.oid(f1["resume_id"])})["text"]
    up = stack.client.post(
        "/v1/resumes",
        user=f1["user"],
        files={"file": ("reordered.docx", qs.make_docx(_rotate(cur)), "application/octet-stream")},
    )
    assert up.status == 201 and up.body["text_status"] == "done", up.raw
    prof = stack.client.get("/v1/profiles/me", user=f1["user"]).body
    body = {
        "personal": prof["personal"],
        "career": {**prof["career"], "resumeId": up.body["id"]},
        "jobPreferences": prof["jobPreferences"],
    }
    assert stack.client.put("/v1/profiles/me", user=f1["user"], body=body).status == 200

    stale = qs.get_run(stack, f1["user"], base["run_id"]).body
    assert stale["status"] == "stale" and stale["result"] is None, "old result shown as current"
    row = stack.db.screening_runs.find_one({"_id": qs.oid(base["run_id"])})
    assert row["status"] in ("done", "partial"), "stale is a read-time view, not a queue transition"
    assert row["result"] is not None, "history is preserved"

    time.sleep(1.1)
    rid, resp, cp = qs.request_and_run(stack, f1["user"], job["portal_id"], **worker_env)
    new = resp.body
    assert rid != base["run_id"] and new["candidate_revision"] != old["candidate_revision"]
    assert new["job_revision"] == old["job_revision"]
    r = _result_or_fail(resp)
    sources = qs.rebuild_sources(stack.db, f1["user_id"], job["portal_id"], stack.cfg.backend_dir)
    assert qs.check_quotes(r, sources) == [] and qs.check_result_equations(r) == []
    # the new run's quotes are bound to the NEW resume text hash (checked above); old stays as is
    assert row["candidate_revision"] == old["candidate_revision"]


def test_job_edit_marks_run_stale_and_rerun_binds_new_job_revision(stack, world, fresh, worker_env):
    f2, job = fresh["F2"], world["jobs"][1]
    rid, resp, _ = qs.request_and_run(stack, f2["user"], job["portal_id"], **worker_env)
    old = resp.body
    assert old["status"] in qs.TERMINAL
    desc = stack.db.jobs.find_one({"_id": qs.oid(job["portal_id"])})["description"]
    r = stack.client.patch(
        f"/v1/jobs/{job['portal_id']}", user=world["employer"], body={"description": _rotate(desc)}
    )
    assert r.status == 200, r.raw
    now = qs.get_run(stack, f2["user"], rid).body
    assert now["status"] == "stale" and now["result"] is None
    time.sleep(1.1)
    rid2, resp2, _ = qs.request_and_run(stack, f2["user"], job["portal_id"], **worker_env)
    assert rid2 != rid and resp2.body["job_revision"] != old["job_revision"]
    assert resp2.body["candidate_revision"] == old["candidate_revision"]


def test_closed_job_makes_old_result_stale_and_blocks_new_requests(stack, world, fresh):
    job = world["jobs"][2]
    f2 = fresh["F2"]
    rid = qs.request_screening(stack, f2["user"], job["portal_id"]).body["run_id"]
    assert (
        stack.client.post(f"/v1/jobs/{job['portal_id']}/close", user=world["employer"]).status
        == 200
    )
    assert qs.request_screening(stack, f2["user"], job["portal_id"]).status in (404, 409)
    got = qs.get_run(stack, f2["user"], rid)
    assert got.status == 200 and got.body["result"] is None
    stack.db.screening_runs.update_one({"_id": qs.oid(rid)}, {"$set": {"status": "failed"}})  # tidy


# ---------------------------------------------------------------- lease behaviour (queue)
def test_expired_lease_is_failed_by_the_worker_and_frees_the_pair(stack, world, cfg, worker_env):
    user = ("qs-lease-a@example.test", "candidate")
    cv = qs.m.pick_cvs(cfg, 8)[6]
    cand = qs.m.upload_candidate(stack, user, cv, "LA")
    job = world["jobs"][0]
    rid = qs.request_screening(stack, user, job["portal_id"]).body["run_id"]
    past = datetime.now(UTC) - timedelta(minutes=30)
    stack.db.screening_runs.update_one(
        {"_id": qs.oid(rid)},
        {"$set": {"status": "running", "started_at": past, "claim_token": "qa-dead-worker",
                  "lease_until": past + timedelta(minutes=15)}},
    )  # fmt: skip
    assert qs.request_screening(stack, user, job["portal_id"]).status == 409  # still "active"
    stack.run_worker("--once", **worker_env)
    row = stack.db.screening_runs.find_one({"_id": qs.oid(rid)})
    assert row["status"] == "failed" and row["error"]["code"] == "worker_lease_expired", row[
        "error"
    ]
    assert row["result"] is None
    resp = qs.get_run(stack, user, rid).body
    assert resp["status"] == "failed" and resp["result"] is None
    assert "qa-dead-worker" not in str(resp) and "/Users/" not in str(resp)
    again = qs.request_screening(stack, user, job["portal_id"])  # pair freed -> new request OK
    assert again.status == 202, again.raw
    stack.db.screening_runs.update_one(
        {"_id": qs.oid(again.body["run_id"])}, {"$set": {"status": "failed"}}
    )
    assert cand["user_id"]


def test_unexpired_lease_is_never_overwritten(stack, world, cfg, worker_env):
    user = ("qs-lease-b@example.test", "candidate")
    qs.m.upload_candidate(stack, user, qs.m.pick_cvs(cfg, 9)[7], "LB")
    job = world["jobs"][1]
    rid = qs.request_screening(stack, user, job["portal_id"]).body["run_id"]
    soon = datetime.now(UTC) + timedelta(minutes=10)
    stack.db.screening_runs.update_one(
        {"_id": qs.oid(rid)},
        {
            "$set": {
                "status": "running",
                "started_at": datetime.now(UTC),
                "claim_token": "qa-live-holder",
                "lease_until": soon,
            }
        },
    )
    before = stack.db.screening_runs.find_one({"_id": qs.oid(rid)})
    stack.run_worker("--once", **worker_env)
    after = stack.db.screening_runs.find_one({"_id": qs.oid(rid)})
    assert after["status"] == "running" and after["claim_token"] == "qa-live-holder"
    assert after["lease_until"] == before["lease_until"] and after["result"] is None
    stack.db.screening_runs.update_one({"_id": qs.oid(rid)}, {"$set": {"status": "failed"}})


# ---------------------------------------------------------------- real failure behaviour
def _run_with_env(stack, world, fresh, job_idx, worker_env, **env):
    cand = fresh["F1"]
    job = world["jobs"][job_idx]
    stack.db.screening_runs.update_many(
        {"candidate_user_id": qs.oid(cand["user_id"]), "job_id": qs.oid(job["portal_id"]),
         "status": {"$in": ["requested", "running"]}},
        {"$set": {"status": "failed"}},
    )  # fmt: skip
    return qs.request_and_run(stack, cand["user"], job["portal_id"], **{**worker_env, **env})


def test_model_outage_never_fabricates_u_or_t_credit(stack, world, fresh, proxy, worker_env):
    """Real engine, LLM unreachable (proxy in 'down' mode, or a closed port if no proxy)."""
    env = {"SCREENING_LLM_BASE_URL": "http://127.0.0.1:1/v1"}
    if proxy:
        proxy.mode, env = "down", {}
    try:
        rid, resp, cp = _run_with_env(stack, world, fresh, 0, worker_env, **env)
    finally:
        if proxy:
            proxy.mode = "pass"
    b = resp.body
    assert b["status"] in qs.TERMINAL and cp.returncode == 0, (b, cp.stderr[-800:])
    r = b["result"]
    if r is None:
        assert b["status"] == "failed" and b["error"]["code"], "failure must carry a sanitized code"
        return
    assert r["execution_mode"] == "live"
    non_b = [e for e in r["evidence"] if e["origin"] != "B" and e["status"] == "accepted"]
    assert not non_b, "accepted U/T evidence without a working LLM"
    needed = [k for k, v in r["stages"].items() if k != "B" and v["status"] != "not_needed"]
    for k in needed:
        assert r["stages"][k]["status"] in ("unavailable", "model_error", "budget_exceeded"), r[
            "stages"
        ]
        assert r["stages"][k]["reason"]
    if needed:
        assert b["status"] == "partial"
        assert r["configurations"]["BTU"]["status"] != "ready"
    assert qs.check_result_equations(r) == []
    blob = resp.raw
    assert "127.0.0.1:1" not in blob and "/Users/" not in blob


def test_missing_knowledge_assets_yield_explicit_unavailable_not_a_fallback(
    stack, world, fresh, worker_env
):
    rid, resp, cp = _run_with_env(
        stack, world, fresh, 0, worker_env, SCREENING_ESCO_DIR="/nonexistent-qa-esco"
    )
    b = resp.body
    assert b["status"] in ("failed", "partial"), b["status"]
    assert "/nonexistent-qa-esco" not in resp.raw and "/Users/" not in resp.raw
    if b["result"] is None:
        assert b["error"]["code"] and b["status"] == "failed"
    else:
        r = b["result"]
        assert r["execution_mode"] == "live"
        assert r["stages"]["B"]["status"] != "ready", "B claimed ready without its knowledge assets"
        assert all(c["status"] != "ready" for c in r["configurations"].values())


def test_call_budget_exhaustion_is_visible_and_partial(stack, world, fresh, worker_env):
    rid, resp, _ = _run_with_env(
        stack, world, fresh, 0, worker_env, SCREENING_MAX_CALLS_PER_RUN="1"
    )
    r = resp.body["result"]
    if r is None or not any(v["status"] == "budget_exceeded" for v in r["stages"].values()):
        pytest.skip("not exercised: this pair needed <=1 LLM call or no runtime (report as such)")
    assert resp.body["status"] == "partial"
    assert qs.check_result_equations(r) == []


# --------------------------------------------------- read-time validation of stored results
def _fresh_current(stack, base):
    """Latest NON-stale terminal run for F1/job0 (the earlier one was staled by the edit)."""
    row = stack.db.screening_runs.find_one(
        {
            "candidate_user_id": qs.oid(base["cand"]["user_id"]),
            "job_id": qs.oid(base["job"]["portal_id"]),
            "status": {"$in": ["done", "partial"]},
        },
        sort=[("created_at", -1)],
    )
    assert row is not None, HINT
    return str(row["_id"])


def test_poisoned_quote_is_409_and_never_returned(stack, base):
    rid = _fresh_current(stack, base)
    res = qs.get_run(stack, base["cand"]["user"], rid).body["result"]
    assert res is not None, HINT
    quotes = [q for r in res["requirements"] for q in r.get("source_mentions") or []]
    assert quotes, "no quote to poison (no requirement mention extracted)"

    def poison(result):
        result["requirements"][0]["source_mentions"][0]["quote"] = "POISONED-QUOTE-QA"

    with patched_run(stack, rid, poison):
        g = qs.get_run(stack, base["cand"]["user"], rid)
    assert g.status == 409 and g.body["error"]["code"] == "screening_evidence_invalid", g.raw
    assert "POISONED-QUOTE-QA" not in g.raw


def test_inflated_credit_or_stage_mismatch_is_rejected_on_read(stack, base):
    rid = _fresh_current(stack, base)
    res = qs.get_run(stack, base["cand"]["user"], rid).body["result"]
    assert res is not None, HINT

    def wrong_score(result):
        result["configurations"]["B"]["score"] = 0.999
        result["configurations"]["B"]["advances"] = True

    with patched_run(stack, rid, wrong_score):
        g = qs.get_run(stack, base["cand"]["user"], rid)
    assert g.status == 409 and g.body["error"]["code"] == "screening_evidence_invalid", g.raw

    def stage_down(result):
        result["stages"]["U"]["status"] = "unavailable"
        result["stages"]["U"]["reason"] = "x"

    if res["configurations"]["BU"]["status"] == "ready":
        with patched_run(stack, rid, stage_down):
            g = qs.get_run(stack, base["cand"]["user"], rid)
        assert g.status == 409, "BU ready while stage U unavailable was presented"
