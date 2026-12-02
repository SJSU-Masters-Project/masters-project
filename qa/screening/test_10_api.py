"""API acceptance: auth/ownership, validation, atomic duplicates, no inference in HTTP,
capabilities. No worker is started in this module, so every run stays `requested`.
"""

import threading
import time
from datetime import UTC, datetime, timedelta

import pytest
import qs_lib as qs

MISSING = "0" * 24
BAD = "not-an-objectid"


def _post(stack, user, body):
    return stack.client.post("/v1/me/screening-runs", user=user, body=body)


# ------------------------------------------------------------------ auth / roles / ownership
@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/v1/me/screening-runs"),
        ("GET", f"/v1/me/screening-runs/{MISSING}"),
        ("GET", "/v1/me/screening-capabilities"),
    ],
)
def test_unauthenticated_is_401(stack, world, method, path):
    r = stack.client.request(method, path, body={"job_id": MISSING} if method == "POST" else None)
    assert r.status == 401 and "error" in r.body, (path, r.status, r.raw)


@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/v1/me/screening-runs"),
        ("GET", f"/v1/me/screening-runs/{MISSING}"),
        ("GET", "/v1/me/screening-capabilities"),
    ],
)
def test_employer_is_403(stack, world, method, path):
    body = {"job_id": MISSING} if method == "POST" else None
    r = stack.client.request(method, path, user=world["employer"], body=body)
    assert r.status == 403, (path, r.status, r.raw)


@pytest.mark.parametrize("extra", ["candidate_id", "user_id", "candidate_user_id", "url", "model"])
def test_unknown_or_actor_fields_are_rejected(stack, A, B, jobs, extra):
    r = _post(stack, A["user"], {"job_id": jobs[0]["portal_id"], extra: B["user_id"]})
    assert r.status == 400 and r.body["error"]["code"] == "validation_error", r.raw


@pytest.mark.parametrize("body", [{}, {"job_id": 123}, {"job_id": None}, [], "x"])
def test_malformed_bodies_are_400(stack, A, body):
    r = _post(stack, A["user"], body)
    assert r.status == 400 and r.body["error"]["code"] == "validation_error", (body, r.raw)


@pytest.mark.parametrize("job_id", [MISSING, BAD])
def test_unknown_or_malformed_job_is_404(stack, A, job_id):
    r = _post(stack, A["user"], {"job_id": job_id})
    assert r.status == 404, r.raw


def test_draft_and_closed_jobs_are_404(stack, world, A, jobs):
    e = world["employer"]
    payload = dict(jobs[0]["payload"], title="QA draft job (Djinni text)")
    draft = stack.client.post("/v1/jobs", user=e, body=payload).body["id"]
    assert _post(stack, A["user"], {"job_id": draft}).status == 404  # draft: not open
    stack.client.post(f"/v1/jobs/{draft}/publish", user=e)
    assert stack.client.post(f"/v1/jobs/{draft}/close", user=e).status == 200
    assert _post(stack, A["user"], {"job_id": draft}).status == 404  # closed


def test_candidate_without_resume_or_profile_gets_409_input_unavailable(stack, jobs):
    nobody = ("qs-no-profile@example.test", "candidate")
    r = _post(stack, nobody, {"job_id": jobs[0]["portal_id"]})
    assert r.status == 409, r.raw
    assert r.body["error"]["code"] == "screening_input_unavailable"
    assert r.body["error"]["details"].get("reason")
    assert (
        stack.db.screening_runs.count_documents({"candidate_user_id": qs.oid(_uid(stack, nobody))})
        == 0
    )


def _uid(stack, user):
    return stack.client.get("/v1/me", user=user).body["id"]


# --------------------------------------------------------------------- 202 + stored shape
def test_request_is_202_requested_live_and_bound_to_current_revisions(stack, A, jobs):
    r = _post(stack, A["user"], {"job_id": jobs[0]["portal_id"]})
    assert r.status == 202, r.raw
    assert set(r.body) == {"run_id", "status", "candidate_id", "job_id", "execution_mode"}
    assert r.body["status"] == "requested" and r.body["execution_mode"] == "live"
    assert r.body["candidate_id"] == A["user_id"] and r.body["job_id"] == jobs[0]["portal_id"]
    row = stack.db.screening_runs.find_one({"_id": qs.oid(r.body["run_id"])})
    assert row["schema_version"] == "screening.v1" and row["execution_mode"] == "live"
    assert str(row["candidate_user_id"]) == str(row["requested_by"]) == A["user_id"]
    assert row["status"] == "requested" and row["result"] is None and row["error"] is None
    assert row["claim_token"] is None and row["lease_until"] is None
    assert len(row["candidate_revision"]) == 64 and len(row["job_revision"]) == 64
    STATE["run1"] = r.body["run_id"]


STATE: dict = {}


def test_http_does_no_inference_and_exposes_only_safe_fields(stack, A, jobs):
    time.sleep(1.5)
    g = qs.get_run(stack, A["user"], STATE["run1"])
    assert g.status == 200, g.raw
    b = g.body
    assert b["status"] == "requested" and b["result"] is None and b["error"] is None
    assert b["progress"] is None and b["started_at"] is None and b["finished_at"] is None
    assert b["execution_mode"] == "live" and b["created_at"]
    assert set(b) >= {"run_id", "candidate_id", "job_id", "candidate_revision", "job_revision"}
    low = g.raw.lower()
    assert not any(x in low for x in ("claim_token", "lease_until", "/users/", "api_key", "prompt"))


def test_other_users_run_is_404(stack, B, world):
    assert qs.get_run(stack, B["user"], STATE["run1"]).status == 404
    assert qs.get_run(stack, B["user"], BAD).status == 404
    assert qs.get_run(stack, B["user"], MISSING).status == 404


# -------------------------------------------------------------------- atomic duplicate request
def test_concurrent_duplicate_requests_create_exactly_one_active_run(stack, B, jobs):
    job = jobs[1]["portal_id"]
    results, barrier = [], threading.Barrier(12)

    def fire():
        barrier.wait()
        results.append(_post(stack, B["user"], {"job_id": job}))

    threads = [threading.Thread(target=fire) for _ in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    codes = sorted(r.status for r in results)
    assert codes.count(202) == 1 and codes.count(409) == 11, codes
    winner = next(r.body["run_id"] for r in results if r.status == 202)
    for r in results:
        if r.status == 409:
            assert r.body["error"]["code"] == "screening_run_in_progress"
            assert r.body["error"]["details"]["run_id"] == winner
    active = stack.db.screening_runs.count_documents(
        {
            "candidate_user_id": qs.oid(B["user_id"]),
            "job_id": qs.oid(job),
            "status": {"$in": ["requested", "running"]},
        }
    )
    assert active == 1


def test_duplicate_scope_is_per_candidate_and_per_job(stack, A, B, jobs):
    # A already has an active run for job0; B has one for job1 (previous tests).
    assert _post(stack, A["user"], {"job_id": jobs[0]["portal_id"]}).status == 409
    assert _post(stack, B["user"], {"job_id": jobs[0]["portal_id"]}).status == 202  # other user
    assert _post(stack, A["user"], {"job_id": jobs[2]["portal_id"]}).status == 202  # other job


# ------------------------------------------------------------------------- capabilities
def test_capabilities_unavailable_without_worker_heartbeat(stack, A):
    stack.db.screening_runtime.delete_many({})
    r = qs.capabilities(stack, A["user"])
    assert r.status == 200, r.raw
    b = r.body
    assert b["schema_version"] == "screening.v1" and b["worker_status"] == "unavailable"
    assert set(b["stages"]) == {"B", "U", "T"}
    assert all(set(s) >= {"status", "reason"} for s in b["stages"].values())
    assert not any(s["status"] == "ready" for s in b["stages"].values())


READY = {"B": "ready", "U": "ready", "T": "ready"}
B_ONLY = {"B": "ready", "U": "unavailable", "T": "unavailable"}
NONE_READY = {"B": "unavailable", "U": "unavailable", "T": "unavailable"}


@pytest.mark.parametrize(
    "age_s,reported,stages,expected",
    [
        (5, "ready", READY, "ready"),
        (5, "partial", B_ONLY, "partial"),
        (5, "ready", B_ONLY, "partial"),  # worker over-claims: API must not advertise ready
        (5, "ready", NONE_READY, "unavailable"),
        (500, "ready", READY, "unavailable"),  # stale heartbeat (> 120 s)
    ],
)
def test_capabilities_follow_heartbeat_freshness_and_never_invent_readiness(
    stack, A, age_s, reported, stages, expected
):
    """FAULT INJECTION: the heartbeat is written directly (the API only reads it)."""
    stack.db.screening_runtime.replace_one(
        {"_id": "default"},
        {
            "_id": "default",
            "updated_at": datetime.now(UTC) - timedelta(seconds=age_s),
            "worker_status": reported,
            "stages": {k: {"status": v, "reason": None} for k, v in stages.items()},
        },
        upsert=True,
    )
    r = qs.capabilities(stack, A["user"]).body
    assert r["worker_status"] == expected
    assert r["updated_at"] is not None or expected == "unavailable"
    blob = str(r).lower()
    assert "/users/" not in blob and "api_key" not in blob and "http" not in blob
    stack.db.screening_runtime.delete_many({})
