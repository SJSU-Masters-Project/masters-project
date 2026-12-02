"""AC4: authentication, role, ownership and input-spoofing boundaries."""

import pytest
import qa_lib as q

BAD_ID = "not-an-objectid"
MISSING_ID = "0" * 24


@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/v1/me/matching-runs"),
        ("GET", f"/v1/me/matching-runs/{MISSING_ID}"),
        ("GET", "/v1/me/matches"),
        ("GET", f"/v1/matches/explanation?job_id={MISSING_ID}&candidate_id={MISSING_ID}"),
    ],
)
def test_unauthenticated_is_401(stack, first_run, method, path):
    r = stack.client.request(method, path, body={} if method == "POST" else None)
    assert r.status == 401, (path, r.status, r.raw)
    assert "error" in r.body


@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/v1/me/matching-runs"),
        ("GET", "/v1/me/matches"),
        ("GET", f"/v1/me/matching-runs/{MISSING_ID}"),
    ],
)
def test_employer_cannot_use_candidate_endpoints(stack, world, method, path):
    r = stack.client.request(
        method, path, user=world.employer, body={} if method == "POST" else None
    )
    assert r.status == 403, (path, r.status, r.raw)


def test_employer_cannot_read_candidate_explanations_in_p0(stack, world, A, first_run):
    job_id = q.all_matches(stack, A["user"], first_run["run_id"])[0]["job"]["id"]
    r = q.explanation(stack, world.employer, first_run["run_id"], job_id, A["user_id"])
    assert r.status in (403, 404), r.raw


@pytest.mark.parametrize("field", ["candidate_id", "user_id", "candidate_user_id", "requested_by"])
def test_submitted_actor_ids_are_rejected(stack, A, B, field):
    r = stack.client.post("/v1/me/matching-runs", user=A["user"], body={field: B["user_id"]})
    assert r.status == 400, r.raw
    assert r.body["error"]["code"] == "validation_error"


@pytest.mark.parametrize(
    "model",
    ["gnn_residual_v1", "gnnexplainer_v1", "../../etc/passwd", "minilm_cosine_v2", "", "MINILM"],
)
def test_unknown_or_unavailable_models_are_rejected_never_relabelled(stack, A, model):
    r = stack.client.post("/v1/me/matching-runs", user=A["user"], body={"model": model})
    assert r.status == 400, r.raw
    assert r.body["error"]["code"] in ("model_unavailable", "validation_error")
    assert stack.db.score_runs.count_documents({"model": model}) == 0


def test_other_users_run_is_404_everywhere(stack, A, B, first_run):
    rid = first_run["run_id"]
    assert stack.client.get(f"/v1/me/matching-runs/{rid}", user=B["user"]).status == 404
    assert stack.client.get(f"/v1/me/matches?run_id={rid}", user=B["user"]).status == 404
    job_id = q.all_matches(stack, A["user"], rid)[0]["job"]["id"]
    # B asking for A's explanation with A's candidate id, and with B's own id
    assert q.explanation(stack, B["user"], rid, job_id, A["user_id"]).status == 404
    assert q.explanation(stack, B["user"], rid, job_id, B["user_id"]).status == 404
    # A asking with a spoofed candidate id
    assert q.explanation(stack, A["user"], rid, job_id, B["user_id"]).status == 404


def test_unknown_and_malformed_ids_are_404_not_500(stack, A, first_run):
    for rid in (BAD_ID, MISSING_ID):
        assert stack.client.get(f"/v1/me/matching-runs/{rid}", user=A["user"]).status == 404
        assert stack.client.get(f"/v1/me/matches?run_id={rid}", user=A["user"]).status in (400, 404)
    r = q.explanation(stack, A["user"], first_run["run_id"], BAD_ID, A["user_id"])
    assert r.status in (400, 404), r.raw
    r = q.explanation(stack, A["user"], first_run["run_id"], MISSING_ID, A["user_id"])
    assert r.status == 404, r.raw


def test_page_limit_is_bounded(stack, A, first_run):
    r = stack.client.get("/v1/me/matches?limit=1000", user=A["user"])
    assert r.status == 400 or len(r.body["items"]) <= 100


def test_errors_never_leak_paths_or_tracebacks(stack, A):
    r = stack.client.post("/v1/me/matching-runs", user=A["user"], body={"model": "/etc/passwd"})
    assert "/Users/" not in r.raw and "Traceback" not in r.raw
