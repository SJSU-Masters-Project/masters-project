"""AC1: authenticated candidate -> request -> real worker -> completed same-run results.

Candidate A is never mutated by these tests. All scores are re-derived by an independent
script (a separate process) so a replayed/cached number cannot pass.
"""

import qa_lib as q
from conftest import independent_scores

PINNED = q.MINILM_REVISION


def test_request_is_202_requested_and_does_no_inference(first_run, A):
    r = first_run["req"]
    assert r.status == 202, r.raw
    assert set(r.body) >= {"run_id", "status", "model", "candidate_id"}
    assert r.body["status"] == "requested"
    assert r.body["candidate_id"] == A["user_id"], "actor must come from auth, not the body"
    assert r.body["model"]["name"] == q.DEFAULT_MODEL
    assert first_run["before"].body["status"] == "requested"
    # The API process must not compute anything: still requested after a pause, no rows written.
    assert first_run["still"].body["status"] == "requested"
    assert first_run["scores_before"] == 0


def test_duplicate_inflight_request_is_409_with_run_id(first_run):
    d = first_run["dup"]
    assert d.status == 409, d.raw
    assert d.body["error"]["code"] == "matching_run_in_progress"
    assert d.body["error"]["details"]["run_id"] == first_run["run_id"]


def test_worker_process_claims_and_completes_the_run(first_run, world):
    cp = first_run["cp"]
    assert cp.returncode == 0, cp.stderr[-1500:]
    run = first_run["after"].body
    assert run["status"] == "done", first_run["after"].raw
    assert run["error"] is None
    assert run["started_at"] and run["finished_at"] and run["created_at"]
    assert run["finished_at"] >= run["started_at"] >= run["created_at"]
    assert run["result_count"] == len(world.jobs) + 1  # Djinni jobs + synthetic probe job


def test_run_model_identity_is_the_pinned_minilm(first_run):
    m = first_run["after"].body["model"]
    assert m["name"] == q.DEFAULT_MODEL
    assert m["revision"] == PINNED
    assert m["checkpoint"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert m["score_type"] == "cosine_similarity"


def test_scores_equal_independent_minilm_recomputation(stack, cfg, first_run, A):
    items = q.all_matches(stack, A["user"], first_run["run_id"])
    ids = [i["job"]["id"] for i in items]
    ref = independent_scores(stack, cfg, A["user_id"], ids)
    assert ref["snapshot"] == PINNED
    worst = max(abs(i["score"] - ref["scores"][i["job"]["id"]]) for i in items)
    assert worst < 1e-4, f"API scores diverge from independent MiniLM recompute by {worst}"
    assert len({round(i["score"], 6) for i in items}) > 1, "constant scores look fabricated"


def test_default_matches_is_latest_completed_run_in_server_order(stack, A, first_run):
    r = stack.client.get("/v1/me/matches?limit=100", user=A["user"])
    assert r.status == 200, r.raw
    b = r.body
    assert b["run_id"] == first_run["run_id"] and b["status"] == "done"
    assert b["model"]["name"] == q.DEFAULT_MODEL
    scores = [i["score"] for i in b["items"]]
    assert scores == sorted(scores, reverse=True), "server order must be score-descending"
    ranks = [i["rank"] for i in b["items"]]
    assert ranks == sorted(ranks) and ranks[0] == 1
    assert b["total"] == len(b["items"])
    assert all(i["job"]["status"] == "open" for i in b["items"])
    assert all(i["evidence_status"] for i in b["items"])


def test_pagination_preserves_global_rank_and_filters_apply_before_paging(stack, A, first_run):
    full = q.all_matches(stack, A["user"], first_run["run_id"])
    p1 = stack.client.get("/v1/me/matches?limit=3&offset=0", user=A["user"]).body
    p2 = stack.client.get("/v1/me/matches?limit=3&offset=3", user=A["user"]).body
    assert [i["job"]["id"] for i in p1["items"] + p2["items"]] == [i["job"]["id"] for i in full[:6]]
    remote = [i for i in full if i["job"]["work_mode"] == "remote"]
    f = stack.client.get("/v1/me/matches?work_mode=remote&limit=100", user=A["user"]).body
    assert f["total"] == len(remote) > 0
    assert [i["job"]["id"] for i in f["items"]] == [i["job"]["id"] for i in remote]
    # rank is the stored global rank (gaps allowed), never re-numbered per page/filter
    assert [i["rank"] for i in f["items"]] == [i["rank"] for i in remote]


def test_scores_are_not_presented_as_probabilities_or_confidence(stack, A, first_run):
    r = stack.client.get("/v1/me/matches?limit=100", user=A["user"])
    words = ("confidence", "probab", "percent", "band", "likelihood")
    bad = [k for k in q.walk_keys(r.body) if any(w in k.lower() for w in words)]
    assert not bad, bad


def test_candidate_without_a_completed_run_sees_not_run_and_nothing_else(stack, B):
    r = stack.client.get("/v1/me/matches", user=B["user"])
    assert r.status == 200, r.raw
    assert r.body["status"] == "not_run" and r.body["run_id"] is None
    assert r.body["items"] == [] and r.body["total"] == 0 and r.body["model"] is None


def test_requested_run_has_empty_results_and_its_actual_status(stack, B):
    req = q.request_run(stack, B["user"])
    assert req.status == 202, req.raw
    rid = req.body["run_id"]
    r = stack.client.get(f"/v1/me/matches?run_id={rid}", user=B["user"])
    assert r.status == 200 and r.body["status"] == "requested" and r.body["items"] == []
    # A's completed results must never leak in as a fallback while B's run is pending.
    assert stack.client.get("/v1/me/matches", user=B["user"]).body["items"] == []
    cp = stack.run_worker("--drain")  # finish it so B has a genuine completed run
    assert cp.returncode == 0, cp.stderr[-1500:]
    done = stack.client.get(f"/v1/me/matching-runs/{rid}", user=B["user"]).body
    assert done["status"] == "done"
    assert q.all_matches(stack, B["user"])


def test_scores_are_candidate_specific(stack, A, B, first_run):
    """Different candidates must get different scores for the same job (model really ran)."""
    a = {i["job"]["id"]: i["score"] for i in q.all_matches(stack, A["user"])}
    b = {i["job"]["id"]: i["score"] for i in q.all_matches(stack, B["user"])}
    common = sorted(set(a) & set(b))
    assert len(common) >= 3
    assert any(abs(a[j] - b[j]) > 1e-3 for j in common)
