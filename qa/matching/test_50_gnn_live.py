"""Opt-in black-box acceptance tests for live experimental GNN + PyG GNNExplainer.

Skipped cleanly unless MATCHING_ENABLE_EXPERIMENTAL_GNN=true and the local GNN
asset paths (MATCHING_GNN_CHECKPOINT, MATCHING_GNN_ESCO_PATH,
MATCHING_GNN_TAGGER_DIR) are configured.
"""

import hashlib
import os
import time
from pathlib import Path

import pytest
import qa_lib as q

PIN = "3c3fc5f89a09b14a5b746207408df9c44c535c1c47cec67bbfd4ed27dd979e91"
_REQUIRED_VARS = (
    "MATCHING_GNN_CHECKPOINT",
    "MATCHING_GNN_ESCO_PATH",
    "MATCHING_GNN_TAGGER_DIR",
)


def _gnn_enabled() -> bool:
    return os.environ.get("MATCHING_ENABLE_EXPERIMENTAL_GNN", "").lower() == "true" and all(
        os.environ.get(v) for v in _REQUIRED_VARS
    )


pytestmark = pytest.mark.skipif(
    not _gnn_enabled(),
    reason="Set MATCHING_ENABLE_EXPERIMENTAL_GNN=true and MATCHING_GNN_* to run live GNN tests.",
)


@pytest.fixture(scope="module")
def gnn_stack(cfg, tmp_path_factory):
    ckpt = Path(os.environ["MATCHING_GNN_CHECKPOINT"])
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == PIN, "Wrong experimental checkpoint"
    out = tmp_path_factory.mktemp("gnn-live")
    st = q.Stack(cfg, f"careers_matching_qa_gnn_live_{int(time.time())}", out)
    st.start()
    try:
        yield st
    finally:
        st.stop()
        st.drop_db()


def test_live_gnn_inference_explainer_refresh_and_poisoned_graph_rejection(gnn_stack, cfg):
    world = q.seed_world(gnn_stack, cfg, n_jobs=3, n_candidates=1, ns="gnn-live")
    cand = world.candidates["A"]

    # 1. Baseline MiniLM run for comparison
    base_id, base_run, base_cp = q.run_and_wait(gnn_stack, cand["user"])
    assert base_cp.returncode == 0 and base_run.body["status"] == "done", base_run.raw
    base_scores = {
        i["job"]["id"]: i["score"] for i in q.all_matches(gnn_stack, cand["user"], base_id)
    }

    # 2. Live experimental GNN run
    req = q.request_run(gnn_stack, cand["user"], "gnn_residual_v1")
    assert req.status == 202, req.raw
    run_id = req.body["run_id"]
    cp = gnn_stack.run_worker("--drain")
    run = gnn_stack.client.get(f"/v1/me/matching-runs/{run_id}", user=cand["user"])
    assert cp.returncode == 0 and run.body["status"] == "done", (run.raw, cp.stderr[-1500:])
    assert run.body["model"]["experimental"] is True
    assert run.body["model"]["provenance"]["checkpoint_sha256"] == PIN

    items = q.all_matches(gnn_stack, cand["user"], run_id)
    assert len(items) == len(base_scores) and len(items) > 0
    assert any(abs(it["score"] - base_scores[it["job"]["id"]]) > 1e-6 for it in items)

    # 3. Real PyG GNNExplainer + source mention validation + poisoned graph-quote rejection
    verified_mentions = 0
    tampered_rejected = False
    for it in items:
        job_id = it["job"]["id"]
        resp = q.explanation(gnn_stack, cand["user"], run_id, job_id, cand["user_id"])
        assert resp.status == 200, resp.raw
        exp = resp.body
        assert exp["evidence_kind"] == "graph_attribution"
        assert exp["attribution_method"] == "gnnexplainer"
        for gp in exp["graph_paths"]:
            assert 0 <= gp["mask_mean_forward_reverse"] <= 1
            for m in gp["source_mentions"]:
                text = q.source_text(
                    gnn_stack.db, m["source_kind"], m["source_id"], cand["user_id"]
                )
                assert q.sha(text) == m["text_sha256"]
                assert text[m["start"] : m["end"]] == m["quote"]
                verified_mentions += 1
            if not tampered_rejected and gp["source_mentions"]:
                scope = {"run_id": q.oid(run_id), "job_id": q.oid(job_id)}
                orig = gnn_stack.db.explanations.find_one(scope)
                gnn_stack.db.explanations.update_one(
                    scope, {"$set": {"graph_paths.0.source_mentions.0.quote": "POISONED-GNN"}}
                )
                try:
                    bad = q.explanation(gnn_stack, cand["user"], run_id, job_id, cand["user_id"])
                    assert bad.status == 409
                    assert bad.body["error"]["code"] == "matching_evidence_invalid"
                    assert "POISONED-GNN" not in bad.raw
                    tampered_rejected = True
                finally:
                    gnn_stack.db.explanations.replace_one({"_id": orig["_id"]}, orig)

    assert verified_mentions > 0 and tampered_rejected

    # 4. Reorder Djinni resume -> old GNN run becomes stale -> fresh GNN recomputation
    cur_text = gnn_stack.db.resumes.find_one({"_id": q.oid(cand["resume_id"])})["text"]
    reordered = cur_text[len(cur_text) // 2 :] + " " + cur_text[: len(cur_text) // 2]
    up = gnn_stack.client.post(
        "/v1/resumes",
        user=cand["user"],
        files={"file": ("reordered.docx", q.make_docx(reordered), "application/octet-stream")},
    )
    assert up.status == 201, up.raw
    prof = gnn_stack.client.get("/v1/profiles/me", user=cand["user"]).body
    put = gnn_stack.client.put(
        "/v1/profiles/me",
        user=cand["user"],
        body={
            "personal": prof["personal"],
            "career": {**prof["career"], "resumeId": up.body["id"]},
            "jobPreferences": prof["jobPreferences"],
        },
    )
    assert put.status == 200, put.raw

    stale_check = gnn_stack.client.get(f"/v1/me/matching-runs/{run_id}", user=cand["user"])
    assert stale_check.body["status"] == "stale"

    req2 = q.request_run(gnn_stack, cand["user"], "gnn_residual_v1")
    assert req2.status == 202, req2.raw
    run2_id = req2.body["run_id"]
    cp2 = gnn_stack.run_worker("--drain")
    run2 = gnn_stack.client.get(f"/v1/me/matching-runs/{run2_id}", user=cand["user"])
    assert cp2.returncode == 0 and run2.body["status"] == "done", (run2.raw, cp2.stderr[-1500:])
