"""Opt-in HTTP + worker probe for the pinned experimental Djinni GNN.

Requires MATCHING_ENABLE_EXPERIMENTAL_GNN=true and the configured GNN assets.
This verifies software execution, not ranking improvement or explanation faithfulness.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qa_lib as q  # noqa: E402

PIN = "3c3fc5f89a09b14a5b746207408df9c44c535c1c47cec67bbfd4ed27dd979e91"


def main():
    assert os.environ.get("MATCHING_ENABLE_EXPERIMENTAL_GNN") == "true", (
        "Explicit GNN opt-in required"
    )
    path = Path(os.environ["MATCHING_GNN_CHECKPOINT"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PIN, "Wrong experimental checkpoint"
    cfg = q.Config()
    stamp = str(int(time.time()))
    out = Path(__file__).resolve().parent / "out" / f"gnn-{stamp}"
    stack = q.Stack(cfg, f"careers_matching_qa_gnn_{stamp}", out)
    try:
        stack.start()
        world = q.seed_world(stack, cfg, n_jobs=3, n_candidates=1, ns="gnn-probe")
        candidate = world.candidates["A"]
        base_id, base_run, base_cp = q.run_and_wait(stack, candidate["user"])
        assert base_cp.returncode == 0 and base_run.body["status"] == "done", base_run.raw
        base = {
            i["job"]["id"]: i["score"] for i in q.all_matches(stack, candidate["user"], base_id)
        }
        request = q.request_run(stack, candidate["user"], "gnn_residual_v1")
        assert request.status == 202, request.raw
        run_id = request.body["run_id"]
        cp = stack.run_worker("--drain")
        run = stack.client.get(f"/v1/me/matching-runs/{run_id}", user=candidate["user"])
        assert cp.returncode == 0 and run.body["status"] == "done", (run.raw, cp.stderr[-1500:])
        assert run.body["model"]["experimental"] is True
        assert run.body["model"]["provenance"]["checkpoint_sha256"] == PIN
        items = q.all_matches(stack, candidate["user"], run_id)
        assert len(items) == len(base) and len(items) > 0
        different = sum(abs(item["score"] - base[item["job"]["id"]]) > 1e-6 for item in items)
        assert different > 0, "GNN appears to relabel MiniLM scores"
        paths = mentions = 0
        statuses = {}
        tampered = False
        for item in items:
            job_id = item["job"]["id"]
            response = q.explanation(stack, candidate["user"], run_id, job_id, candidate["user_id"])
            assert response.status == 200, response.raw
            explanation = response.body
            assert explanation["attribution_method"] == "gnnexplainer"
            assert explanation["evidence_kind"] == "graph_attribution"
            status = explanation["explanation_status"]
            statuses[status] = statuses.get(status, 0) + 1
            for graph_path in explanation["graph_paths"]:
                paths += 1
                assert 0 <= graph_path["mask_mean_forward_reverse"] <= 1
                probe = graph_path["deletion_probe"]
                assert (
                    abs(
                        probe["full_score"]
                        - probe["deleted_top_k_score"]
                        - probe["signed_score_drop"]
                    )
                    < 1e-6
                )
                for mention in graph_path["source_mentions"]:
                    mentions += 1
                    text = q.source_text(
                        stack.db, mention["source_kind"], mention["source_id"], candidate["user_id"]
                    )
                    assert q.sha(text) == mention["text_sha256"]
                    assert text[mention["start"] : mention["end"]] == mention["quote"]
                if not tampered and graph_path["source_mentions"]:
                    scope = {"run_id": q.oid(run_id), "job_id": q.oid(job_id)}
                    original = stack.db.explanations.find_one(scope)
                    stack.db.explanations.update_one(
                        scope, {"$set": {"graph_paths.0.source_mentions.0.quote": "POISONED-GRAPH"}}
                    )
                    try:
                        bad = q.explanation(
                            stack, candidate["user"], run_id, job_id, candidate["user_id"]
                        )
                        assert (
                            bad.status == 409
                            and bad.body["error"]["code"] == "matching_evidence_invalid"
                        ), bad.raw
                        assert "POISONED-GRAPH" not in bad.raw
                        tampered = True
                    finally:
                        stack.db.explanations.replace_one({"_id": original["_id"]}, original)
        assert paths > 0 and mentions > 0 and tampered, "No non-vacuous graph evidence verification"
        report = {
            "status": "passed",
            "model": run.body["model"],
            "jobs": len(items),
            "scores_different_from_minilm": different,
            "explanation_statuses": statuses,
            "graph_paths": paths,
            "verified_source_mentions": mentions,
            "poisoned_graph_quote_rejected": tampered,
            "benchmark_claim": False,
        }
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
    finally:
        stack.stop()
        stack.drop_db()


if __name__ == "__main__":
    main()
