"""AC6/AC7: model honesty, OpenAPI declarations and the GNN / GNNExplainer capability matrix.

MiniLM success is never taken as evidence of GNN integration. If a non-MiniLM model is
registered by the contract, it must be requested live and must (a) carry its own identity,
(b) produce scores that are not the MiniLM scores relabelled, and (c) only claim
``gnnexplainer`` attribution if GNNExplainer is really imported by the worker source.
"""

import ast
import json
import re
from pathlib import Path

import qa_lib as q


def _registered_models(cfg):
    tree = ast.parse((cfg.backend_dir / "api" / "matching_contract.py").read_text())
    consts = {
        t.id: n.value.value
        for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", "") == "MODEL_SPECS" for t in node.targets
        ):
            keys = node.value.keys
            return [
                k.value
                if isinstance(k, ast.Constant)
                else consts.get(ast.unparse(k), ast.unparse(k))
                for k in keys
            ]
    return []


def _worker_src(cfg):
    root = cfg.repo / "services" / "matching_worker"
    return {p: p.read_text(errors="replace") for p in root.rglob("*.py") if "tests" not in p.parts}


def capability(cfg):
    all_text = "\n".join(_worker_src(cfg).values())
    imports_explainer = bool(
        re.search(r"torch_geometric\.explain|import\s+.*GNNExplainer", all_text)
    )
    models = _registered_models(cfg)
    return {
        "registered_models": models,
        "worker_imports_torch_geometric": "torch_geometric" in all_text,
        "worker_imports_gnnexplainer": imports_explainer,
        "claims_gnn_model": any("gnn" in m.lower() for m in models),
    }


def test_capability_matrix_is_recorded(cfg):
    cap = capability(cfg)
    out = Path(__file__).resolve().parent / "out"
    out.mkdir(exist_ok=True)
    (out / "capability_probe.json").write_text(json.dumps(cap, indent=2))
    assert q.DEFAULT_MODEL in cap["registered_models"]
    # Recorded, not asserted: worker GNN/GNNExplainer code may exist before the API registers a
    # GNN model. Such code is "present but unreachable"; see the report's capability matrix.


def test_registered_non_minilm_models_are_verified_not_relabelled(stack, cfg, B, first_run):
    cap = capability(cfg)
    extra = [m for m in cap["registered_models"] if m != q.DEFAULT_MODEL]
    if not extra:
        assert not cap["claims_gnn_model"]
        return  # nothing claimed; unregistered names are rejected in test_20_security
    base = {i["job"]["id"]: i["score"] for i in q.all_matches(stack, B["user"])}
    for model in extra:
        req = q.request_run(stack, B["user"], model)
        assert req.status == 202, req.raw
        assert req.body["model"]["name"] == model
        cp = stack.run_worker("--drain")
        run = stack.client.get(f"/v1/me/matching-runs/{req.body['run_id']}", user=B["user"]).body
        if run["status"] == "failed":
            assert run["error"]["code"] in ("model_unavailable", "model_failed"), run
            assert stack.db.match_scores.count_documents({"run_id": q.oid(run["run_id"])}) == 0
            continue
        assert run["status"] == "done", (run, cp.stderr[-800:])
        assert run["model"]["name"] == model
        assert run["model"]["checkpoint"] != "sentence-transformers/all-MiniLM-L6-v2"
        got = {i["job"]["id"]: i["score"] for i in q.all_matches(stack, B["user"], run["run_id"])}
        assert got and any(abs(got[j] - base[j]) > 1e-6 for j in got if j in base), (
            "scores identical to MiniLM: relabelled, not a different model"
        )
        for jid in got:
            e = q.explanation(stack, B["user"], run["run_id"], jid, B["user_id"]).body
            if e.get("attribution_method") == "gnnexplainer":
                assert cap["worker_imports_gnnexplainer"], "claims GNNExplainer without importing"
                assert e["evidence_kind"] == "graph_attribution"
            assert not any("percent" in k or "confidence" in k for k in q.walk_keys(e))


def test_openapi_declares_the_four_matching_routes(stack):
    r = stack.client.get("/v1/schema/?format=json")
    assert r.status == 200, r.raw[:300]
    paths = set(r.body["paths"])
    want = {
        "/api/v1/me/matching-runs",
        "/api/v1/me/matching-runs/{run_id}",
        "/api/v1/me/matches",
        "/api/v1/matches/explanation",
    }
    assert want <= paths, sorted(want - paths)


def test_worker_refuses_unavailable_gnn_request_without_minilm_fallback(stack, B, first_run):
    """Fault injection: a queue row asking for the (API-unregistered) GNN model.

    The API never creates such a row today, so a row is inserted directly to prove the WORKER
    itself fails honestly: failed run, sanitized error, zero score rows, no MiniLM relabel.
    """
    from bson import ObjectId

    done = stack.db.score_runs.find_one(
        {"candidate_user_id": q.oid(B["user_id"]), "status": "done"}
    )
    assert done is not None, "candidate B needs a completed run first (test_10_flow)"
    forged = {
        **done,
        "_id": ObjectId(),
        "status": "requested",
        "model": "gnn_residual_v1",
        "model_metadata": {**done["model_metadata"], "name": "gnn_residual_v1"},
        "started_at": None,
        "finished_at": None,
        "result_count": 0,
        "error": None,
    }
    stack.db.score_runs.insert_one(forged)
    try:
        cp = stack.run_worker("--drain")
        row = stack.db.score_runs.find_one({"_id": forged["_id"]})
        assert row["status"] == "failed", (row, cp.stderr[-800:])
        assert row["error"]["code"] == "model_unavailable", row["error"]
        assert stack.db.match_scores.count_documents({"run_id": forged["_id"]}) == 0
        assert stack.db.explanations.count_documents({"run_id": forged["_id"]}) == 0
        assert "/Users/" not in str(row["error"])
    finally:
        stack.db.score_runs.delete_one({"_id": forged["_id"]})
