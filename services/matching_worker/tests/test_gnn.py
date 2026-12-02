"""Tests for P1 heterogeneous GraphSAGE residual scorer and real PyG GNNExplainer.

Includes:
  - Self-contained unit tests for graph_unused (gate=0), no_direct_evidence, and
    real PyG GNNExplainer execution on synthetic graphs.
  - End-to-end live Djinni GNN + GNNExplainer test (requires env vars pointing
    to local Djinni docs, ESCO skills.jsonl, JobBERT taggers, and a checkpoint).
"""

import math
import os
from pathlib import Path

import pytest
import torch
from bson import ObjectId

from services.matching_worker.config import WorkerConfig
from services.matching_worker.contract import (
    SCHEMA_VERSION,
    build_candidate_source,
)
from services.matching_worker.gnn.explainer import explain_pair
from services.matching_worker.gnn.model import RELATIONS, ResidualScorer
from services.matching_worker.gnn.scorer import GNN_MODEL_KEY
from services.matching_worker.minilm import MiniLMScorer
from services.matching_worker.runner import MatchingWorker
from services.matching_worker.storage import MatchingStorage, utcnow
from services.matching_worker.tests.djinni_inputs import load_djinni_inputs
from services.matching_worker.tests.fakes import FakeDatabase


def _tiny_graph(*, with_edges: bool = True, weighted: bool = False):
    torch.manual_seed(7)
    x_dict = {
        "job": torch.nn.functional.normalize(torch.randn(2, 16), dim=-1),
        "candidate": torch.nn.functional.normalize(torch.randn(1, 16), dim=-1),
        "skill": torch.nn.functional.normalize(torch.randn(3, 16), dim=-1),
    }
    if with_edges:
        edge_index_dict = {
            RELATIONS[0]: torch.tensor([[0, 0, 1], [0, 1, 2]], dtype=torch.long),
            RELATIONS[1]: torch.tensor([[0, 1, 2], [0, 0, 1]], dtype=torch.long),
            RELATIONS[2]: torch.tensor([[0, 0], [0, 1]], dtype=torch.long),
            RELATIONS[3]: torch.tensor([[0, 1], [0, 0]], dtype=torch.long),
        }
    else:
        edge_index_dict = {r: torch.empty((2, 0), dtype=torch.long) for r in RELATIONS}

    edge_weight_dict = (
        {r: torch.ones(idx.shape[1], dtype=torch.float32) for r, idx in edge_index_dict.items()}
        if weighted
        else None
    )
    return {
        "x_dict": x_dict,
        "edge_index_dict": edge_index_dict,
        "edge_weight_dict": edge_weight_dict,
        "skills": [
            {"id": "esco:skill/0", "label": "Python"},
            {"id": "esco:skill/1", "label": "SQL"},
            {"id": "esco:skill/2", "label": "Docker"},
        ],
        "evidence_records": [
            {
                "kind": "job",
                "node_index": 0,
                "skill_index": 0,
                "source_kind": "job",
                "source_id": "j0",
                "text_sha256": "abc",
                "quote": "Python",
                "start": 0,
                "end": 6,
                "tagger": "skill",
            },
            {
                "kind": "candidate",
                "node_index": 0,
                "skill_index": 0,
                "source_kind": "resume",
                "source_id": "r0",
                "text_sha256": "def",
                "quote": "Python",
                "start": 0,
                "end": 6,
                "tagger": "skill",
            },
        ],
    }


def test_gnn_explainer_reports_graph_unused_when_gate_is_zero():
    model = ResidualScorer(in_channels=16, hidden=8, layers=2, dropout=0.0, bound=0.1)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    assert float(model.gate.detach()) == 0.0

    result = explain_pair(model=model, graph=_tiny_graph(with_edges=True), job_idx=0, epochs=5)
    assert result["explanation_status"] == "graph_unused"
    assert result["evidence_kind"] == "graph_attribution"
    assert result["attribution_method"] == "gnnexplainer"
    assert result["graph_paths"] == []


def test_gnn_explainer_reports_no_direct_evidence_when_no_edges():
    model = ResidualScorer(in_channels=16, hidden=8, layers=2, dropout=0.0, bound=0.1)
    with torch.no_grad():
        model.gate.fill_(0.25)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    result = explain_pair(model=model, graph=_tiny_graph(with_edges=False), job_idx=0, epochs=5)
    assert result["explanation_status"] == "no_direct_evidence"
    assert result["evidence_status"] == "no_direct_evidence"
    assert result["graph_paths"] == []


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("evidence_kind", ["job", "candidate"])
def test_gnn_explainer_reports_unavailable_for_partial_empty_relations(weighted, evidence_kind):
    model = ResidualScorer(
        in_channels=16, hidden=8, layers=2, dropout=0.0, bound=0.1, weighted=weighted
    ).eval()
    with torch.no_grad():
        model.gate.fill_(0.35)
    for param in model.parameters():
        param.requires_grad_(False)

    graph = _tiny_graph(with_edges=True, weighted=weighted)
    empty_relations = RELATIONS[2:] if evidence_kind == "job" else RELATIONS[:2]
    for relation in empty_relations:
        graph["edge_index_dict"][relation] = torch.empty((2, 0), dtype=torch.long)
        if graph["edge_weight_dict"] is not None:
            graph["edge_weight_dict"][relation] = torch.empty(0)
    with torch.no_grad():
        before = model.score_all(
            graph["x_dict"], graph["edge_index_dict"], graph["edge_weight_dict"]
        ).clone()

    result = explain_pair(model=model, graph=graph, job_idx=0, epochs=2)

    assert result["explanation_status"] == "unavailable"
    assert result["evidence_status"] == "unavailable"
    assert result["evidence_kind"] == "graph_attribution"
    assert result["attribution_method"] == "gnnexplainer"
    assert result["graph_paths"] == []
    with torch.no_grad():
        after = model.score_all(
            graph["x_dict"], graph["edge_index_dict"], graph["edge_weight_dict"]
        )
    assert torch.equal(before, after)


@pytest.mark.parametrize("weighted", [False, True])
def test_gnn_explainer_executes_real_pyg_masks_and_deletion_probe(weighted):
    torch.manual_seed(11)
    model = ResidualScorer(
        in_channels=16, hidden=8, layers=2, dropout=0.0, bound=0.1, weighted=weighted
    )
    with torch.no_grad():
        model.gate.fill_(0.35)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    result = explain_pair(
        model=model,
        graph=_tiny_graph(with_edges=True, weighted=weighted),
        job_idx=0,
        epochs=15,
        seed=295,
    )
    assert result["explanation_status"] == "ready"
    assert result["evidence_kind"] == "graph_attribution"
    assert result["attribution_method"] == "gnnexplainer"
    assert len(result["graph_paths"]) >= 1
    first = result["graph_paths"][0]
    assert first["experimental"] is True
    assert math.isfinite(first["mask_mean_forward_reverse"])
    assert math.isfinite(first["deletion_probe"]["signed_score_drop"])
    assert first["deletion_probe"]["direct_edge_groups"] == 4


_LIVE_GNN_VARS = (
    "DJINNI_DOCS_DIR",
    "MATCHING_GNN_CHECKPOINT",
    "MATCHING_GNN_ESCO_PATH",
    "MATCHING_GNN_TAGGER_DIR",
)


@pytest.mark.skipif(
    any(not os.environ.get(var) for var in _LIVE_GNN_VARS),
    reason="Set DJINNI_DOCS_DIR and MATCHING_GNN_* env vars for live GNN + GNNExplainer test.",
)
def test_live_djinni_gnn_inference_explainer_and_source_refresh():
    docs_dir = Path(os.environ["DJINNI_DOCS_DIR"])
    djinni_jobs, djinni_cand = load_djinni_inputs(docs_dir, 2)

    db = FakeDatabase()
    uid, pid, rid = ObjectId(), ObjectId(), ObjectId()
    profile = {
        "_id": pid,
        "user_id": uid,
        "career": {
            "headline": "",
            "skills": [],
            "resumeId": str(rid),
        },
        "sections": [],
        "import_meta": {"djinni_id": djinni_cand["id"]},
    }
    resume = {
        "_id": rid,
        "user_id": uid,
        "text_status": "done",
        "text": djinni_cand["text"],
        "deleted_at": None,
        "import_meta": {"djinni_id": djinni_cand["id"]},
    }
    db.profiles.insert_one(profile)
    db.resumes.insert_one(resume)

    job_texts = []
    for idx, dj in enumerate(djinni_jobs):
        db.jobs.insert_one(
            {
                "_id": ObjectId(),
                "title": f"Djinni GNN Role #{idx + 1}",
                "description": dj["text"],
                "status": "open",
                "skills": [],
                "import_meta": {"djinni_id": dj["id"]},
            }
        )
        job_texts.append(dj["text"])

    config = WorkerConfig.from_env()
    cand_src_1 = build_candidate_source(profile, resume)
    run_id_1 = ObjectId()
    db.score_runs.insert_one(
        {
            "_id": run_id_1,
            "schema_version": SCHEMA_VERSION,
            "candidate_user_id": uid,
            "requested_by": uid,
            "model": GNN_MODEL_KEY,
            "model_metadata": None,
            "config": {},
            "status": "requested",
            "candidate_revision": cand_src_1["revision"],
            "job_pool_revision": None,
            "created_at": utcnow(),
            "started_at": None,
            "finished_at": None,
            "result_count": 0,
            "error": None,
        }
    )

    worker = MatchingWorker(MatchingStorage(db), config)
    assert GNN_MODEL_KEY in worker.scorers
    res_1 = worker.process_next_run()
    assert res_1["status"] == "done"
    assert res_1["result_count"] == 2

    run_doc_1 = db.score_runs.find_one({"_id": run_id_1})
    assert run_doc_1["model_metadata"]["experimental"] is True
    assert run_doc_1["model_metadata"]["score_type"] == "gnn_residual_logit"
    assert len(run_doc_1["model_metadata"]["provenance"]["checkpoint_sha256"]) == 64

    # Verify GNN scores differ from pure MiniLM cosine when gate != 0
    minilm_scores = MiniLMScorer(config).score_jobs(cand_src_1["text"], job_texts)
    gnn_scores_1 = [
        s["score"]
        for s in sorted(
            db.match_scores.find({"run_id": run_id_1}),
            key=lambda d: str(d["job_id"]),
        )
    ]
    assert all(math.isfinite(v) for v in gnn_scores_1)
    if run_doc_1["model_metadata"]["provenance"]["gate"] != 0.0:
        assert any(abs(g - m) > 1e-6 for g, m in zip(gnn_scores_1, minilm_scores, strict=True))

    exps_1 = db.explanations.find({"run_id": run_id_1})
    assert len(exps_1) == 2
    assert all(e["evidence_kind"] == "graph_attribution" for e in exps_1)
    assert all(e["attribution_method"] == "gnnexplainer" for e in exps_1)
    assert any(e["explanation_status"] == "ready" and len(e["graph_paths"]) > 0 for e in exps_1)

    # Recompute on changed resume source
    db.resumes.update_one(
        {"_id": rid},
        {
            "$set": {
                "text": resume["text"][:100]  # Delete text from the actual Djinni CV.
            }
        },
    )
    cand_src_2 = build_candidate_source(profile, db.resumes.find_one({"_id": rid}))
    assert cand_src_2["revision"] != cand_src_1["revision"]

    run_id_2 = ObjectId()
    db.score_runs.insert_one(
        {
            "_id": run_id_2,
            "schema_version": SCHEMA_VERSION,
            "candidate_user_id": uid,
            "requested_by": uid,
            "model": GNN_MODEL_KEY,
            "model_metadata": None,
            "config": {},
            "status": "requested",
            "candidate_revision": cand_src_2["revision"],
            "job_pool_revision": None,
            "created_at": utcnow(),
            "started_at": None,
            "finished_at": None,
            "result_count": 0,
            "error": None,
        }
    )
    res_2 = worker.process_next_run()
    assert res_2["status"] == "done"
    assert res_2["candidate_revision"] == cand_src_2["revision"]
    gnn_scores_2 = [
        s["score"]
        for s in sorted(
            db.match_scores.find({"run_id": run_id_2}),
            key=lambda d: str(d["job_id"]),
        )
    ]
    assert any(abs(a - b) > 1e-4 for a, b in zip(gnn_scores_1, gnn_scores_2, strict=True))
