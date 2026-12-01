"""Real frozen MiniLM inference verification on registered Djinni documents.

Requires:
  - Local cached sentence-transformers/all-MiniLM-L6-v2
    (rev 1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
  - DJINNI_DOCS_DIR env var pointing to a directory with jobs.jsonl and pool.jsonl

No personal absolute paths are embedded in this file.
"""

import json
import math
import os
from pathlib import Path

import pytest
from bson import ObjectId

from services.matching_worker.config import WorkerConfig
from services.matching_worker.contract import (
    DEFAULT_MODEL,
    SCHEMA_VERSION,
    build_candidate_source,
    build_job_source,
    model_metadata,
    validate_evidence,
)
from services.matching_worker.runner import MatchingWorker
from services.matching_worker.storage import MatchingStorage, utcnow
from services.matching_worker.tests.fakes import FakeDatabase


def _load_jsonl_prefix(path: Path, limit: int) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def _extract_demo_required_skills(text: str) -> list[dict]:
    """Identify explicit well-known tech tokens already present in the Djinni job text."""
    candidates = [
        "Python",
        "JavaScript",
        "React",
        "Node.js",
        "AWS",
        "SQL",
        "Docker",
        "Java",
        "English",
    ]
    found = [s for s in candidates if s.lower() in text.lower()]
    return [{"name": s, "required": True} for s in found[:4]]


@pytest.mark.skipif(
    not os.environ.get("DJINNI_DOCS_DIR"),
    reason="Set DJINNI_DOCS_DIR with jobs.jsonl and pool.jsonl for live MiniLM verification.",
)
def test_live_minilm_djinni_inference_and_source_refresh():
    docs_dir = Path(os.environ["DJINNI_DOCS_DIR"])
    djinni_jobs = _load_jsonl_prefix(docs_dir / "jobs.jsonl", 5)
    djinni_candidates = _load_jsonl_prefix(docs_dir / "pool.jsonl", 1)
    assert len(djinni_jobs) == 5
    assert len(djinni_candidates) == 1

    db = FakeDatabase()
    uid = ObjectId()
    pid = ObjectId()
    rid = ObjectId()

    # Keep native Djinni UUIDs out of portal IDs (stored only in import_meta)
    profile = {
        "_id": pid,
        "user_id": uid,
        "career": {
            "headline": "Software Engineer",
            "skills": ["React", "Node.js"],
            "resumeId": str(rid),
        },
        "sections": [],
        "import_meta": {"djinni_id": djinni_candidates[0]["id"]},
    }
    resume = {
        "_id": rid,
        "user_id": uid,
        "text_status": "done",
        "text": djinni_candidates[0]["text"],
        "deleted_at": None,
        "import_meta": {"djinni_id": djinni_candidates[0]["id"]},
    }
    db.profiles.insert_one(profile)
    db.resumes.insert_one(resume)

    raw_jobs = []
    for idx, dj in enumerate(djinni_jobs):
        job_doc = {
            "_id": ObjectId(),
            "title": f"Djinni Role #{idx + 1}",
            "description": dj["text"],
            "status": "open",
            "skills": _extract_demo_required_skills(dj["text"]),
            "import_meta": {"djinni_id": dj["id"]},
        }
        db.jobs.insert_one(job_doc)
        raw_jobs.append(job_doc)

    # Run 1: initial fresh MiniLM inference
    cand_src_1 = build_candidate_source(profile, resume)
    run_id_1 = ObjectId()
    db.score_runs.insert_one(
        {
            "_id": run_id_1,
            "schema_version": SCHEMA_VERSION,
            "candidate_user_id": uid,
            "requested_by": uid,
            "model": DEFAULT_MODEL,
            "model_metadata": model_metadata(DEFAULT_MODEL),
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

    worker = MatchingWorker(MatchingStorage(db), WorkerConfig.from_env())
    res_1 = worker.process_next_run()
    assert res_1["status"] == "done"
    assert res_1["result_count"] == 5

    scores_1 = {str(s["job_id"]): s["score"] for s in db.match_scores.find({"run_id": run_id_1})}
    assert len(scores_1) == 5
    assert all(math.isfinite(v) and -1.0001 <= v <= 1.0001 for v in scores_1.values())

    # Validate every persisted evidence quote against actual sources
    job_sources_by_id = {str(j["_id"]): build_job_source(j) for j in raw_jobs}
    for exp in db.explanations.find({"run_id": run_id_1}):
        assert exp["evidence_kind"] == "document_evidence"
        assert exp["attribution_method"] == "not_computed"
        assert exp["graph_paths"] == []
        for item in exp["evidence"]:
            validate_evidence(item, cand_src_1["sources"] + [job_sources_by_id[str(exp["job_id"])]])

    # Run 2: user edits local resume copy -> new candidate revision & fresh recomputation
    updated_text = (
        "Senior Product Manager with 8+ years launching mobile products, "
        "roadmaps, agile delivery, and stakeholder leadership."
    )
    db.resumes.update_one({"_id": rid}, {"$set": {"text": updated_text}})
    updated_resume = db.resumes.find_one({"_id": rid})
    cand_src_2 = build_candidate_source(profile, updated_resume)
    assert cand_src_2["revision"] != cand_src_1["revision"]

    run_id_2 = ObjectId()
    db.score_runs.insert_one(
        {
            "_id": run_id_2,
            "schema_version": SCHEMA_VERSION,
            "candidate_user_id": uid,
            "requested_by": uid,
            "model": DEFAULT_MODEL,
            "model_metadata": model_metadata(DEFAULT_MODEL),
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

    scores_2 = {str(s["job_id"]): s["score"] for s in db.match_scores.find({"run_id": run_id_2})}
    assert len(scores_2) == 5
    # Fresh recomputation on a materially different resume produces distinct cosine scores
    assert any(abs(scores_1[jid] - scores_2[jid]) > 1e-4 for jid in scores_1)
