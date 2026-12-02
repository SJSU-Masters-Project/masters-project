"""Real MongoDB integration tests for ScreeningStorage, ScreeningWorker, and CLI.

Uses an ephemeral ``careers_screening_qa_<uuid>`` database and drops it in ``finally``.
Never touches the default application database.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from datetime import timedelta

import pytest
from bson import ObjectId
from pymongo import MongoClient

from services.screening_worker.config import ScreeningConfig
from services.screening_worker.contract import (
    SCHEMA_VERSION,
    build_candidate_source,
    build_job_source,
    validate_screening_result,
)
from services.screening_worker.engine import LiveScreeningEngine
from services.screening_worker.runner import ScreeningWorker
from services.screening_worker.storage import ScreeningStorage, utcnow
from services.screening_worker.tests.test_engine_synthetic import (
    SyntheticExtractor,
    SyntheticLinker,
    _synthetic_graph,
)

MONGO_URI = os.environ.get("SCREENING_TEST_MONGO_URI", "mongodb://127.0.0.1:27017")


def _mongo_available() -> bool:
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=1500)
        client.admin.command("ping")
        client.close()
        return True
    except Exception:
        return False


def _make_ephemeral_db_name() -> str:
    return f"careers_screening_qa_{uuid.uuid4().hex[:12]}"


@pytest.mark.skipif(not _mongo_available(), reason="Local MongoDB is not reachable.")
def test_real_mongo_claim_fencing_lease_expiry_and_heartbeat():
    db_name = _make_ephemeral_db_name()
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    db = client[db_name]
    try:
        storage = ScreeningStorage(db)
        cand_id = ObjectId()
        prof_id = ObjectId()
        resume_id = ObjectId()
        job_id = ObjectId()
        employer_id = ObjectId()

        profile_doc = {
            "_id": prof_id,
            "user_id": cand_id,
            "career": {
                "headline": "Backend Engineer",
                "skills": ["Python"],
                "resumeId": str(resume_id),
            },
            "sections": [],
        }
        resume_doc = {
            "_id": resume_id,
            "user_id": cand_id,
            "filename": "cv.pdf",
            "text_status": "done",
            "text": "Built distributed Python services and DuckDBEngine pipelines.",
            "updatedAt": utcnow(),
        }
        job_doc = {
            "_id": job_id,
            "employer_id": employer_id,
            "status": "open",
            "title": "Python Engineer",
            "description": "Requirements:\nPython\nSQL",
            "updated_at": utcnow(),
        }
        db["profiles"].insert_one(profile_doc)
        db["resumes"].insert_one(resume_doc)
        db["jobs"].insert_one(job_doc)

        cand_src = build_candidate_source(profile_doc, resume_doc)
        job_src = build_job_source(job_doc)

        run_id = ObjectId()
        now = utcnow()
        db["screening_runs"].insert_one(
            {
                "_id": run_id,
                "candidate_user_id": cand_id,
                "job_id": job_id,
                "schema_version": SCHEMA_VERSION,
                "candidate_revision": cand_src["revision"],
                "job_revision": job_src["revision"],
                "status": "requested",
                "created_at": now,
                "updated_at": now,
            }
        )

        # Also insert an expired running lease to verify recovery
        expired_run_id = ObjectId()
        db["screening_runs"].insert_one(
            {
                "_id": expired_run_id,
                "candidate_user_id": cand_id,
                "job_id": ObjectId(),
                "schema_version": SCHEMA_VERSION,
                "candidate_revision": cand_src["revision"],
                "job_revision": "sha256:" + "1" * 64,
                "status": "running",
                "claim_token": "old-token",
                "lease_until": now - timedelta(minutes=2),
                "created_at": now - timedelta(minutes=20),
                "updated_at": now - timedelta(minutes=20),
            }
        )

        engine = LiveScreeningEngine(
            config=ScreeningConfig(llm_base_url=None, llm_model=None, knowledge_db=None),
            extractor=SyntheticExtractor(["Python", "SQL", "DuckDBEngine"]),
            linker=SyntheticLinker({"Python": ("s:py", 0.95), "SQL": ("s:sql", 0.92)}, {}),
            esco_graph=_synthetic_graph(),
            llm_client=None,
            knowledge_search=None,
        )
        cfg = ScreeningConfig(
            lease_seconds=900,
            heartbeat_interval_seconds=5.0,
        )
        worker = ScreeningWorker(storage=storage, engine=engine, config=cfg)

        outcome = worker.process_next_run()
        assert outcome is not None
        assert outcome["status"] == "partial"

        # Expired run was recovered
        exp_doc = db["screening_runs"].find_one({"_id": expired_run_id})
        assert exp_doc is not None
        assert exp_doc["status"] == "failed"
        assert exp_doc["error"]["code"] == "worker_lease_expired"

        # Active requested run completed as partial (B ready, U/T unavailable)
        done_doc = db["screening_runs"].find_one({"_id": run_id})
        assert done_doc is not None
        assert done_doc["status"] == "partial"
        assert done_doc["claim_token"] is None
        assert done_doc["lease_until"] is None
        validate_screening_result(done_doc["result"], cand_src["sources"] + [job_src])

        # Stale fenced write is rejected
        stale_ok = storage.update_progress(
            run_id,
            "wrong-token",
            {"stage": "stage_t"},
            lease_seconds=900,
        )
        assert stale_ok is False

        # Heartbeat document persisted with safe fields only
        hb = db["screening_runtime"].find_one({"_id": "default"})
        assert hb is not None
        assert hb["schema_version"] == SCHEMA_VERSION
        assert hb["worker_status"] == "partial"
        assert "llm_api_key" not in hb
        assert "llm_base_url" not in hb
    finally:
        client.drop_database(db_name)
        client.close()


def test_cli_preflight_only_subcommand():
    env = dict(os.environ)
    env.pop("SCREENING_ESCO_DIR", None)
    env.pop("SCREENING_TAGGER_DIR", None)
    env.pop("SCREENING_LLM_BASE_URL", None)
    env.pop("SCREENING_LLM_MODEL", None)
    env.pop("SCREENING_KNOWLEDGE_DB", None)
    proc = subprocess.run(
        [sys.executable, "-m", "services.screening_worker", "--preflight-only"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["worker_status"] == "unavailable"
    assert payload["stages"]["B"]["status"] == "unavailable"
    assert payload["stages"]["U"]["status"] == "unavailable"
    assert payload["stages"]["T"]["status"] == "unavailable"
