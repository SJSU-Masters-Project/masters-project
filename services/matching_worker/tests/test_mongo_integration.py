"""Real MongoDB integration test for the matching worker CLI and storage layer.

Uses a fresh ephemeral database (careers_worker_test_<uuid>) and drops it on
teardown. Skips cleanly if MongoDB is unreachable.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from bson import ObjectId
from pymongo import MongoClient
from pymongo.errors import PyMongoError

from services.matching_worker.config import WorkerConfig
from services.matching_worker.contract import (
    DEFAULT_MODEL,
    SCHEMA_VERSION,
    build_candidate_source,
    model_metadata,
)
from services.matching_worker.runner import MatchingWorker
from services.matching_worker.storage import MatchingStorage, utcnow


def _connect_ephemeral_db():
    uri = os.environ.get("MONGODB_URI", "mongodb://127.0.0.1:27017")
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=1500, tz_aware=True)
        client.admin.command("ping")
    except PyMongoError:
        pytest.skip(f"MongoDB unreachable at {uri}")
    db_name = f"careers_worker_test_{uuid4().hex[:8]}"
    return uri, client, client[db_name], db_name


def test_real_mongo_claim_and_cli_once_with_djinni():
    docs_dir = os.environ.get("DJINNI_DOCS_DIR")
    if not docs_dir:
        pytest.skip("Set DJINNI_DOCS_DIR to run real Mongo + Djinni MiniLM CLI test.")

    uri, client, db, db_name = _connect_ephemeral_db()
    try:
        jobs_path = Path(docs_dir) / "jobs.jsonl"
        pool_path = Path(docs_dir) / "pool.jsonl"
        djinni_jobs = [json.loads(line) for line in jobs_path.read_text().splitlines()[:3]]
        djinni_cand = json.loads(pool_path.read_text().splitlines()[0])

        uid, pid, rid = ObjectId(), ObjectId(), ObjectId()
        profile = {
            "_id": pid,
            "user_id": uid,
            "career": {
                "headline": "Full-stack developer",
                "skills": ["React", "Node.js"],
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

        for idx, dj in enumerate(djinni_jobs):
            db.jobs.insert_one(
                {
                    "_id": ObjectId(),
                    "title": f"Djinni Job {idx + 1}",
                    "description": dj["text"],
                    "status": "open",
                    "skills": [{"name": "JavaScript", "required": True}],
                    "import_meta": {"djinni_id": dj["id"]},
                }
            )

        cand_src = build_candidate_source(profile, resume)
        run_id = ObjectId()
        db.score_runs.insert_one(
            {
                "_id": run_id,
                "schema_version": SCHEMA_VERSION,
                "candidate_user_id": uid,
                "requested_by": uid,
                "model": DEFAULT_MODEL,
                "model_metadata": model_metadata(DEFAULT_MODEL),
                "config": {},
                "status": "requested",
                "candidate_revision": cand_src["revision"],
                "job_pool_revision": None,
                "created_at": utcnow(),
                "started_at": None,
                "finished_at": None,
                "result_count": 0,
                "error": None,
            }
        )

        # Invoke the actual CLI with --once
        repo_root = Path(__file__).resolve().parents[3]
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{repo_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "services.matching_worker",
                "--once",
                "--mongo-uri",
                uri,
                "--mongo-db",
                db_name,
            ],
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["status"] == "done"
        assert payload["result_count"] == 3

        run_doc = db.score_runs.find_one({"_id": run_id})
        assert run_doc["status"] == "done"
        assert run_doc["result_count"] == 3
        assert db.match_scores.count_documents({"run_id": run_id}) == 3
        assert db.explanations.count_documents({"run_id": run_id}) == 3

        # Second --once call returns idle (no duplicate claim)
        worker = MatchingWorker(MatchingStorage(db), WorkerConfig.from_env())
        assert worker.process_next_run() is None
    finally:
        client.drop_database(db_name)
        client.close()
