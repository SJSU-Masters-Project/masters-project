"""MongoDB persistence for screening_runs and screening_runtime heartbeat.

Implements atomic claim with unpredictable fencing claim_token, 15-minute leases,
expired-lease recovery, fenced progress/terminal writes, and safe heartbeat upserts.
"""

import secrets
from datetime import UTC, datetime, timedelta

from bson import ObjectId
from bson.errors import InvalidId
from pymongo import MongoClient, ReturnDocument

from services.screening_worker.contract import SCHEMA_VERSION


def utcnow() -> datetime:
    return datetime.now(UTC)


def parse_oid(value) -> ObjectId | None:
    if isinstance(value, ObjectId):
        return value
    if not isinstance(value, str):
        return None
    try:
        return ObjectId(value)
    except (InvalidId, TypeError):
        return None


def connect_database(mongodb_uri: str, mongodb_database: str):
    client = MongoClient(mongodb_uri, serverSelectionTimeoutMS=3000, tz_aware=True)
    client.admin.command("ping")
    return client, client[mongodb_database]


class ScreeningStorage:
    """Fenced MongoDB repository for screening_runs and screening_runtime."""

    def __init__(self, db):
        self.db = db

    def expire_stale_leases(self) -> int:
        """Mark running rows whose lease_until <= now as failed/worker_lease_expired."""
        now = utcnow()
        res = self.db.screening_runs.update_many(
            {
                "schema_version": SCHEMA_VERSION,
                "status": "running",
                "lease_until": {"$lte": now},
            },
            {
                "$set": {
                    "status": "failed",
                    "finished_at": now,
                    "updated_at": now,
                    "lease_until": None,
                    "claim_token": None,
                    "error": {
                        "code": "worker_lease_expired",
                        "message": "Screening worker lease expired before completion.",
                    },
                }
            },
        )
        return int(res.modified_count)

    def claim_next_run(self, *, lease_seconds: int = 900) -> dict | None:
        """Atomically claim the oldest requested screening.v1 run with a fencing token."""
        now = utcnow()
        claim_token = secrets.token_urlsafe(24)
        lease_until = now + timedelta(seconds=max(60, int(lease_seconds)))
        return self.db.screening_runs.find_one_and_update(
            {"schema_version": SCHEMA_VERSION, "status": "requested"},
            {
                "$set": {
                    "status": "running",
                    "started_at": now,
                    "updated_at": now,
                    "finished_at": None,
                    "error": None,
                    "claim_token": claim_token,
                    "lease_until": lease_until,
                }
            },
            sort=[("created_at", 1), ("_id", 1)],
            return_document=ReturnDocument.AFTER,
        )

    def update_progress(
        self,
        run_id,
        claim_token: str,
        progress: dict,
        *,
        lease_seconds: int = 900,
    ) -> bool:
        """Update progress and refresh lease only while (_id, running, claim_token) match."""
        now = utcnow()
        lease_until = now + timedelta(seconds=max(60, int(lease_seconds)))
        res = self.db.screening_runs.update_one(
            {"_id": run_id, "status": "running", "claim_token": claim_token},
            {
                "$set": {
                    "progress": progress,
                    "updated_at": now,
                    "lease_until": lease_until,
                }
            },
        )
        return res.modified_count == 1

    def renew_lease(self, run_id, claim_token: str, *, lease_seconds: int = 900) -> bool:
        """Keep a busy claim alive without replacing its stage progress."""
        now = utcnow()
        res = self.db.screening_runs.update_one(
            {"_id": run_id, "status": "running", "claim_token": claim_token},
            {
                "$set": {
                    "updated_at": now,
                    "lease_until": now + timedelta(seconds=max(60, int(lease_seconds))),
                }
            },
        )
        return res.matched_count == 1

    def mark_terminal(
        self,
        run_id,
        claim_token: str,
        *,
        status: str,
        result: dict | None = None,
        error: dict | None = None,
    ) -> bool:
        """Atomically persist terminal status (done|partial|failed) with embedded result/error."""
        if status not in {"done", "partial", "failed"}:
            raise ValueError(f"Invalid terminal status: {status}")
        now = utcnow()
        res = self.db.screening_runs.update_one(
            {"_id": run_id, "status": "running", "claim_token": claim_token},
            {
                "$set": {
                    "status": status,
                    "result": result,
                    "error": error,
                    "finished_at": now,
                    "updated_at": now,
                    "lease_until": None,
                    "claim_token": None,
                }
            },
        )
        return res.modified_count == 1

    def write_heartbeat(self, capabilities: dict) -> None:
        """Upsert safe worker capability heartbeat in screening_runtime/_id='default'."""
        now = utcnow()
        doc = {
            "_id": "default",
            "schema_version": SCHEMA_VERSION,
            "worker_status": capabilities["worker_status"],
            "stages": capabilities["stages"],
            "updated_at": now,
        }
        self.db.screening_runtime.replace_one({"_id": "default"}, doc, upsert=True)

    def get_candidate_profile(self, candidate_user_id) -> dict | None:
        return self.db.profiles.find_one({"user_id": candidate_user_id})

    def get_owned_active_resume(self, candidate_user_id, resume_id_str: str) -> dict | None:
        resume_oid = parse_oid(resume_id_str)
        if resume_oid is None:
            return None
        return self.db.resumes.find_one(
            {"_id": resume_oid, "user_id": candidate_user_id, "deleted_at": None}
        )

    def get_open_job(self, job_id) -> dict | None:
        return self.db.jobs.find_one({"_id": job_id, "status": "open"})
