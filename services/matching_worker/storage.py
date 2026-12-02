"""MongoDB persistence primitives for the isolated matching worker."""

from datetime import UTC, datetime

from bson import ObjectId
from bson.errors import InvalidId
from pymongo import MongoClient, ReturnDocument

from services.matching_worker.contract import SCHEMA_VERSION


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
    client = MongoClient(
        mongodb_uri,
        serverSelectionTimeoutMS=3000,
        tz_aware=True,
    )
    client.admin.command("ping")
    return client, client[mongodb_database]


class MatchingStorage:
    """Thin data-access wrapper over MongoDB collections (works with PyMongo or test fakes)."""

    def __init__(self, db):
        self.db = db

    def claim_next_run(self) -> dict | None:
        """Atomically claim the oldest requested run."""
        now = utcnow()
        return self.db.score_runs.find_one_and_update(
            {"schema_version": SCHEMA_VERSION, "status": "requested"},
            {
                "$set": {
                    "status": "running",
                    "started_at": now,
                    "finished_at": None,
                    "error": None,
                }
            },
            sort=[("created_at", 1), ("_id", 1)],
            return_document=ReturnDocument.AFTER,
        )

    def update_run_snapshot(
        self,
        run_id,
        *,
        job_pool_revision: str,
        model_meta: dict,
        config: dict,
    ) -> None:
        self.db.score_runs.update_one(
            {"_id": run_id, "status": "running"},
            {
                "$set": {
                    "job_pool_revision": job_pool_revision,
                    "model_metadata": model_meta,
                    "config": config,
                }
            },
        )

    def mark_run_done(self, run_id, *, result_count: int) -> bool:
        result = self.db.score_runs.update_one(
            {"_id": run_id, "status": "running"},
            {
                "$set": {
                    "status": "done",
                    "result_count": int(result_count),
                    "finished_at": utcnow(),
                    "error": None,
                }
            },
        )
        return result.modified_count == 1

    def mark_run_failed(self, run_id, *, code: str, message: str) -> None:
        self.db.score_runs.update_one(
            {"_id": run_id, "status": {"$in": ["requested", "running"]}},
            {
                "$set": {
                    "status": "failed",
                    "finished_at": utcnow(),
                    "error": {"code": code, "message": message},
                }
            },
        )

    def get_candidate_profile(self, candidate_user_id) -> dict | None:
        return self.db.profiles.find_one({"user_id": candidate_user_id})

    def get_owned_active_resume(self, candidate_user_id, resume_id_str: str) -> dict | None:
        resume_oid = parse_oid(resume_id_str)
        if resume_oid is None:
            return None
        return self.db.resumes.find_one(
            {
                "_id": resume_oid,
                "user_id": candidate_user_id,
                "deleted_at": None,
            }
        )

    def list_open_jobs(self) -> list[dict]:
        return list(self.db.jobs.find({"status": "open"}))

    def get_open_job(self, job_id) -> dict | None:
        return self.db.jobs.find_one({"_id": job_id, "status": "open"})

    def list_public_profiles(self) -> list[dict]:
        return list(self.db.profiles.find({"visibility": "public"}))

    def update_job_run_snapshot(
        self,
        run_id,
        *,
        candidate_pool_revision: str,
        model_meta: dict,
        config: dict,
    ) -> None:
        self.db.score_runs.update_one(
            {"_id": run_id, "status": "running"},
            {
                "$set": {
                    "candidate_pool_revision": candidate_pool_revision,
                    "model_metadata": model_meta,
                    "config": config,
                }
            },
        )

    def upsert_match_score(self, doc: dict) -> None:
        key = {
            "run_id": doc["run_id"],
            "candidate_user_id": doc["candidate_user_id"],
            "job_id": doc["job_id"],
        }
        self.db.match_scores.replace_one(key, doc, upsert=True)

    def upsert_explanation(self, doc: dict) -> None:
        key = {
            "run_id": doc["run_id"],
            "candidate_user_id": doc["candidate_user_id"],
            "job_id": doc["job_id"],
        }
        self.db.explanations.replace_one(key, doc, upsert=True)
