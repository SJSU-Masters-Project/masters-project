"""Nightly clean-up by the worker, and the indexes that expire screening records.

- Evaluations never made current, older than a day, are deleted.
- Cache rows (`term_resolutions`, `inference_cache`) of versions retired more than 30 days ago are deleted.
- `llm_calls` older than 90 days are rolled up into monthly totals (`llm_monthly`) and deleted.
- TTL indexes expire profile suggestions after 90 days, requirement proposals after a year, and every record
  given an `expires_at` (evaluations of a closed job, 4 years after it closed).
"""
from datetime import UTC, datetime, timedelta

from pymongo import ASCENDING

DAY = 24 * 3600


def ensure_indexes(db):
    db.profile_suggestions.create_index("created_at", expireAfterSeconds=90 * DAY)
    db.requirement_proposals.create_index("created_at", expireAfterSeconds=365 * DAY)
    db.match_evaluations.create_index("expires_at", expireAfterSeconds=0)
    db.match_evaluations.create_index([("was_current", ASCENDING), ("created_at", ASCENDING)])
    db.term_resolutions.create_index("key", unique=True)
    db.term_resolutions.create_index([("pipeline_version", ASCENDING)])
    db.inference_cache.create_index("key", unique=True)
    db.inference_cache.create_index([("pipeline_version", ASCENDING)])
    db.llm_calls.create_index("created_at")
    # the same names as the careers API's indexes (backend/api/indexes.py), which may create them first
    db.extracted_skills.create_index([("entity_id", ASCENDING), ("backend", ASCENDING),
                                      ("pipeline_version", ASCENDING)], unique=True, name="entity")
    db.match_evaluations.create_index([("application_id", ASCENDING), ("screen_revision", ASCENDING),
                                       ("pipeline_version", ASCENDING)], unique=True, name="application_revision")


def nightly(db, now=None):
    """One night's clean-up. Returns what it removed."""
    now = now or datetime.now(UTC)
    out = {"evaluations": db.match_evaluations.delete_many(
        {"was_current": {"$ne": True}, "created_at": {"$lt": now - timedelta(days=1)}}).deleted_count}
    retired = [v["version"] for v in db.pipeline_versions.find(
        {"active": {"$ne": True}, "retired_at": {"$lt": now - timedelta(days=30)}}, {"version": 1})]
    out["cache_rows"] = sum(db[c].delete_many({"pipeline_version": {"$in": retired}}).deleted_count
                            for c in ("term_resolutions", "inference_cache")) if retired else 0
    cutoff = now - timedelta(days=90)
    totals = db.llm_calls.aggregate([
        {"$match": {"created_at": {"$lt": cutoff}}},
        {"$group": {"_id": {"month": {"$dateToString": {"format": "%Y-%m", "date": "$created_at"}},
                            "purpose": "$purpose", "status": "$status", "model": "$model"},
                    "calls": {"$sum": 1}, "input_tokens": {"$sum": {"$ifNull": ["$input_tokens", 0]}},
                    "output_tokens": {"$sum": {"$ifNull": ["$output_tokens", 0]}},
                    "cost": {"$sum": {"$ifNull": ["$cost", 0]}}}}])
    for t in totals:
        db.llm_monthly.update_one({"_id": t["_id"]}, {"$inc": {k: t[k] for k in ("calls", "input_tokens",
                                                                                  "output_tokens", "cost")}},
                                  upsert=True)
    out["llm_calls"] = db.llm_calls.delete_many({"created_at": {"$lt": cutoff}}).deleted_count
    return out
