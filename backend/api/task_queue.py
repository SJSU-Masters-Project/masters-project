"""Enqueueing screening work from the API, inside the transaction of the change that needs it.

This is the screening service's enqueue rule (services/screening/screening/queue.py), kept free
of Django so the screening tests can check that both sides build identical task documents. A task
is upserted on (kind, key): a new or finished task is queued with its counters cleared, a running
one is asked to run again, a dead one stays dead. Work for a user who is not active, or for a
deleted resume, is not queued.
"""

from pymongo import ReturnDocument

WORKER_KINDS = (
    "resume.extract",
    "resume.resolve",
    "job.process",
    "application.screen",
    "job.requirements_apply",
    "version.reprocess",
)
PURGE_KINDS = ("resume.purge", "user.purge")
VERSIONED = set(WORKER_KINDS)
_CLEARED = ("outcome", "last_error", "outage_since", "progress")


def active_version(db, session=None):
    v = db.pipeline_versions.find_one({"active": True}, {"version": 1}, session=session)
    return v and v["version"]


def owner_is_live(db, user_id=None, resume_id=None, session=None):
    if user_id is not None:
        u = db.users.find_one({"_id": user_id}, {"status": 1}, session=session)
        if not u or u.get("status") != "active":
            return False
    if resume_id is not None:
        r = db.resumes.find_one({"_id": resume_id}, {"deleted_at": 1}, session=session)
        if not r or r.get("deleted_at") is not None:
            return False
    return True


def _reset(field, default):
    finished = {"$in": [{"$ifNull": ["$status", "new"]}, ["new", "done", "cancelled"]]}
    return {"$cond": [finished, default, f"${field}"]}


def enqueue(
    db, kind, key, *, session=None, user_id=None, resume_id=None, company_id=None, priority=0
):
    """Upsert a task; returns it, or None when its user or resume is gone."""
    if kind not in PURGE_KINDS and not owner_is_live(db, user_id, resume_id, session):
        return None
    version = active_version(db, session) if kind in VERSIONED else None
    status = {"$ifNull": ["$status", "new"]}
    running = {"$eq": [status, "running"]}
    stamp = {"$cond": [running, "$pipeline_version", version]} if kind in VERSIONED else None
    update = [
        {
            "$set": {
                "kind": kind,
                "key": key,
                "user_id": user_id,
                "resume_id": resume_id,
                "company_id": company_id,
                "pipeline_version": stamp,
                "priority": {"$min": [{"$ifNull": ["$priority", priority]}, priority]},
                "attempts": _reset("attempts", 0),
                "run_after": _reset("run_after", "$$NOW"),
                **{f: _reset(f, None) for f in _CLEARED},
                "rerun": {"$cond": [running, True, {"$ifNull": ["$rerun", False]}]},
                "status": {
                    "$switch": {
                        "branches": [
                            {"case": {"$in": [status, ["running", "dead"]]}, "then": status}
                        ],
                        "default": "queued",
                    }
                },
                "created_at": {"$ifNull": ["$created_at", "$$NOW"]},
                "updated_at": "$$NOW",
            }
        }
    ]
    return db.tasks.find_one_and_update(
        {"kind": kind, "key": key},
        update,
        upsert=True,
        session=session,
        return_document=ReturnDocument.AFTER,
    )
