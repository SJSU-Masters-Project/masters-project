"""Resume and account deletion with screening on. Each is one transaction that marks the resume or
the user deleted, takes their applications out of screening, cancels their queued work and upserts
the purge task. The purge (services/screening, screening/purge.py, on the team services host)
deletes the stored file and everything derived from it after its legal-hold check, so nothing is
removed here that a hold might need."""

from api import task_queue
from api.timeutils import utcnow


def _cancel_queued(db, session, query):
    db.tasks.update_many(
        {**query, "status": "queued", "kind": {"$nin": list(task_queue.PURGE_KINDS)}},
        {"$set": {"status": "cancelled", "updated_at": utcnow()}},
        session=session,
    )


def delete_resume(db, resume, session):
    """Mark the resume deleted, mark its open applications `resume_removed` (raising their
    `screen_revision` so no queued screen can become current), cancel its queued tasks and upsert
    its `resume.purge`."""
    now = utcnow()
    db.resumes.update_one(
        {"_id": resume["_id"]},
        {"$set": {"deleted_at": now}, "$inc": {"screening_writes": 1}},
        session=session,
    )
    _cancel_queued(db, session, {"resume_id": resume["_id"]})
    db.applications.update_many(
        {"resume_id": resume["_id"], "status": {"$ne": "withdrawn"}},
        {"$set": {"screening_status": "resume_removed"}, "$inc": {"screen_revision": 1}},
        session=session,
    )
    task_queue.enqueue(
        db,
        "resume.purge",
        str(resume["_id"]),
        session=session,
        user_id=resume["user_id"],
        resume_id=resume["_id"],
    )


def tombstone(db, user, session):
    """Account deletion, first step: the user becomes `deleting`, their
    applications are withdrawn, their queued tasks cancelled, their Clerk subject recorded so no
    token re-creates the account, they leave their companies, and `user.purge` is upserted."""
    now = utcnow()
    uid = user["_id"]
    db.users.update_one(
        {"_id": uid},
        {"$set": {"status": "deleting", "deleting_at": now}, "$inc": {"screening_writes": 1}},
        session=session,
    )
    db.applications.update_many(
        {"candidate_user_id": uid, "status": {"$ne": "withdrawn"}},
        {
            "$set": {"status": "withdrawn", "withdrawn_at": now},
            "$inc": {"screen_revision": 1},
            "$push": {
                "status_history": {"status": "withdrawn", "by": uid, "role": "candidate", "at": now}
            },
        },
        session=session,
    )
    _cancel_queued(db, session, {"user_id": uid})
    auth = user.get("auth") or {}
    db.deleted_subjects.update_one(
        {"provider": auth.get("provider"), "subject": auth.get("subject")},
        {"$set": {"deleted_at": now}},
        upsert=True,
        session=session,
    )
    for company in db.companies.find({"member_ids": uid}, {"_id": 1}, session=session):
        db.companies.update_one(
            {"_id": company["_id"]}, {"$pull": {"member_ids": uid}}, session=session
        )
        left = db.companies.find_one({"_id": company["_id"]}, {"member_ids": 1}, session=session)
        if not (left or {}).get("member_ids"):
            task_queue.enqueue(
                db, "company.close", str(company["_id"]), session=session, company_id=company["_id"]
            )
    task_queue.enqueue(db, "user.purge", str(uid), session=session, user_id=uid)
