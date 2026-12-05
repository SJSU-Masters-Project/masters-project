"""Resume and account purges, and the daily orphan sweep. Runs on the team services host under the purge's own
database user, which holds the deletion rights.

    python -m screening.purge            # lease purge tasks; run the orphan sweep once a day

A purge starts at least 2 minutes after the deletion. It waits, requeuing itself every 5 minutes without counting
an attempt, while any other task naming the resume (or the user) is running, and cancels those still queued. A user
purge also waits for scorer and allocation runs that started before the deletion and are not finished; past an
hour the wait raises an alarm. While a legal hold covers the user, or an application of the resume being purged, it
deletes and pseudonymises nothing: it requeues itself daily and keeps the hold alarm raised. Every deletion
transaction re-reads the holds and increments the user's write counter, so a hold placed during a purge stops it
before its next deletion. Stored files are deleted, every version, only right after a deletion transaction that
found no hold, and before the resume documents go. The purge finishes when a check made after deleting finds
nothing left.
"""
import logging
import os
import secrets
import signal
import threading
import time
from datetime import UTC, datetime, timedelta

from pymongo import ReturnDocument

from screening import metrics
from screening import queue as q

log = logging.getLogger("screening.purge")
START_DELAY = timedelta(minutes=2)
WAIT_RETRY = timedelta(minutes=5)
HOLD_RETRY = timedelta(days=1)
WAIT_ALARM = timedelta(hours=1)
ORPHAN_AGE = timedelta(days=1)


class Waiting(Exception):
    """The purge cannot proceed yet; it is requeued after `delay` without counting an attempt."""

    def __init__(self, reason, delay=WAIT_RETRY):
        super().__init__(reason)
        self.reason, self.delay = reason, delay


def _now():
    return datetime.now(UTC)


def requeue(db, task, delay, reason):
    """Back to the queue after `delay`, conditional on the lease, with the attempt taken back."""
    db.tasks.update_one(
        {"_id": task["_id"], "lease_token": task["lease_token"], "status": "running"},
        {"$set": {"status": "queued", "lease_token": None, "run_after": _now() + delay, "last_error": reason,
                  "updated_at": _now()},
         "$inc": {"attempts": -1}})


def holds(db, user_id, resume_id=None, session=None):
    """Legal holds in force that stop this purge: on the user, or on an application of the resume (or of any of
    the user's applications, for a user purge)."""
    apps = db.applications.find({"resume_id": resume_id} if resume_id else {"candidate_user_id": user_id},
                                {"_id": 1}, session=session)
    targets = [user_id, *(a["_id"] for a in apps)]
    return list(db.legal_holds.find({"target_id": {"$in": targets}, "released_at": None}, session=session))


def _other_tasks(db, task, field, value):
    return {"_id": {"$ne": task["_id"]}, field: value, "kind": {"$nin": list(q.PURGE_KINDS)}}


def _wait_for_tasks(db, task, field, value, since):
    """Cancel queued tasks naming the resume or user; wait while any is running."""
    db.tasks.update_many({**_other_tasks(db, task, field, value), "status": "queued"},
                         {"$set": {"status": "cancelled", "updated_at": _now()}})
    if db.tasks.find_one({**_other_tasks(db, task, field, value), "status": "running"}, {"_id": 1}):
        if _now() - since > WAIT_ALARM:
            metrics.emit("purge_waiting_too_long", 1, kind=task["kind"])
        raise Waiting("waiting for running tasks")


def _wait_for_runs(db, user_id, since):
    """A user purge waits for scorer and allocation runs that started before the deletion and are unfinished."""
    for coll in ("score_runs", "allocation_rounds"):
        if db[coll].find_one({"started_at": {"$lt": since}, "status": {"$nin": ["done", "failed"]}}, {"_id": 1}):
            if _now() - since > WAIT_ALARM:
                metrics.emit("purge_waiting_too_long", 1, kind="user.purge")
            raise Waiting(f"waiting for unfinished {coll}")


def _fenced(db, task, user_id, resume_id, fn):
    """One deletion transaction: under the lease, with the holds re-read and the user's write counter raised."""
    def txn(session):
        q._claim(db, task, session)
        if holds(db, user_id, resume_id, session):
            raise Waiting("a legal hold covers this data", HOLD_RETRY)
        db.users.update_one({"_id": user_id}, {"$inc": {"screening_writes": 1}}, session=session)
        return fn(session)

    with db.client.start_session() as s:
        return s.with_transaction(txn)


def _redact_evaluations(db, query, session):
    """Remove resume excerpts from evaluations: requirement statuses, routes, credit and scores stay."""
    keep = ("relation", "held_label", "passage", "pass")
    for ev in db.match_evaluations.find(query, {"requirements": 1}, session=session):
        reqs = [{**r, "evidence": r["evidence"] and {k: v for k, v in r["evidence"].items() if k in keep}}
                for r in ev.get("requirements", [])]
        db.match_evaluations.update_one({"_id": ev["_id"]}, {"$set": {"requirements": reqs, "redacted": True}},
                                        session=session)


def _derived_left(db, resume_ids):
    """What is still derived from these resumes (the check after deleting)."""
    rids = list(resume_ids)
    return {
        "extracted_skills": db.extracted_skills.count_documents({"entity_id": {"$in": rids}}),
        "profile_suggestions": db.profile_suggestions.count_documents({"resume_id": {"$in": rids}}),
        "inference_cache": db.inference_cache.count_documents({"resume_id": {"$in": rids}}),
        "term_resolutions": db.term_resolutions.count_documents({"resume_ids": {"$in": rids}}),
        "resume_text": db.resumes.count_documents({"_id": {"$in": rids}, "$or": [
            {"text": {"$nin": [None, ""]}}, {"filename": {"$ne": None}}]}),
        "evaluation_excerpts": db.match_evaluations.count_documents(
            {"resume_id": {"$in": rids}, "redacted": {"$ne": True}}),
    }


def _delete_derived(db, resume_ids, session):
    rids = list(resume_ids)
    db.extracted_skills.delete_many({"entity_id": {"$in": rids}}, session=session)
    db.profile_suggestions.delete_many({"resume_id": {"$in": rids}}, session=session)
    db.inference_cache.delete_many({"resume_id": {"$in": rids}}, session=session)
    db.term_resolutions.update_many({"resume_ids": {"$in": rids}}, {"$pullAll": {"resume_ids": rids}},
                                    session=session)
    db.term_resolutions.delete_many({"resume_ids": {"$size": 0}}, session=session)
    db.resumes.update_many({"_id": {"$in": rids}}, {"$set": {"text": None, "filename": None},
                                                     "$unset": {"text_chars": ""}}, session=session)
    _redact_evaluations(db, {"resume_id": {"$in": rids}}, session)


def purge_resume(db, task, storage):
    """`resume.purge`: everything derived from one deleted resume, and its stored file."""
    rid, resume = task["resume_id"], db.resumes.find_one({"_id": task["resume_id"]})
    if resume is None:
        return "already removed"  # a user purge removed it
    deleted = resume.get("deleted_at") or task["created_at"]
    if _now() - deleted < START_DELAY:
        raise Waiting("starting 2 minutes after the deletion", START_DELAY)
    if holds(db, resume["user_id"], rid):
        metrics.emit("purge_blocked_by_hold", 1, kind="resume.purge")
        raise Waiting("a legal hold covers this data", HOLD_RETRY)
    _wait_for_tasks(db, task, "resume_id", rid, deleted)
    _fenced(db, task, resume["user_id"], rid, lambda s: _delete_derived(db, [rid], s))
    if resume.get("storage"):
        storage.delete_all_versions(resume["storage"])
    left = _derived_left(db, [rid])
    if any(left.values()):
        raise Waiting(f"left after deleting: {left}", timedelta(seconds=0))
    return "purged"


def _token(db, user_id):
    """One random token per user, kept on the `deleting` user document so a retry reuses it."""
    user = db.users.find_one_and_update(
        {"_id": user_id, "pseudonym_token": None},
        {"$set": {"pseudonym_token": "u_" + secrets.token_hex(12)}}, return_document=ReturnDocument.AFTER)
    return (user or db.users.find_one({"_id": user_id}))["pseudonym_token"]


PSEUDONYMISED = [  # (collection, field) holding a user id in kept decision records
    ("match_evaluations", "candidate_user_id"), ("applications", "candidate_user_id"),
    ("applications", "status_history.by"), ("job_requirements", "frozen_by"), ("review_requests", "answered_by"),
    ("allocations", "candidate_user_id"), ("allocation_rounds", "requested_by"), ("audit_runs", "requested_by"),
    ("jobs", "created_by"), ("companies", "created_by"), ("legal_holds", "placed_by"),
]


def _pseudonymise(db, user_id, token, session):
    for coll, field in PSEUDONYMISED:
        if "." in field:
            arr, sub = field.split(".")
            db[coll].update_many({field: user_id}, {"$set": {f"{arr}.$[e].{sub}": token}},
                                 array_filters=[{f"e.{sub}": user_id}], session=session)
        else:
            db[coll].update_many({field: user_id}, {"$set": {field: token}}, session=session)


def _identified(db, user_id):
    return sum(db[c].count_documents({f: user_id}) for c, f in PSEUDONYMISED)


def purge_user(db, task, storage, clerk=None):
    """`user.purge`: the deleted account's data, keeping decision records with the user id replaced by a token."""
    uid = task["user_id"]
    user = db.users.find_one({"_id": uid})
    if user is None:
        return "already removed"
    since = user.get("deleting_at") or task["created_at"]
    if _now() - since < START_DELAY:
        raise Waiting("starting 2 minutes after the deletion", START_DELAY)
    if holds(db, uid):
        metrics.emit("purge_blocked_by_hold", 1, kind="user.purge")
        raise Waiting("a legal hold covers this data", HOLD_RETRY)
    _wait_for_tasks(db, task, "user_id", uid, since)
    _wait_for_runs(db, uid, since)
    token = _token(db, uid)
    resumes = list(db.resumes.find({"user_id": uid}, {"storage": 1}))
    rids = [r["_id"] for r in resumes]
    while _identified(db, uid):  # repeat until a pass finds nothing left to replace
        _fenced(db, task, uid, None, lambda s: _pseudonymise(db, uid, token, s))

    def delete(session):
        _delete_derived(db, rids, session)
        db.skill_corrections.delete_many({"user_id": uid}, session=session)
        db.profiles.delete_many({"user_id": uid}, session=session)
        db.review_requests.update_many({"application_id": {"$in": [a["_id"] for a in db.applications.find(
            {"candidate_user_id": token}, {"_id": 1}, session=session)]}},
            {"$set": {"message": None}}, session=session)
        db.term_resolutions.update_many({"user_ids": uid}, {"$pull": {"user_ids": uid}}, session=session)
        db.inference_cache.delete_many({"user_id": uid}, session=session)
        for coll in ("match_scores", "explanations"):
            db[coll].delete_many({"user_id": uid}, session=session)
        db.companies.update_many({"member_ids": uid}, {"$pull": {"member_ids": uid}}, session=session)
        db.tasks.delete_many({"user_id": uid, "_id": {"$ne": task["_id"]}}, session=session)

    _fenced(db, task, uid, None, delete)
    for r in resumes:
        if r.get("storage"):
            storage.delete_all_versions(r["storage"])
    left = _derived_left(db, rids)
    if any(left.values()) or _identified(db, uid):
        raise Waiting(f"left after deleting: {left}", timedelta(seconds=0))
    if clerk is not None:
        clerk(user)
    auth = user.get("auth") or {}

    def finish(session):
        q._claim(db, task, session)
        db.resumes.delete_many({"user_id": uid}, session=session)
        db.deleted_subjects.update_one({"provider": auth.get("provider"), "subject": auth.get("subject")},
                                       {"$set": {"deleted_at": _now()}}, upsert=True, session=session)
        db.users.delete_one({"_id": uid}, session=session)

    with db.client.start_session() as s:
        s.with_transaction(finish)
    return "purged"


# storage --------------------------------------------------------------------------------------------------------

class Storage:
    """Deletes resume files where the careers API stored them: every version in S3, or the file under the local
    root. Lists stored keys for the orphan sweep."""

    def __init__(self, bucket=None, region=None, local_root=None):
        self.bucket = bucket or os.environ.get("RESUME_S3_BUCKET")
        self.region = region or os.environ.get("RESUME_S3_REGION")
        from screening.storage import LOCAL_DEFAULT
        self.local_root = local_root or os.environ.get("RESUME_LOCAL_ROOT", str(LOCAL_DEFAULT))

    def _s3(self):
        import boto3
        return boto3.client("s3", region_name=self.region)

    def delete_all_versions(self, storage):
        key = storage["key"]
        if not key.startswith("resumes/"):
            raise ValueError(f"unexpected storage key {key!r}")
        if storage["backend"] == "s3":
            s3 = self._s3()
            pages = s3.get_paginator("list_object_versions").paginate(Bucket=self.bucket, Prefix=key)
            for page in pages:
                objs = [{"Key": v["Key"], "VersionId": v["VersionId"]}
                        for v in page.get("Versions", []) + page.get("DeleteMarkers", []) if v["Key"] == key]
                if objs:
                    s3.delete_objects(Bucket=self.bucket, Delete={"Objects": objs, "Quiet": True})
        else:
            from pathlib import Path
            root = Path(self.local_root).resolve()
            target = (root / key).resolve()
            if root in target.parents:
                target.unlink(missing_ok=True)

    def stored(self):
        """(key, storage field, last modified) of every stored resume file."""
        if self.bucket:
            s3 = self._s3()
            for page in s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix="resumes/"):
                for o in page.get("Contents", []):
                    yield o["Key"], {"backend": "s3", "key": o["Key"]}, o["LastModified"]
            return
        from pathlib import Path
        root = Path(self.local_root).resolve() / "resumes"
        for p in root.rglob("*") if root.exists() else ():
            if p.is_file():
                key = str(p.relative_to(root.parent))
                yield key, {"backend": "local", "key": key}, datetime.fromtimestamp(p.stat().st_mtime, UTC)


def orphan_sweep(db, storage, now=None):
    """Delete stored files older than a day that no resume document refers to. A resume document is removed only
    by a purge that passed its hold check, so a held resume's file always has its document."""
    now, removed = now or _now(), 0
    for key, field, modified in storage.stored():
        if now - modified < ORPHAN_AGE:
            continue
        if db.resumes.find_one({"storage.key": key}, {"_id": 1}) is None:
            storage.delete_all_versions(field)
            removed += 1
    metrics.emit("orphans_removed", removed)
    return removed


def clerk_deleter():
    """Deletes the Clerk user of a purged account, when CLERK_SECRET_KEY is configured; a missing user counts as
    already deleted."""
    from screening.settings import secret
    key = secret("CLERK_SECRET_KEY")
    if not key:
        return None

    def delete(user):
        import urllib.error
        import urllib.request
        auth = user.get("auth") or {}
        if auth.get("provider") != "clerk":
            return
        req = urllib.request.Request(f"https://api.clerk.com/v1/users/{auth['subject']}", method="DELETE",
                                     headers={"Authorization": f"Bearer {key}"})
        try:
            urllib.request.urlopen(req, timeout=30).close()
        except urllib.error.HTTPError as e:
            if e.code != 404:
                raise
    return delete


def run_one(db, storage, clerk=None):
    task = q.lease(db, list(q.PURGE_KINDS))
    if task is None:
        return False
    try:
        fn = purge_resume if task["kind"] == "resume.purge" else purge_user
        outcome = fn(db, task, storage, clerk) if fn is purge_user else fn(db, task, storage)
        q._end(db, task, "done", outcome)
        log.info("task %s %s: %s", task["kind"], task["_id"], outcome)
    except Waiting as w:
        requeue(db, task, w.delay, w.reason)
        log.info("task %s %s: %s", task["kind"], task["_id"], w.reason)
    except q.StaleLease:
        pass
    except Exception as e:
        log.exception("task %s %s failed", task["kind"], task["_id"])
        q.fail(db, task, f"{type(e).__name__}: {e}")
    return True


def main():
    from screening.settings import database
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    db, storage, clerk = database(), Storage(), clerk_deleter()
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    last_sweep = 0.0
    while not stopping.is_set():
        metrics.emit("purge_heartbeat", 1)
        if time.monotonic() - last_sweep > 24 * 3600:
            orphan_sweep(db, storage)
            last_sweep = time.monotonic()
        if not run_one(db, storage, clerk):
            stopping.wait(5)


if __name__ == "__main__":
    main()
