"""The task queue in MongoDB: enqueue, lease, renew, fenced completion, failures, outages and the scheduler sweep.

A task is created by an upsert inside the transaction that makes the work necessary, leased by one worker at a
time under a random lease token, and finished in one transaction that also checks the token, so a worker that has
lost its lease can never write a result. Every rule here is one of the queue rules listed in the README; the tests in
tests/test_queue.py exercise each of them.
"""
import uuid
from datetime import UTC, datetime, timedelta

from pymongo import ASCENDING, ReturnDocument

WORKER_KINDS = ("resume.extract", "resume.resolve", "job.process", "application.screen",
                "job.requirements_apply", "version.reprocess")
PURGE_KINDS = ("resume.purge", "user.purge")
VERSIONED = set(WORKER_KINDS)
LEASE = timedelta(minutes=10)
RENEW_CAP = timedelta(minutes=30)
BACKOFF_MINUTES = (1, 4, 16, 64)
MAX_ATTEMPTS = 5
OUTAGE_RETRY = timedelta(minutes=5)
OUTAGE_GRACE = timedelta(hours=24)
DONE_TTL_SECONDS = 30 * 24 * 3600


class StaleLease(Exception):
    """The task no longer belongs to this lease; whatever the holder computed is discarded."""


class Cancelled(Exception):
    """The task's user or resume is gone; the task ends `cancelled` with nothing written."""


class Superseded(Exception):
    """A newer revision or version exists; the task ends `done` with outcome `superseded`."""


class VersionSuperseded(Superseded):
    """The task's pipeline version is no longer active."""


def now():
    return datetime.now(UTC)


def ensure_indexes(db):
    t = db.tasks
    t.create_index([("kind", ASCENDING), ("key", ASCENDING)], unique=True)
    t.create_index([("kind", ASCENDING), ("status", ASCENDING), ("pipeline_version", ASCENDING),
                    ("priority", ASCENDING), ("run_after", ASCENDING)])
    t.create_index([("user_id", ASCENDING), ("status", ASCENDING)])
    t.create_index([("resume_id", ASCENDING), ("status", ASCENDING)])
    t.create_index("updated_at", expireAfterSeconds=DONE_TTL_SECONDS,
                   partialFilterExpression={"status": {"$in": ["done", "cancelled"]}})
    db.pipeline_versions.create_index("version", unique=True)


def active_version(db, session=None):
    v = db.pipeline_versions.find_one({"active": True}, {"version": 1}, session=session)
    return v and v["version"]


def owner_is_live(db, task, session=None):
    """True when the task's user is active and its resume is not deleted (tasks that name them)."""
    if task.get("user_id") is not None:
        u = db.users.find_one({"_id": task["user_id"]}, {"status": 1}, session=session)
        if not u or u.get("status") != "active":
            return False
    if task.get("resume_id") is not None:
        r = db.resumes.find_one({"_id": task["resume_id"]}, {"deleted_at": 1}, session=session)
        if not r or r.get("deleted_at") is not None:
            return False
    return True


# Rule 1: enqueue ---------------------------------------------------------------------------------------------

_CLEARED = {"outcome": None, "last_error": None, "outage_since": None, "progress": None}


def _reset(field, default):
    """Expression: the default when the task is new or finished (done or cancelled), else the stored value."""
    return {"$cond": [{"$in": [{"$ifNull": ["$status", "new"]}, ["new", "done", "cancelled"]]}, default, f"${field}"]}


def enqueue(db, kind, key, *, session=None, user_id=None, resume_id=None, company_id=None, priority=0):
    """Upsert a task (queue rule 1). Returns the task document, or None when the owner is gone. Callers pass the
    session of the business transaction the task belongs to."""
    probe = {"kind": kind, "user_id": user_id, "resume_id": resume_id}
    if kind not in PURGE_KINDS and not owner_is_live(db, probe, session):
        return None
    version = active_version(db, session) if kind in VERSIONED else None
    status = {"$ifNull": ["$status", "new"]}
    stamp = {"$cond": [{"$eq": [status, "running"]}, "$pipeline_version", version]} if kind in VERSIONED else None
    update = [{"$set": {
        "kind": kind, "key": key, "user_id": user_id, "resume_id": resume_id, "company_id": company_id,
        "pipeline_version": stamp,
        "priority": {"$min": [{"$ifNull": ["$priority", priority]}, priority]},
        "attempts": _reset("attempts", 0),
        "run_after": _reset("run_after", "$$NOW"),
        **{f: _reset(f, None) for f in _CLEARED},
        "rerun": {"$cond": [{"$eq": [status, "running"]}, True, {"$ifNull": ["$rerun", False]}]},
        "status": {"$switch": {"branches": [{"case": {"$in": [status, ["running", "dead"]]}, "then": status}],
                               "default": "queued"}},
        "created_at": {"$ifNull": ["$created_at", "$$NOW"]},
        "updated_at": "$$NOW",
    }}]
    return db.tasks.find_one_and_update({"kind": kind, "key": key}, update, upsert=True, session=session,
                                        return_document=ReturnDocument.AFTER)


def revive(db, task_id, *, session=None):
    """Return a dead task to the queue with its counters cleared (admin requeue, employer retry, re-processing)."""
    return db.tasks.find_one_and_update(
        {"_id": task_id, "status": "dead"},
        {"$set": {"status": "queued", "attempts": 0, "run_after": now(), **_CLEARED, "rerun": False,
                  "updated_at": now()}},
        session=session, return_document=ReturnDocument.AFTER)


# Rules 2 and 4: leasing and renewal ----------------------------------------------------------------------------

def lease(db, kinds, version=None):
    """Atomically take the most urgent due queued task of these kinds (queue rule 2), or None."""
    versioned = [k for k in kinds if k in VERSIONED]
    plain = [k for k in kinds if k not in VERSIONED]
    match = []
    if versioned:
        match.append({"kind": {"$in": versioned}, "pipeline_version": version})
    if plain:
        match.append({"kind": {"$in": plain}})
    lease_ms = int(LEASE.total_seconds() * 1000)
    return db.tasks.find_one_and_update(
        {"$or": match, "status": "queued", "attempts": {"$lt": MAX_ATTEMPTS},
         "$expr": {"$lte": ["$run_after", "$$NOW"]}},  # the server's clock, as everywhere in the queue
        [{"$set": {"status": "running", "lease_token": uuid.uuid4().hex, "lease_until": {"$add": ["$$NOW", lease_ms]},
                   "leased_at": "$$NOW", "updated_at": "$$NOW", "attempts": {"$add": ["$attempts", 1]}}}],
        sort=[("priority", ASCENDING), ("run_after", ASCENDING)], return_document=ReturnDocument.AFTER)


def renew(db, task):
    """Extend the lease (queue rule 4); refused once 30 minutes have passed since the lease began."""
    cap_ms, lease_ms = int(RENEW_CAP.total_seconds() * 1000), int(LEASE.total_seconds() * 1000)
    return db.tasks.update_one(
        {"_id": task["_id"], "lease_token": task["lease_token"], "status": "running",
         "$expr": {"$lt": ["$$NOW", {"$add": [task["leased_at"], cap_ms]}]}},
        [{"$set": {"lease_until": {"$add": ["$$NOW", lease_ms]}, "updated_at": "$$NOW"}}]).modified_count == 1


# Rule 6: fenced completion -------------------------------------------------------------------------------------

def _claim(db, task, session):
    """Write the task under its lease token inside the transaction, so a concurrent change to it conflicts."""
    r = db.tasks.update_one({"_id": task["_id"], "lease_token": task["lease_token"], "status": "running"},
                            {"$set": {"updated_at": now()}}, session=session)
    if r.matched_count != 1:
        raise StaleLease(task["_id"])


def _touch_owner(db, task, session):
    """Increment the write counters on the user and resume documents, so a concurrent deletion conflicts."""
    if task.get("user_id") is not None:
        db.users.update_one({"_id": task["user_id"]}, {"$inc": {"screening_writes": 1}}, session=session)
    if task.get("resume_id") is not None:
        db.resumes.update_one({"_id": task["resume_id"]}, {"$inc": {"screening_writes": 1}}, session=session)


def _finish(db, task, session, outcome=None):
    """`done`, or back to `queued` with counters cleared when a rerun was asked for while it ran."""
    t = now()
    current = db.tasks.find_one({"_id": task["_id"]}, {"rerun": 1}, session=session)
    if current.get("rerun"):
        update = {"status": "queued", "rerun": False, "attempts": 0, "run_after": t, **_CLEARED}
    else:
        update = {"status": "done", "outcome": outcome, "outage_since": None}
    db.tasks.update_one({"_id": task["_id"]}, {"$set": {**update, "lease_token": None, "updated_at": t}},
                        session=session)


def complete(db, task, write):
    """Run `write(session)` and finish the task in one transaction (queue rule 6).

    `write` raises Superseded to end the task `done` with outcome `superseded`, and may return an outcome string.
    Returns "done", "superseded", "cancelled" or "stale". A deletion committed while this transaction is open
    makes it conflict; the driver retries it and the retry sees the deletion.
    """
    def txn(session):
        _claim(db, task, session)
        if not owner_is_live(db, task, session):
            raise Cancelled(task["_id"])
        if task["kind"] in VERSIONED and active_version(db, session) != task["pipeline_version"]:
            raise VersionSuperseded(task["_id"])
        _touch_owner(db, task, session)
        outcome = write(session)
        _finish(db, task, session, outcome)
        return "done"

    with db.client.start_session() as s:
        try:
            return s.with_transaction(txn)
        except StaleLease:
            return "stale"
        except Cancelled:
            _end(db, task, "cancelled")
            return "cancelled"
        except VersionSuperseded:
            _end(db, task, "done", "superseded")
            requeue = ON_VERSION_SUPERSEDED.get(task["kind"])
            if requeue:
                requeue(db, task)
            return "superseded"
        except Superseded:
            _end(db, task, "done", "superseded")
            return "superseded"


# kind -> fn(db, task): re-enqueue at the active version when the result is still missing there (queue rule 6)
ON_VERSION_SUPERSEDED = {}


def step(db, task, write):
    """One batch of a batched task (queue rule 11): `write(session)` and the progress it returns are written in one
    transaction conditional on the lease token, and the renewal cap restarts. Returns the new progress, or None
    when the lease was lost or the task was superseded (it has then ended)."""
    def txn(session):
        _claim(db, task, session)
        if task["kind"] in VERSIONED and active_version(db, session) != task["pipeline_version"]:
            raise VersionSuperseded(task["_id"])
        progress = write(session)
        db.tasks.update_one({"_id": task["_id"]}, [{"$set": {"progress": progress, "leased_at": "$$NOW",
                                                              "updated_at": "$$NOW"}}], session=session)
        return progress

    with db.client.start_session() as s:
        try:
            progress = s.with_transaction(txn)
        except StaleLease:
            return None
        except Superseded:
            _end(db, task, "done", "superseded")
            return None
    task["progress"] = progress
    task["leased_at"] = db.tasks.find_one({"_id": task["_id"]}, {"leased_at": 1})["leased_at"]
    return progress


def _end(db, task, status, outcome=None):
    db.tasks.update_one({"_id": task["_id"], "lease_token": task["lease_token"]},
                        {"$set": {"status": status, "outcome": outcome, "lease_token": None, "updated_at": now()}})


def cancel_if_owner_gone(db, task):
    """Queue rule 5: right after leasing, a task whose user or resume is gone ends `cancelled` before any work."""
    if task["kind"] in PURGE_KINDS or owner_is_live(db, task):
        return False
    _end(db, task, "cancelled")
    return True


# Rules 8 and 9: failures, outages and dead effects --------------------------------------------------------------

DEAD_EFFECTS = {}  # kind -> fn(db, task, session), applied in the transaction that marks the task dead


def _mark_dead(db, task, session, error=None):
    db.tasks.update_one({"_id": task["_id"]}, {"$set": {"status": "dead", "lease_token": None, "last_error": error,
                                                        "outage_since": None, "updated_at": now()}},
                        session=session)
    effect = DEAD_EFFECTS.get(task["kind"])
    if effect:
        effect(db, task, session)


def fail(db, task, error):
    """Queue rule 8: back to the queue with backoff, or `dead` on the fifth failure. Ignored for a stale lease."""
    def txn(session):
        current = db.tasks.find_one({"_id": task["_id"], "lease_token": task["lease_token"], "status": "running"},
                                    session=session)
        if current is None:
            return "stale"
        if current["attempts"] >= MAX_ATTEMPTS:
            _mark_dead(db, current, session, error)
            return "dead"
        delay = timedelta(minutes=BACKOFF_MINUTES[min(current["attempts"], len(BACKOFF_MINUTES)) - 1])
        db.tasks.update_one({"_id": task["_id"]}, {"$set": {
            "status": "queued", "run_after": now() + delay, "last_error": error, "outage_since": None,
            "lease_token": None, "updated_at": now()}}, session=session)
        return "queued"

    with db.client.start_session() as s:
        return s.with_transaction(txn)


def outage(db, task, error):
    """Queue rule 9: a dependency outage returns the task in 5 minutes and takes back its attempt, until the
    outage has lasted 24 hours; after that each return counts, so the task eventually becomes `dead`."""
    def txn(session):
        current = db.tasks.find_one({"_id": task["_id"], "lease_token": task["lease_token"], "status": "running"},
                                    session=session)
        if current is None:
            return "stale"
        t = now()
        since = current.get("outage_since") or t
        counts = t - since >= OUTAGE_GRACE
        if counts and current["attempts"] >= MAX_ATTEMPTS:
            _mark_dead(db, current, session, error)
            return "dead"
        db.tasks.update_one({"_id": task["_id"]}, {
            "$set": {"status": "queued", "run_after": t + OUTAGE_RETRY, "last_error": error, "outage_since": since,
                     "lease_token": None, "updated_at": t},
            "$inc": {"attempts": 0 if counts else -1}}, session=session)
        return "queued"

    with db.client.start_session() as s:
        return s.with_transaction(txn)


def release(db, task):
    """Give a lease back on shutdown at a safe point, taking back its attempt."""
    db.tasks.update_one({"_id": task["_id"], "lease_token": task["lease_token"], "status": "running"},
                        {"$set": {"status": "queued", "lease_token": None, "run_after": now(), "updated_at": now()},
                         "$inc": {"attempts": -1}})


# Rule 3: scheduler sweep -----------------------------------------------------------------------------------------

def sweep(db):
    """One pass of the scheduler (queue rule 3). Returns counts of what it changed."""
    t, counts = now(), {"returned": 0, "dead": 0, "restamped": 0, "superseded": 0}
    expired = {"status": "running", "$expr": {"$lt": ["$lease_until", "$$NOW"]}}
    for task in db.tasks.find(expired):
        def txn(session, task=task):
            cur = db.tasks.find_one({"_id": task["_id"], **expired}, session=session)
            if cur is None:
                return None
            if cur["attempts"] >= MAX_ATTEMPTS:
                _mark_dead(db, cur, session, "lease expired")
                return "dead"
            db.tasks.update_one({"_id": cur["_id"]}, {"$set": {"status": "queued", "lease_token": None,
                                                                "run_after": t, "updated_at": t}}, session=session)
            return "returned"
        with db.client.start_session() as s:
            r = s.with_transaction(txn)
        if r:
            counts[r] += 1
    for task in db.tasks.find({"status": "queued", "attempts": {"$gte": MAX_ATTEMPTS}}):
        with db.client.start_session() as s:
            s.with_transaction(lambda session, task=task: _mark_dead(db, task, session, "attempts exhausted"))
        counts["dead"] += 1
    version = active_version(db)
    if version:
        stale = {"status": "queued", "kind": {"$in": list(VERSIONED)}, "pipeline_version": {"$ne": version}}
        counts["superseded"] = db.tasks.update_many(
            {**stale, "kind": "version.reprocess"},
            {"$set": {"status": "done", "outcome": "superseded", "updated_at": t}}).modified_count
        counts["restamped"] = db.tasks.update_many(
            {**stale, "kind": {"$in": [k for k in VERSIONED if k != "version.reprocess"]}},
            {"$set": {"pipeline_version": version, "updated_at": t}}).modified_count
    return counts


def transaction(db, fn):
    """Run fn(session) in a transaction with the driver's retries for transient errors (queue rule 7)."""
    with db.client.start_session() as s:
        return s.with_transaction(fn)

