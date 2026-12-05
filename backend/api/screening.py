"""Shared rules of the screening flows (services/screening): the switch, transactions, the applicant
access window and the open-application test. Every screening endpoint returns 404 while
SCREENING_ENABLED is off, so the API then behaves exactly as without screening."""

from datetime import timedelta

from django.conf import settings
from rest_framework.exceptions import NotFound
from rest_framework.permissions import BasePermission

from api.mongo import get_database
from api.timeutils import utcnow

ACCESS_DAYS_AFTER_CLOSE = 180
REVIEW_EXTENSION_DAYS = 30
EMPLOYER_STATUSES = ("new", "reviewing", "shortlisted", "declined", "hired")


def require_screening():
    if not settings.SCREENING_ENABLED:
        raise NotFound("Resource not found.")


class ScreeningEnabled(BasePermission):
    """First permission of every screening endpoint: 404 while screening is off, before any role
    check."""

    def has_permission(self, request, view):
        require_screening()
        return True


def transaction(fn):
    """Run fn(session) in one transaction, with the driver's retries for transient errors."""
    db = get_database()
    with db.client.start_session() as session:
        return session.with_transaction(fn)


def active_version(db, session=None):
    v = db.pipeline_versions.find_one(
        {"active": True}, {"version": 1, "agents": 1}, session=session
    )
    return v


def touch(db, session, *, user_id=None, resume_id=None, job_id=None, field="screening_writes"):
    """Increment a counter on each named document, so this transaction conflicts with a concurrent
    deletion, legal hold or requirements freeze that writes the same document, and one of them
    retries."""
    for coll, oid in (("users", user_id), ("resumes", resume_id), ("jobs", job_id)):
        if oid is not None:
            db[coll].update_one({"_id": oid}, {"$inc": {field: 1}}, session=session)


def is_open_application(app, job):
    return (
        job is not None
        and job.get("status") == "open"
        and app.get("status") != "withdrawn"
        and app.get("screening_status") != "resume_removed"
    )


def access_window_open(db, app, job, now=None):
    """True while the job's company may see the applicant's profile fields, resume and quotes: until
    the earlier of the candidate withdrawing and 180 days after the job closes, extended by an open
    review request made inside the window until it is answered, at most 30 days from the request."""
    now = now or utcnow()
    ends = []
    if app.get("withdrawn_at"):
        ends.append(app["withdrawn_at"])
    if job and job.get("closed_at"):
        ends.append(job["closed_at"] + timedelta(days=ACCESS_DAYS_AFTER_CLOSE))
    end = min(ends) if ends else None
    if end is None or now < end:
        return True
    for r in db.review_requests.find({"application_id": app["_id"], "answered_at": None}):
        if r["created_at"] < end and now < r["created_at"] + timedelta(days=REVIEW_EXTENSION_DAYS):
            return True
    return False


def redact(requirements):
    """An explanation without resume quotes: requirement statuses, routes and credit only."""
    out = []
    for r in requirements:
        ev = r.get("evidence") or None
        if ev:
            ev = {k: v for k, v in ev.items() if k in ("relation", "held_label", "passage", "pass")}
        out.append({**r, "evidence": ev})
    return out
