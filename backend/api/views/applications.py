"""Applications: applying, the employer's ranked applicant list, an application's detail, status
changes, withdrawing, swapping the resume, the resume download, the explanation and review requests.
Every endpoint returns 404 while SCREENING_ENABLED is off.

Applicants are ordered by requirement coverage, then application time. No one is rejected by the
score; the employer moves applications between statuses. The company sees the applicant's shared
profile fields, resume and resume quotes only inside the access window
(api.screening.access_window_open)."""

from bson import ObjectId
from django.http import FileResponse
from drf_spectacular.types import OpenApiTypes
from drf_spectacular.utils import extend_schema
from rest_framework.exceptions import NotFound
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from api import task_queue
from api.errors import ApiError
from api.events import emit_event
from api.mongo import get_database
from api.permissions import IsCandidate, IsEmployerOrAdmin
from api.screening import (
    EMPLOYER_STATUSES,
    ScreeningEnabled,
    access_window_open,
    redact,
    require_screening,
    touch,
    transaction,
)
from api.storage import get_storage
from api.timeutils import to_iso, utcnow
from api.views.screening import _job_for_member, primary_resume

AI_NOTICE_VERSION = "2026-12"


def _oid(value):
    if not ObjectId.is_valid(str(value)):
        raise NotFound("Resource not found.")
    return ObjectId(str(value))


def _is_member(request, job):
    from api.views.jobs import _is_member_or_admin

    return _is_member_or_admin(request.user, job)


def _application(request, application_id, *, candidate=False, company=False):
    """The application if the caller may see it (its candidate, the job's company, an admin), else
    404."""
    db = get_database()
    app = db.applications.find_one({"_id": _oid(application_id)})
    if app is None:
        raise NotFound("Resource not found.")
    job = db.jobs.find_one({"_id": app["job_id"]})
    own = str(app["candidate_user_id"]) == request.user.user_id
    member = (
        job is not None and request.user.role in ("employer", "admin") and _is_member(request, job)
    )
    if (
        (candidate and own)
        or (company and member)
        or (not candidate and not company and (own or member))
    ):
        return db, app, job, own, member
    raise NotFound("Resource not found.")


def applicant(db, app):
    """The fields applying shares with the job's company: the public view of the profile plus email
    and phone."""
    from api.views.profiles import _public_view

    user = db.users.find_one({"_id": app["candidate_user_id"]}, {"email": 1}) or {}
    profile = db.profiles.find_one({"user_id": app["candidate_user_id"]})
    out = _public_view(profile) if profile else {"personal": {}}
    out["personal"] = {
        **out.get("personal", {}),
        "email": user.get("email"),
        "phone": ((profile or {}).get("personal") or {}).get("phone"),
    }
    out.pop("visibility", None)
    return out


def _name(db, app):
    profile = db.profiles.find_one({"user_id": app["candidate_user_id"]}, {"personal": 1}) or {}
    user = db.users.find_one({"_id": app["candidate_user_id"]}, {"email": 1}) or {}
    return (profile.get("personal") or {}).get("fullName") or user.get("email")


def _evaluation(db, app):
    ev = app.get("current_evaluation_id") and db.match_evaluations.find_one(
        {"_id": app["current_evaluation_id"]}
    )
    return ev or None


def _summary(db, app, ev, job):
    """One applicant row: coverage (final and base), routes counted, screening state and labels."""
    routes = {}
    for r in (ev or {}).get("requirements", []):
        routes[r["route"]] = routes.get(r["route"], 0) + 1
    current = (
        ev is not None
        and ev.get("requirements_version") == app.get("requirements_version")
        and ev.get("screen_revision") == app.get("screen_revision")
    )
    return {
        "id": str(app["_id"]),
        "job_id": str(app["job_id"]),
        "job_title": (job or {}).get("title"),
        "applied_at": to_iso(app["created_at"]),
        "status": app["status"],
        "screening_status": app.get("screening_status"),
        "rescreening": ev is not None and not current and app.get("screening_status") == "waiting",
        "scores": ev and ev["scores"],
        "agents_ran": bool(ev and ev.get("agents_ran")),
        "language_flag": ev and ev.get("language_flag"),
        "routes": routes,
        "requirements": len((ev or {}).get("requirements", [])),
    }


class JobApplicationsView(APIView):
    """POST /api/v1/jobs/{id}/applications: apply with the primary resume, after the AI-use notice
    (body {"notice_accepted": true}). GET: the job's applicants for its company, by coverage then
    time."""

    def get_permissions(self):
        if self.request.method == "POST":
            return [ScreeningEnabled(), IsAuthenticated(), IsCandidate()]
        return [ScreeningEnabled(), IsAuthenticated(), IsEmployerOrAdmin()]

    @extend_schema(
        request=OpenApiTypes.OBJECT, responses=OpenApiTypes.OBJECT, operation_id="job_apply"
    )
    def post(self, request, job_id):
        require_screening()
        db = get_database()
        uid = ObjectId(request.user.user_id)
        job = db.jobs.find_one({"_id": _oid(job_id), "status": "open"})
        if job is None:
            raise NotFound("Resource not found.")
        if request.data.get("notice_accepted") is not True:
            raise ApiError(400, "notice_required", "Read and accept the notice before applying.")
        resume, _ = primary_resume(db, uid)
        if resume is None:
            raise ApiError(409, "resume_required", "Upload a resume before applying.")
        app = {
            "_id": ObjectId(),
            "job_id": job["_id"],
            "candidate_user_id": uid,
            "resume_id": resume["_id"],
            "screen_revision": 1,
            "status": "new",
            "status_history": [{"status": "new", "by": uid, "role": "candidate", "at": utcnow()}],
            "screening_status": "pending",
            "notice_version": AI_NOTICE_VERSION,
            "created_at": utcnow(),
        }

        def txn(session):
            user = db.users.find_one({"_id": uid}, {"status": 1}, session=session)
            if not user or user.get("status") != "active":
                raise ApiError(403, "forbidden", "This account cannot apply.")
            if db.applications.find_one(
                {"job_id": job["_id"], "candidate_user_id": uid}, session=session
            ):
                raise ApiError(409, "already_applied", "You already applied to this job.")
            cur = db.jobs.find_one(
                {"_id": job["_id"]}, {"requirements_version": 1, "status": 1}, session=session
            )
            if cur["status"] != "open":
                raise NotFound("Resource not found.")
            # writing the job, resume and user documents makes this conflict with a freeze or a
            # deletion
            touch(
                db,
                session,
                user_id=uid,
                resume_id=resume["_id"],
                job_id=job["_id"],
                field="applications_count",
            )
            db.applications.insert_one(
                {**app, "requirements_version": int(cur.get("requirements_version") or 0)},
                session=session,
            )
            task_queue.enqueue(
                db,
                "application.screen",
                f"{app['_id']}:1",
                session=session,
                user_id=uid,
                resume_id=resume["_id"],
            )

        transaction(txn)
        emit_event("application.created", "application", app["_id"], {"job_id": str(job["_id"])})
        return Response({"id": str(app["_id"]), "screening_status": "pending"}, status=201)

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="job_applicants")
    def get(self, request, job_id):
        require_screening()
        db = get_database()
        job = _job_for_member(request, job_id)
        apps = list(db.applications.find({"job_id": job["_id"]}))
        items = []
        for a in apps:
            ev = _evaluation(db, a)
            row = _summary(db, a, ev, job)
            if access_window_open(db, a, job):
                row["name"] = _name(db, a)
                row["applicant"] = applicant(db, a)
            items.append(row)
        items.sort(key=lambda i: (-((i["scores"] or {}).get("final") or -1), i["applied_at"]))
        return Response({"items": items, "total": len(items)})


class ApplicationDetailView(APIView):
    """GET /api/v1/applications/{id}: the candidate's own application, or the company's view of it
    (with `applicant` only inside the access window). PATCH: the employer moves it between statuses;
    the candidate withdraws it (status `withdrawn`)."""

    permission_classes = [ScreeningEnabled, IsAuthenticated]

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="application_retrieve")
    def get(self, request, application_id):
        require_screening()
        db, app, job, own, member = _application(request, application_id)
        out = _summary(db, app, _evaluation(db, app), job)
        out["resume_id"] = str(app["resume_id"])
        out["status_history"] = [
            {"status": h["status"], "role": h.get("role"), "at": to_iso(h["at"])}
            for h in app.get("status_history", [])
        ]
        if member and access_window_open(db, app, job):
            out["applicant"] = applicant(db, app)
        return Response(out)

    @extend_schema(
        request=OpenApiTypes.OBJECT,
        responses=OpenApiTypes.OBJECT,
        operation_id="application_update",
    )
    def patch(self, request, application_id):
        require_screening()
        status = request.data.get("status")
        db, app, job, own, member = _application(request, application_id)
        if app["status"] == "withdrawn":
            raise ApiError(409, "invalid_state", "This application was withdrawn.")
        uid = ObjectId(request.user.user_id)
        if status == "withdrawn":
            if not own:
                raise NotFound("Resource not found.")

            def txn(session):
                db.applications.update_one(
                    {"_id": app["_id"]},
                    {
                        "$set": {"status": "withdrawn", "withdrawn_at": utcnow()},
                        "$inc": {
                            "screen_revision": 1
                        },  # a queued screen can no longer become current
                        "$push": {
                            "status_history": {
                                "status": "withdrawn",
                                "by": uid,
                                "role": "candidate",
                                "at": utcnow(),
                            }
                        },
                    },
                    session=session,
                )

            transaction(txn)
        else:
            if not member:
                raise NotFound("Resource not found.")
            if status not in EMPLOYER_STATUSES:
                raise ApiError(
                    400,
                    "validation_error",
                    f"status must be one of {', '.join(EMPLOYER_STATUSES)}.",
                )
            db.applications.update_one(
                {"_id": app["_id"], "status": {"$ne": "withdrawn"}},
                {
                    "$set": {"status": status},
                    "$push": {
                        "status_history": {
                            "status": status,
                            "by": uid,
                            "role": request.user.role,
                            "at": utcnow(),
                        }
                    },
                },
            )
        emit_event("application.status_changed", "application", app["_id"], {"status": status})
        return self.get(request, application_id)


class ApplicationResumeView(APIView):
    """PATCH /api/v1/applications/{id}/resume: the candidate swaps the resume (body {"resume_id":
    ...}) and the application is re-screened. GET: the company downloads the resume, inside the
    access window only."""

    permission_classes = [ScreeningEnabled, IsAuthenticated]

    @extend_schema(
        request=OpenApiTypes.OBJECT,
        responses=OpenApiTypes.OBJECT,
        operation_id="application_resume_swap",
    )
    def patch(self, request, application_id):
        require_screening()
        if request.user.role != "candidate":
            raise ApiError(403, "forbidden", "You do not have permission to do this.")
        db, app, job, own, _ = _application(request, application_id, candidate=True)
        if app["status"] == "withdrawn":
            raise ApiError(409, "invalid_state", "This application was withdrawn.")
        uid = ObjectId(request.user.user_id)
        resume = db.resumes.find_one(
            {"_id": _oid(request.data.get("resume_id")), "user_id": uid, "deleted_at": None}
        )
        if resume is None:
            raise NotFound("Resource not found.")

        def txn(session):
            touch(db, session, resume_id=resume["_id"], field="applications_count")
            cur = db.applications.find_one_and_update(
                {"_id": app["_id"], "status": {"$ne": "withdrawn"}},
                {
                    "$set": {"resume_id": resume["_id"], "screening_status": "pending"},
                    "$inc": {"screen_revision": 1},
                },
                session=session,
                return_document=True,
            )
            task_queue.enqueue(
                db,
                "application.screen",
                f"{cur['_id']}:{cur['screen_revision']}",
                session=session,
                user_id=uid,
                resume_id=resume["_id"],
            )

        transaction(txn)
        return Response({"id": str(app["_id"]), "resume_id": str(resume["_id"])})

    @extend_schema(
        responses={(200, "application/octet-stream"): bytes}, operation_id="application_resume"
    )
    def get(self, request, application_id):
        require_screening()
        db, app, job, _, _ = _application(request, application_id, company=True)
        resume = db.resumes.find_one({"_id": app["resume_id"], "deleted_at": None})
        if resume is None or not access_window_open(db, app, job):
            raise NotFound("Resource not found.")
        fh = get_storage().open(resume["storage"]["key"])
        return FileResponse(
            fh, as_attachment=True, filename=resume["filename"], content_type=resume["content_type"]
        )


class ApplicationExplanationView(APIView):
    """GET /api/v1/applications/{id}/explanation: every requirement, met or not, and how: the resume
    sentence, the Wikipedia passage a term was resolved with, or the quote and ESCO relation an
    inference rests on. The company sees it without resume quotes outside the access window."""

    permission_classes = [ScreeningEnabled, IsAuthenticated]

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="application_explanation")
    def get(self, request, application_id):
        require_screening()
        db, app, job, own, member = _application(request, application_id)
        ev = _evaluation(db, app)
        requirements = (ev or {}).get("requirements", [])
        quotes = own or access_window_open(db, app, job)
        if not quotes:
            requirements = redact(requirements)
        return Response(
            {
                "application_id": str(app["_id"]),
                "job_title": (job or {}).get("title"),
                "screening_status": app.get("screening_status"),
                "scores": ev and ev["scores"],
                "agents_ran": bool(ev and ev.get("agents_ran")),
                "language_flag": ev and ev.get("language_flag"),
                "pipeline_version": ev and ev.get("pipeline_version"),
                "quotes_shown": quotes,
                "requirements": requirements,
            }
        )


class MyApplicationsView(APIView):
    """GET /api/v1/me/applications: the candidate's applications with their coverage."""

    permission_classes = [ScreeningEnabled, IsAuthenticated, IsCandidate]

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="me_applications")
    def get(self, request):
        require_screening()
        db = get_database()
        uid = ObjectId(request.user.user_id)
        apps = list(db.applications.find({"candidate_user_id": uid}).sort("created_at", -1))
        jobs = {j["_id"]: j for j in db.jobs.find({"_id": {"$in": [a["job_id"] for a in apps]}})}
        items = [_summary(db, a, _evaluation(db, a), jobs.get(a["job_id"])) for a in apps]
        return Response({"items": items, "total": len(items)})


class ReviewRequestsView(APIView):
    """POST /api/v1/applications/{id}/review-requests: the candidate asks for a human review (body
    {"message": ...}). GET lists the application's requests for its candidate or company."""

    permission_classes = [ScreeningEnabled, IsAuthenticated]

    @extend_schema(
        request=OpenApiTypes.OBJECT,
        responses=OpenApiTypes.OBJECT,
        operation_id="review_request_create",
    )
    def post(self, request, application_id):
        require_screening()
        db, app, job, own, _ = _application(request, application_id, candidate=True)
        message = (request.data.get("message") or "").strip()
        if not message or len(message) > 2000:
            raise ApiError(400, "validation_error", "Write a message of up to 2,000 characters.")
        doc = {
            "_id": ObjectId(),
            "application_id": app["_id"],
            "message": message,
            "answer": None,
            "answered_by": None,
            "answered_at": None,
            "created_at": utcnow(),
        }
        db.review_requests.insert_one(doc)
        emit_event(
            "review_request.created", "application", app["_id"], {"job_id": str(app["job_id"])}
        )
        return Response(_request_out(doc), status=201)

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="review_requests_list")
    def get(self, request, application_id):
        require_screening()
        db, app, _, _, _ = _application(request, application_id)
        rows = db.review_requests.find({"application_id": app["_id"]}).sort("created_at", 1)
        return Response({"items": [_request_out(r) for r in rows]})


def _request_out(r):
    return {
        "id": str(r["_id"]),
        "message": r["message"],
        "answer": r["answer"],
        "created_at": to_iso(r["created_at"]),
        "answered_at": r["answered_at"] and to_iso(r["answered_at"]),
    }


class ReviewRequestAnswerView(APIView):
    """PATCH /api/v1/applications/{id}/review-requests/{rid}: the job's company answers (body
    {"answer": ...})."""

    permission_classes = [ScreeningEnabled, IsAuthenticated]

    @extend_schema(
        request=OpenApiTypes.OBJECT,
        responses=OpenApiTypes.OBJECT,
        operation_id="review_request_answer",
    )
    def patch(self, request, application_id, request_id):
        require_screening()
        db, app, _, _, _ = _application(request, application_id, company=True)
        answer = (request.data.get("answer") or "").strip()
        if not answer or len(answer) > 4000:
            raise ApiError(400, "validation_error", "Write an answer of up to 4,000 characters.")
        r = db.review_requests.find_one_and_update(
            {"_id": _oid(request_id), "application_id": app["_id"], "answered_at": None},
            {
                "$set": {
                    "answer": answer,
                    "answered_by": ObjectId(request.user.user_id),
                    "answered_at": utcnow(),
                }
            },
            return_document=True,
        )
        if r is None:
            raise NotFound("Resource not found.")
        emit_event("review_request.answered", "application", app["_id"], {})
        return Response(_request_out(r))


job_applications = JobApplicationsView.as_view()
application_detail = ApplicationDetailView.as_view()
application_resume = ApplicationResumeView.as_view()
application_explanation = ApplicationExplanationView.as_view()
my_applications = MyApplicationsView.as_view()
review_requests = ReviewRequestsView.as_view()
review_request_answer = ReviewRequestAnswerView.as_view()
