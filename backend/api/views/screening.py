"""Screening endpoints. Every one returns 404 while SCREENING_ENABLED is off."""

from django.conf import settings
from drf_spectacular.utils import extend_schema
from rest_framework.exceptions import NotFound
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from api.ids import parse_object_id
from api.mongo import get_database
from api.permissions import IsCandidate
from api.serializers.screening import MeSkillsOut, ScreeningStatusOut


def require_screening():
    if not settings.SCREENING_ENABLED:
        raise NotFound("Resource not found.")


class ScreeningStatusView(APIView):
    """GET /api/v1/screening/status: whether screening is on, for the portal to show its pages."""

    @extend_schema(responses=ScreeningStatusOut, operation_id="screening_status")
    def get(self, request):
        require_screening()
        v = get_database().pipeline_versions.find_one({"active": True}, {"version": 1, "agents": 1})
        return Response(
            {"enabled": True, "version": v and v["version"], "agents": bool(v and v["agents"])}
        )


def _primary_resume(db, uid):
    profile = db.profiles.find_one({"user_id": uid}, {"career": 1}) or {}
    rid = (profile.get("career") or {}).get("resumeId")
    if rid:
        doc = db.resumes.find_one({"_id": parse_object_id(rid), "user_id": uid, "deleted_at": None})
        if doc:
            return doc, profile
    doc = db.resumes.find_one({"user_id": uid, "deleted_at": None}, sort=[("created_at", -1)])
    return doc, profile


def _state(resume, extraction):
    if resume is None:
        return "no_resume"
    status = resume.get("text_status")
    if status in ("empty", "failed"):
        return status
    if extraction is None:
        return "pending" if status == "pending" else "processing"
    return "ready"


class MeSkillsView(APIView):
    """GET /api/v1/me/skills: the skills the candidate's primary resume shows, each with the
    sentence it was found in, the terms that matched no ESCO skill, and the declared skills."""

    permission_classes = [IsAuthenticated, IsCandidate]

    @extend_schema(responses=MeSkillsOut, operation_id="me_skills")
    def get(self, request):
        require_screening()
        db = get_database()
        uid = parse_object_id(request.user.user_id)
        resume, profile = _primary_resume(db, uid)
        extraction = None
        if resume is not None and resume.get("current_extraction_id"):
            extraction = db.extracted_skills.find_one({"_id": resume["current_extraction_id"]})
        skills = [
            {
                "label": s["label"],
                "esco_uri": s["esco_uri"],
                "span": s["span"],
                "sentence": s["segment"],
                "source": s["source"],
                "score": s.get("score"),
                "passage_title": (s.get("citation") or {}).get("title"),
                "passage_url": (s.get("citation") or {}).get("url"),
            }
            for s in (extraction or {}).get("skills", [])
        ]
        unlinked = [
            {"span": u["span"], "sentence": u["segment"], "outcome": u.get("outcome")}
            for u in (extraction or {}).get("unlinked_spans", [])
        ]
        return Response(
            {
                "state": _state(resume, extraction),
                "resume": resume
                and {
                    "id": str(resume["_id"]),
                    "filename": resume["filename"],
                    "text_status": resume["text_status"],
                    "text_failure": resume.get("text_failure"),
                    "language_flag": resume.get("language_flag"),
                },
                "resolved": bool(extraction and extraction.get("resolved")),
                "skills": skills,
                "unlinked": unlinked,
                "declared": list((profile.get("career") or {}).get("skills") or []),
            }
        )


screening_status = ScreeningStatusView.as_view()
me_skills = MeSkillsView.as_view()


# Jobs, applications and explanations

from bson import ObjectId  # noqa: E402
from drf_spectacular.types import OpenApiTypes  # noqa: E402

from api import task_queue  # noqa: E402
from api.errors import ApiError  # noqa: E402
from api.permissions import IsEmployerOrAdmin  # noqa: E402
from api.timeutils import to_iso, utcnow  # noqa: E402


def queue_job_requirements(job):
    """Ask the screening worker for the job's requirements (no-op while screening is off)."""
    if settings.SCREENING_ENABLED:
        task_queue.enqueue(
            get_database(), "job.process", str(job["_id"]), company_id=job["company_id"]
        )


def _job_for_member(request, job_id):
    from api.repositories import jobs as jobs_repo
    from api.views.jobs import _is_member_or_admin

    job = jobs_repo.get(job_id)
    if job is None or not _is_member_or_admin(request.user, job):
        raise NotFound("Resource not found.")
    return job


def _requirements_out(db, job):
    proposal = db.requirement_proposals.find_one({"job_id": job["_id"]}, sort=[("updated_at", -1)])
    frozen = db.job_requirements.find_one({"job_id": job["_id"]}, sort=[("version", -1)])
    status = "frozen" if frozen else "proposed" if proposal else "pending"
    return {
        "status": status,
        "proposed": (proposal or {}).get("requirements", []),
        "frozen": frozen
        and {
            "version": frozen["version"],
            "requirements": frozen["requirements"],
            "frozen_at": to_iso(frozen["frozen_at"]),
        },
    }


class JobRequirementsView(APIView):
    """GET /api/v1/jobs/{id}/requirements: the requirements read from the posting, proposed and
    frozen."""

    permission_classes = [IsAuthenticated, IsEmployerOrAdmin]

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="job_requirements")
    def get(self, request, job_id):
        require_screening()
        job = _job_for_member(request, job_id)
        return Response(_requirements_out(get_database(), job))


class JobRequirementsFreezeView(APIView):
    """POST /api/v1/jobs/{id}/requirements/freeze: freeze the proposal, without any requirement
    the employer removed (body: {"exclude": [esco_uri, ...]}), and re-screen every application to
    the job."""

    permission_classes = [IsAuthenticated, IsEmployerOrAdmin]

    @extend_schema(
        request=OpenApiTypes.OBJECT,
        responses=OpenApiTypes.OBJECT,
        operation_id="job_requirements_freeze",
    )
    def post(self, request, job_id):
        require_screening()
        db = get_database()
        job = _job_for_member(request, job_id)
        proposal = db.requirement_proposals.find_one(
            {"job_id": job["_id"]}, sort=[("updated_at", -1)]
        )
        if proposal is None:
            raise ApiError(409, "requirements_not_ready", "The requirements are still being read.")
        exclude = set(request.data.get("exclude") or [])
        last = db.job_requirements.find_one({"job_id": job["_id"]}, sort=[("version", -1)])
        version = (last["version"] if last else 0) + 1

        def txn(session):
            db.job_requirements.insert_one(
                {
                    "job_id": job["_id"],
                    "version": version,
                    "requirements": [
                        r for r in proposal["requirements"] if r["esco_uri"] not in exclude
                    ],
                    "recorded_job": proposal.get("recorded_job"),
                    "frozen_by": ObjectId(request.user.user_id),
                    "frozen_at": utcnow(),
                },
                session=session,
            )
            db.jobs.update_one(
                {"_id": job["_id"]}, {"$set": {"requirements_version": version}}, session=session
            )
            for app in db.applications.find(
                {"job_id": job["_id"], "status": {"$ne": "withdrawn"}}, session=session
            ):
                rev = app["screen_revision"] + 1
                db.applications.update_one(
                    {"_id": app["_id"]},
                    {"$set": {"screen_revision": rev, "requirements_version": version}},
                    session=session,
                )
                task_queue.enqueue(
                    db,
                    "application.screen",
                    f"{app['_id']}:{rev}",
                    session=session,
                    user_id=app["candidate_user_id"],
                    resume_id=app["resume_id"],
                )

        with db.client.start_session() as s:
            s.with_transaction(txn)
        return Response(_requirements_out(db, job))


def _display_name(db, uid, fallback):
    profile = db.profiles.find_one({"user_id": uid}, {"personal": 1}) or {}
    return (profile.get("personal") or {}).get("fullName") or fallback


class JobApplicationsView(APIView):
    """POST: a candidate applies with their primary resume. GET: the employer's applicants,
    ordered by requirement coverage, then application time."""

    def get_permissions(self):
        if self.request.method == "POST":
            return [IsAuthenticated(), IsCandidate()]
        return [IsAuthenticated(), IsEmployerOrAdmin()]

    @extend_schema(request=None, responses=OpenApiTypes.OBJECT, operation_id="job_apply")
    def post(self, request, job_id):
        require_screening()
        db = get_database()
        uid = ObjectId(request.user.user_id)
        job = db.jobs.find_one({"_id": ObjectId(job_id), "status": "open"})
        if job is None:
            raise NotFound("Resource not found.")
        resume, _ = _primary_resume(db, uid)
        if resume is None:
            raise ApiError(409, "resume_required", "Upload a resume before applying.")
        if db.applications.find_one({"job_id": job["_id"], "candidate_user_id": uid}):
            raise ApiError(409, "already_applied", "You already applied to this job.")
        app = {
            "_id": ObjectId(),
            "job_id": job["_id"],
            "candidate_user_id": uid,
            "resume_id": resume["_id"],
            "screen_revision": 1,
            "requirements_version": job.get("requirements_version", 0),
            "status": "new",
            "screening_status": "pending",
            "created_at": utcnow(),
        }

        def txn(session):
            db.applications.insert_one(app, session=session)
            task_queue.enqueue(
                db,
                "application.screen",
                f"{app['_id']}:1",
                session=session,
                user_id=uid,
                resume_id=resume["_id"],
            )

        with db.client.start_session() as s:
            s.with_transaction(txn)
        return Response({"id": str(app["_id"]), "screening_status": "pending"}, status=201)

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="job_applicants")
    def get(self, request, job_id):
        require_screening()
        db = get_database()
        job = _job_for_member(request, job_id)
        apps = list(db.applications.find({"job_id": job["_id"]}))
        evals = {
            e["_id"]: e
            for e in db.match_evaluations.find(
                {"_id": {"$in": [a.get("current_evaluation_id") for a in apps]}}
            )
        }
        users = {
            u["_id"]: u
            for u in db.users.find({"_id": {"$in": [a["candidate_user_id"] for a in apps]}})
        }
        items = []
        for a in apps:
            ev = evals.get(a.get("current_evaluation_id"))
            routes = {}
            for r in (ev or {}).get("requirements", []):
                routes[r["route"]] = routes.get(r["route"], 0) + 1
            email = users.get(a["candidate_user_id"], {}).get("email", "")
            items.append(
                {
                    "id": str(a["_id"]),
                    "name": _display_name(db, a["candidate_user_id"], email),
                    "email": email,
                    "applied_at": to_iso(a["created_at"]),
                    "status": a["status"],
                    "screening_status": a.get("screening_status"),
                    "scores": ev and ev["scores"],
                    "routes": routes,
                    "requirements": len((ev or {}).get("requirements", [])),
                }
            )
        items.sort(key=lambda i: (-(i["scores"] or {}).get("final", -1), i["applied_at"]))
        return Response({"items": items, "total": len(items)})


class ApplicationExplanationView(APIView):
    """GET /api/v1/applications/{id}/explanation: every requirement, met or not, and how it was
    met."""

    permission_classes = [IsAuthenticated]

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="application_explanation")
    def get(self, request, application_id):
        require_screening()
        db = get_database()
        app = db.applications.find_one({"_id": ObjectId(application_id)})
        if app is None:
            raise NotFound("Resource not found.")
        if str(app["candidate_user_id"]) != request.user.user_id:
            _job_for_member(request, str(app["job_id"]))
        ev = db.match_evaluations.find_one({"_id": app.get("current_evaluation_id")})
        job = db.jobs.find_one({"_id": app["job_id"]}, {"title": 1})
        return Response(
            {
                "application_id": application_id,
                "job_title": job and job.get("title"),
                "screening_status": app.get("screening_status"),
                "scores": ev and ev["scores"],
                "agents_ran": ev and ev.get("agents_ran"),
                "requirements": (ev or {}).get("requirements", []),
            }
        )


class MyApplicationsView(APIView):
    """GET /api/v1/me/applications: the candidate's applications with their coverage."""

    permission_classes = [IsAuthenticated, IsCandidate]

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="me_applications")
    def get(self, request):
        require_screening()
        db = get_database()
        uid = ObjectId(request.user.user_id)
        apps = list(db.applications.find({"candidate_user_id": uid}).sort("created_at", -1))
        jobs = {j["_id"]: j for j in db.jobs.find({"_id": {"$in": [a["job_id"] for a in apps]}})}
        evals = {
            e["_id"]: e
            for e in db.match_evaluations.find(
                {"_id": {"$in": [a.get("current_evaluation_id") for a in apps]}}
            )
        }
        items = [
            {
                "id": str(a["_id"]),
                "job_id": str(a["job_id"]),
                "job_title": jobs.get(a["job_id"], {}).get("title"),
                "applied_at": to_iso(a["created_at"]),
                "status": a["status"],
                "screening_status": a.get("screening_status"),
                "scores": (evals.get(a.get("current_evaluation_id")) or {}).get("scores"),
            }
            for a in apps
        ]
        return Response({"items": items, "total": len(items)})


job_requirements = JobRequirementsView.as_view()
job_requirements_freeze = JobRequirementsFreezeView.as_view()
job_applications = JobApplicationsView.as_view()
application_explanation = ApplicationExplanationView.as_view()
my_applications = MyApplicationsView.as_view()
