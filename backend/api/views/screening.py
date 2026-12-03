"""Screening endpoints for candidates and employers: status, skills with evidence, skill
corrections, the profile suggestion, and a job's requirements. Every one returns 404 while
SCREENING_ENABLED is off."""

from bson import ObjectId
from drf_spectacular.types import OpenApiTypes
from drf_spectacular.utils import extend_schema
from rest_framework.exceptions import NotFound
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from api import task_queue
from api.errors import ApiError
from api.ids import parse_object_id
from api.mongo import get_database
from api.permissions import IsCandidate, IsEmployerOrAdmin
from api.screening import ScreeningEnabled, require_screening, transaction
from api.serializers.screening import MeSkillsOut, ScreeningStatusOut
from api.timeutils import to_iso, utcnow


class ScreeningStatusView(APIView):
    """GET /api/v1/screening/status: whether screening is on, for the portal to show its pages."""

    @extend_schema(responses=ScreeningStatusOut, operation_id="screening_status")
    def get(self, request):
        require_screening()
        v = get_database().pipeline_versions.find_one(
            {"active": True}, {"version": 1, "agents": 1, "reports": 1}
        )
        gate = ((v or {}).get("reports") or {}).get("gate") or {}
        return Response(
            {
                "enabled": True,
                "version": v and v["version"],
                "agents": bool(v and v["agents"]),
                "qualified": bool(gate.get("passed")),
            }
        )


def primary_resume(db, uid):
    profile = db.profiles.find_one({"user_id": uid}, {"career": 1}) or {}
    rid = (profile.get("career") or {}).get("resumeId")
    if rid and ObjectId.is_valid(str(rid)):
        doc = db.resumes.find_one({"_id": ObjectId(str(rid)), "user_id": uid, "deleted_at": None})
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


def _hidden(db, uid):
    return {
        c["esco_uri"]
        for c in db.skill_corrections.find({"user_id": uid, "action": "hide"}, {"esco_uri": 1})
    }


class MeSkillsView(APIView):
    """GET /api/v1/me/skills: the skills the candidate's primary resume shows, each with the
    sentence it was found in, the terms that matched no ESCO skill, and the declared skills."""

    permission_classes = [ScreeningEnabled, IsAuthenticated, IsCandidate]

    @extend_schema(responses=MeSkillsOut, operation_id="me_skills")
    def get(self, request):
        require_screening()
        db = get_database()
        uid = parse_object_id(request.user.user_id)
        resume, profile = primary_resume(db, uid)
        extraction = None
        if resume is not None and resume.get("current_extraction_id"):
            extraction = db.extracted_skills.find_one({"_id": resume["current_extraction_id"]})
        hidden = _hidden(db, uid)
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
                "passage_licence": (s.get("citation") or {}).get("licence"),
                "hidden": s["esco_uri"] in hidden,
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
                    "filename": resume.get("filename"),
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


def rescreen_candidate(db, uid, session):
    """Re-screen the candidate's open applications (not withdrawn or resume_removed) after a
    correction."""
    apps = db.applications.find(
        {
            "candidate_user_id": uid,
            "status": {"$ne": "withdrawn"},
            "screening_status": {"$ne": "resume_removed"},
        },
        session=session,
    )
    for app in apps:
        job = db.jobs.find_one({"_id": app["job_id"]}, {"status": 1}, session=session)
        if not job or job["status"] != "open":
            continue
        rev = app["screen_revision"] + 1
        db.applications.update_one(
            {"_id": app["_id"]}, {"$set": {"screen_revision": rev}}, session=session
        )
        task_queue.enqueue(
            db,
            "application.screen",
            f"{app['_id']}:{rev}",
            session=session,
            user_id=uid,
            resume_id=app["resume_id"],
        )


class SkillCorrectionsView(APIView):
    """POST /api/v1/me/skills/corrections hides a skill; DELETE restores it (body {"esco_uri":
    ...}). A hidden skill is neither evidence nor a held skill for inferences; open applications are
    re-screened."""

    permission_classes = [ScreeningEnabled, IsAuthenticated, IsCandidate]

    def _uri(self, request):
        uri = request.data.get("esco_uri")
        if not isinstance(uri, str) or not uri.startswith("http://data.europa.eu/esco/skill/"):
            raise ApiError(400, "validation_error", "esco_uri must be an ESCO skill URI.")
        return uri

    def _apply(self, request, hide):
        require_screening()
        db = get_database()
        uid = parse_object_id(request.user.user_id)
        uri = self._uri(request)

        def txn(session):
            if hide:
                db.skill_corrections.update_one(
                    {"user_id": uid, "esco_uri": uri},
                    {"$set": {"action": "hide", "at": utcnow()}},
                    upsert=True,
                    session=session,
                )
            else:
                db.skill_corrections.delete_one({"user_id": uid, "esco_uri": uri}, session=session)
            db.users.update_one({"_id": uid}, {"$inc": {"screening_writes": 1}}, session=session)
            rescreen_candidate(db, uid, session)

        transaction(txn)
        return Response({"esco_uri": uri, "hidden": hide})

    @extend_schema(
        request=OpenApiTypes.OBJECT, responses=OpenApiTypes.OBJECT, operation_id="skills_hide"
    )
    def post(self, request):
        return self._apply(request, True)

    @extend_schema(
        request=OpenApiTypes.OBJECT, responses=OpenApiTypes.OBJECT, operation_id="skills_restore"
    )
    def delete(self, request):
        return self._apply(request, False)


class ProfileSuggestionView(APIView):
    """GET /api/v1/me/profile-suggestion: profile fields read from the primary resume, completed for
    the profile contract (record ids, `verified: false`, the account's email). The candidate
    confirms before saving."""

    permission_classes = [ScreeningEnabled, IsAuthenticated, IsCandidate]

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="me_profile_suggestion")
    def get(self, request):
        require_screening()
        db = get_database()
        uid = parse_object_id(request.user.user_id)
        resume, _ = primary_resume(db, uid)
        version = db.pipeline_versions.find_one({"active": True}, {"version": 1})
        doc = (
            resume
            and version
            and db.profile_suggestions.find_one(
                {"resume_id": resume["_id"], "pipeline_version": version["version"]}
            )
        )
        if not doc:
            return Response({"state": "none", "suggestion": None})
        s = doc["suggestion"]
        user = db.users.find_one({"_id": uid}, {"email": 1})
        personal = {k: v for k, v in s["personal"].items() if v}
        personal["email"] = user["email"]
        academic = [
            {**{k: v for k, v in a.items() if v}, "recordId": str(ObjectId()), "verified": False}
            for a in s["academic"]
        ]
        career = {k: v for k, v in s["career"].items() if v}
        return Response(
            {
                "state": "ready",
                "resume_id": str(resume["_id"]),
                "suggestion": {"personal": personal, "academic": academic, "career": career},
            }
        )


# Job requirements


def _job_for_member(request, job_id):
    from api.repositories import jobs as jobs_repo
    from api.views.jobs import _is_member_or_admin

    job = jobs_repo.get(job_id)
    if job is None or not _is_member_or_admin(request.user, job):
        raise NotFound("Resource not found.")
    return job


def queue_job_process(db, job, session=None):
    """Ask the screening worker for the requirement proposal of the job's current revision."""
    task_queue.enqueue(
        db,
        "job.process",
        f"{job['_id']}:{int(job.get('revision') or 0)}",
        session=session,
        company_id=job.get("company_id"),
    )


def _requirements_out(db, job):
    version = db.pipeline_versions.find_one({"active": True}, {"version": 1})
    revision = int(job.get("revision") or 0)
    proposal = version and db.requirement_proposals.find_one(
        {"job_id": job["_id"], "revision": revision, "pipeline_version": version["version"]}
    )
    frozen = db.job_requirements.find_one({"job_id": job["_id"]}, sort=[("version", -1)])
    current = frozen is not None and frozen.get("from_revision") == revision
    if current:
        status = "frozen"
    elif proposal is None:
        status = "pending"
    else:
        status = proposal["status"]  # proposed or failed
    return {
        "status": status,
        "revision": revision,
        "proposed": (proposal or {}).get("requirements", []),
        "needs_match": (proposal or {}).get("needs_match", []),
        "frozen": frozen
        and {
            "version": frozen["version"],
            "from_revision": frozen.get("from_revision"),
            "requirements": frozen["requirements"],
            "frozen_at": to_iso(frozen["frozen_at"]),
        },
    }


def _freeze_body(request, proposal, labels):
    """The employer's reviewed list: kept proposal rows with their weight, plus chosen matches."""
    rows = request.data.get("requirements")
    if not isinstance(rows, list):
        raise ApiError(400, "validation_error", "requirements must be a list.")
    proposed = {r["esco_uri"]: r for r in proposal["requirements"]}
    offered = {c["esco_uri"]: c for m in proposal.get("needs_match", []) for c in m["candidates"]}
    out, seen = [], set()
    for row in rows:
        uri, weight = (row or {}).get("esco_uri"), (row or {}).get("weight")
        if (
            uri in seen
            or weight not in (1, 1.0, 0.5)
            or (uri not in proposed and uri not in offered)
        ):
            raise ApiError(
                400,
                "validation_error",
                "Each requirement must be a proposed or offered skill, once, weight 1 or 0.5.",
            )
        seen.add(uri)
        base = proposed.get(uri) or {
            "esco_uri": uri,
            "label": offered[uri]["label"],
            "source": "employer",
        }
        out.append({**base, "weight": float(weight)})
    if not out:
        raise ApiError(400, "validation_error", "Keep at least one requirement.")
    return out


class JobRequirementsView(APIView):
    """GET /api/v1/jobs/{id}/requirements: the proposal for the job's current revision and the
    frozen version. PUT freezes the employer's reviewed list as a new version and re-screens the
    job's open applications."""

    permission_classes = [ScreeningEnabled, IsAuthenticated, IsEmployerOrAdmin]

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="job_requirements")
    def get(self, request, job_id):
        require_screening()
        job = _job_for_member(request, job_id)
        return Response(_requirements_out(get_database(), job))

    @extend_schema(
        request=OpenApiTypes.OBJECT,
        responses=OpenApiTypes.OBJECT,
        operation_id="job_requirements_freeze",
    )
    def put(self, request, job_id):
        require_screening()
        db = get_database()
        job = _job_for_member(request, job_id)
        if job["status"] == "closed":
            raise ApiError(409, "invalid_state", "Job is closed.", {"status": "closed"})
        revision = int(job.get("revision") or 0)
        version = db.pipeline_versions.find_one({"active": True}, {"version": 1})
        proposal = version and db.requirement_proposals.find_one(
            {"job_id": job["_id"], "revision": revision, "pipeline_version": version["version"]}
        )
        if proposal is None or proposal["status"] != "proposed":
            raise ApiError(409, "requirements_not_ready", "The requirements are still being read.")
        requirements = _freeze_body(request, proposal, None)
        uid = ObjectId(request.user.user_id)

        def txn(session):
            cur = db.jobs.find_one({"_id": job["_id"]}, {"revision": 1}, session=session)
            if int(cur.get("revision") or 0) != revision:
                raise ApiError(409, "job_changed", "The job changed; review the new proposal.")
            last = db.job_requirements.find_one(
                {"job_id": job["_id"]}, sort=[("version", -1)], session=session
            )
            number = (last["version"] if last else 0) + 1
            db.job_requirements.insert_one(
                {
                    "job_id": job["_id"],
                    "version": number,
                    "from_revision": revision,
                    "requirements": requirements,
                    "occupation_uri": proposal.get("occupation_uri"),
                    "frozen_by": uid,
                    "frozen_at": utcnow(),
                },
                session=session,
            )
            db.jobs.update_one(
                {"_id": job["_id"]}, {"$set": {"requirements_version": number}}, session=session
            )
            task_queue.enqueue(
                db,
                "job.requirements_apply",
                f"{job['_id']}:{number}",
                session=session,
                company_id=job["company_id"],
            )

        transaction(txn)
        return Response(_requirements_out(db, db.jobs.find_one({"_id": job["_id"]})))


class JobRequirementsRetryView(APIView):
    """POST /api/v1/jobs/{id}/requirements/retry: ask again after reading them failed."""

    permission_classes = [ScreeningEnabled, IsAuthenticated, IsEmployerOrAdmin]

    @extend_schema(
        request=None, responses=OpenApiTypes.OBJECT, operation_id="job_requirements_retry"
    )
    def post(self, request, job_id):
        require_screening()
        db = get_database()
        job = _job_for_member(request, job_id)
        key = f"{job['_id']}:{int(job.get('revision') or 0)}"
        task = db.tasks.find_one({"kind": "job.process", "key": key})
        if task is None or task["status"] != "dead":
            raise ApiError(409, "invalid_state", "Reading the requirements has not failed.")
        db.tasks.update_one(
            {"_id": task["_id"], "status": "dead"},
            {
                "$set": {
                    "status": "queued",
                    "attempts": 0,
                    "run_after": utcnow(),
                    "outcome": None,
                    "last_error": None,
                    "outage_since": None,
                    "progress": None,
                    "rerun": False,
                    "updated_at": utcnow(),
                }
            },
        )
        return Response(_requirements_out(db, job))


screening_status = ScreeningStatusView.as_view()
me_skills = MeSkillsView.as_view()
skill_corrections = SkillCorrectionsView.as_view()
profile_suggestion = ProfileSuggestionView.as_view()
job_requirements = JobRequirementsView.as_view()
job_requirements_retry = JobRequirementsRetryView.as_view()
