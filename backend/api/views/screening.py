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
                "skills": skills,
                "unlinked": unlinked,
                "declared": list((profile.get("career") or {}).get("skills") or []),
            }
        )


screening_status = ScreeningStatusView.as_view()
me_skills = MeSkillsView.as_view()
