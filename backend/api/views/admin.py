"""Admin endpoints of the screening component: dead tasks and their requeue, pipeline versions and
the activation request, and legal holds. Admins only (403 for other roles); every endpoint returns
404 while SCREENING_ENABLED is off."""

from bson import ObjectId
from drf_spectacular.types import OpenApiTypes
from drf_spectacular.utils import extend_schema
from rest_framework.exceptions import NotFound
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from api.errors import ApiError
from api.mongo import get_database
from api.permissions import IsAdmin
from api.screening import ScreeningEnabled, require_screening, transaction
from api.timeutils import to_iso, utcnow

REPORTS = ("gate", "retrieval", "stability")


def _oid(value):
    if not ObjectId.is_valid(str(value)):
        raise NotFound("Resource not found.")
    return ObjectId(str(value))


def _task_out(t):
    return {
        "id": str(t["_id"]),
        "kind": t["kind"],
        "key": t["key"],
        "status": t["status"],
        "attempts": t.get("attempts"),
        "pipeline_version": t.get("pipeline_version"),
        "last_error": t.get("last_error"),
        "updated_at": t.get("updated_at") and to_iso(t["updated_at"]),
    }


class AdminTasksView(APIView):
    """GET /api/v1/admin/tasks?status=dead: tasks in a status (dead by default)."""

    permission_classes = [ScreeningEnabled, IsAuthenticated, IsAdmin]

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="admin_tasks")
    def get(self, request):
        require_screening()
        status = request.query_params.get("status", "dead")
        rows = get_database().tasks.find({"status": status}).sort("updated_at", -1).limit(200)
        return Response({"items": [_task_out(t) for t in rows]})


class AdminTaskRequeueView(APIView):
    """POST /api/v1/admin/tasks/{id}/requeue: a dead task goes back to the queue with its counters
    cleared."""

    permission_classes = [ScreeningEnabled, IsAuthenticated, IsAdmin]

    @extend_schema(request=None, responses=OpenApiTypes.OBJECT, operation_id="admin_task_requeue")
    def post(self, request, task_id):
        require_screening()
        db = get_database()
        t = db.tasks.find_one_and_update(
            {"_id": _oid(task_id), "status": "dead"},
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
            return_document=True,
        )
        if t is None:
            raise ApiError(409, "invalid_state", "Only a dead task can be requeued.")
        return Response(_task_out(t))


def report_problems(version):
    """Why a version may not be activated: an agents-on version needs passing gate, retrieval and
    stability reports. An agents-off version needs none."""
    if not version.get("agents"):
        return []
    reports = version.get("reports") or {}
    return [name for name in REPORTS if not (reports.get(name) or {}).get("passed")]


def _version_out(v):
    return {
        "version": v["version"],
        "agents": bool(v.get("agents")),
        "active": bool(v.get("active")),
        "activation_requested": bool(v.get("activation_requested")),
        "activated_at": v.get("activated_at") and to_iso(v["activated_at"]),
        "reprocessed_at": v.get("reprocessed_at") and to_iso(v["reprocessed_at"]),
        "retired_at": v.get("retired_at") and to_iso(v["retired_at"]),
        "missing_reports": report_problems(v),
    }


class AdminVersionsView(APIView):
    """GET /api/v1/admin/pipeline-versions: every recorded version."""

    permission_classes = [ScreeningEnabled, IsAuthenticated, IsAdmin]

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="admin_pipeline_versions")
    def get(self, request):
        require_screening()
        rows = get_database().pipeline_versions.find().sort("version", 1)
        return Response({"items": [_version_out(v) for v in rows]})


class AdminVersionActivateView(APIView):
    """POST /api/v1/admin/pipeline-versions/{id}/activate: request a version's activation. The
    worker deployed at that version makes it active at start and re-processes."""

    permission_classes = [ScreeningEnabled, IsAuthenticated, IsAdmin]

    @extend_schema(
        request=None, responses=OpenApiTypes.OBJECT, operation_id="admin_pipeline_version_activate"
    )
    def post(self, request, version_id):
        require_screening()
        db = get_database()
        v = db.pipeline_versions.find_one({"version": version_id})
        if v is None:
            raise NotFound("Resource not found.")
        missing = report_problems(v)
        if missing:
            raise ApiError(
                409,
                "reports_missing",
                "This version has not passed its checks.",
                {"missing": missing},
            )
        if v.get("active"):
            raise ApiError(409, "invalid_state", "This version is already active.")
        db.pipeline_versions.update_many(
            {"activation_requested": True, "version": {"$ne": version_id}},
            {"$set": {"activation_requested": False}},
        )
        db.pipeline_versions.update_one(
            {"version": version_id},
            {
                "$set": {
                    "activation_requested": True,
                    "activation_requested_by": ObjectId(request.user.user_id),
                    "activation_requested_at": utcnow(),
                }
            },
        )
        return Response(_version_out(db.pipeline_versions.find_one({"version": version_id})))


def _hold_out(h):
    return {
        "id": str(h["_id"]),
        "scope": h["scope"],
        "target_id": str(h["target_id"]),
        "reason": h["reason"],
        "placed_at": to_iso(h["placed_at"]),
        "released_at": h.get("released_at") and to_iso(h["released_at"]),
    }


def _hold_user(db, scope, target, session=None):
    if scope == "user":
        return target if db.users.find_one({"_id": target}, {"_id": 1}, session=session) else None
    app = db.applications.find_one({"_id": target}, {"candidate_user_id": 1}, session=session)
    return app and app["candidate_user_id"]


class LegalHoldsView(APIView):
    """GET /api/v1/admin/legal-holds: holds in force. POST places one (body {"scope": "user" |
    "application", "target_id", "reason"}). While a hold covers a user, or an application of a
    resume being purged, the purge deletes nothing."""

    permission_classes = [ScreeningEnabled, IsAuthenticated, IsAdmin]

    @extend_schema(responses=OpenApiTypes.OBJECT, operation_id="admin_legal_holds")
    def get(self, request):
        require_screening()
        rows = get_database().legal_holds.find({"released_at": None}).sort("placed_at", -1)
        return Response({"items": [_hold_out(h) for h in rows]})

    @extend_schema(
        request=OpenApiTypes.OBJECT,
        responses=OpenApiTypes.OBJECT,
        operation_id="admin_legal_hold_place",
    )
    def post(self, request):
        require_screening()
        db = get_database()
        scope, reason = request.data.get("scope"), (request.data.get("reason") or "").strip()
        if scope not in ("user", "application") or not reason:
            raise ApiError(
                400, "validation_error", "scope must be user or application, with a reason."
            )
        target = _oid(request.data.get("target_id"))
        doc = {
            "_id": ObjectId(),
            "scope": scope,
            "target_id": target,
            "reason": reason,
            "placed_by": ObjectId(request.user.user_id),
            "placed_at": utcnow(),
            "released_at": None,
        }

        def txn(session):
            user_id = _hold_user(db, scope, target, session)
            if user_id is None:
                raise NotFound("Resource not found.")
            doc["user_id"] = user_id
            # the user's write counter: a purge deletion transaction running now conflicts and re-
            # reads the holds
            db.users.update_one(
                {"_id": user_id}, {"$inc": {"screening_writes": 1}}, session=session
            )
            db.legal_holds.insert_one(doc, session=session)

        transaction(txn)
        return Response(_hold_out(doc), status=201)


class LegalHoldReleaseView(APIView):
    """DELETE /api/v1/admin/legal-holds/{id}: release a hold; the purge proceeds on its next run."""

    permission_classes = [ScreeningEnabled, IsAuthenticated, IsAdmin]

    @extend_schema(
        request=None, responses=OpenApiTypes.OBJECT, operation_id="admin_legal_hold_release"
    )
    def delete(self, request, hold_id):
        require_screening()
        h = get_database().legal_holds.find_one_and_update(
            {"_id": _oid(hold_id), "released_at": None},
            {"$set": {"released_at": utcnow(), "released_by": ObjectId(request.user.user_id)}},
            return_document=True,
        )
        if h is None:
            raise NotFound("Resource not found.")
        return Response(_hold_out(h))


admin_tasks = AdminTasksView.as_view()
admin_task_requeue = AdminTaskRequeueView.as_view()
admin_versions = AdminVersionsView.as_view()
admin_version_activate = AdminVersionActivateView.as_view()
legal_holds = LegalHoldsView.as_view()
legal_hold_release = LegalHoldReleaseView.as_view()
