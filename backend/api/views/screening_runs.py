"""Candidate-owned asynchronous screening runs for the CareerMatch page (no inference in HTTP)."""

from drf_spectacular.utils import extend_schema
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from api.errors import ApiError
from api.events import emit_event
from api.ids import parse_object_id
from api.matching_contract import SourceUnavailable, build_job_source
from api.permissions import IsCandidate
from api.repositories import jobs as jobs_repo
from api.repositories import matching as matching_repo
from api.repositories import screening as screening_repo
from api.serializers.screening_runs import (
    ScreeningCapabilitiesOut,
    ScreeningRunCreateIn,
    ScreeningRunCreateOut,
    ScreeningRunDetailOut,
)
from api.timeutils import to_iso


def _parse_run_create_job_id(data) -> str:
    if not isinstance(data, dict):
        raise ApiError(
            400,
            "validation_error",
            "The request data is invalid.",
            {"non_field_errors": ["Request body must be a JSON object."]},
        )
    unknown = sorted(set(data.keys()) - {"job_id"})
    if unknown:
        raise ApiError(
            400,
            "validation_error",
            "The request data is invalid.",
            {k: ["Unknown field."] for k in unknown},
        )
    if "job_id" in data and not isinstance(data["job_id"], str):
        raise ApiError(
            400,
            "validation_error",
            "The request data is invalid.",
            {"job_id": ["Must be a string."]},
        )
    serializer = ScreeningRunCreateIn(data=data)
    serializer.is_valid(raise_exception=True)
    return serializer.validated_data["job_id"]


class ScreeningRunsView(APIView):
    permission_classes = [IsAuthenticated, IsCandidate]

    @extend_schema(
        parameters=[ScreeningRunCreateIn],
        responses={200: ScreeningRunDetailOut, 204: None},
        operation_id="screening_runs_latest_for_job",
    )
    def get(self, request):
        job_id = _parse_run_create_job_id(request.query_params.dict())
        doc = screening_repo.get_latest_owned_job_run(request.user.user_id, job_id)
        return _run_detail(doc) if doc is not None else Response(status=204)

    @extend_schema(
        request=ScreeningRunCreateIn,
        responses={202: ScreeningRunCreateOut},
        operation_id="screening_runs_create",
    )
    def post(self, request):
        job_id_raw = _parse_run_create_job_id(request.data)
        job_oid = parse_object_id(job_id_raw)
        job_doc = jobs_repo.get(job_oid)
        if job_doc is None or job_doc.get("status") != "open":
            raise ApiError(404, "not_found", "Resource not found.")

        candidate_id = request.user.user_id
        active = screening_repo.find_active_run(candidate_id, job_oid)
        if active is not None:
            raise ApiError(
                409,
                "screening_run_in_progress",
                "A screening run is already in progress for this job.",
                {"run_id": str(active["_id"])},
            )

        try:
            job_source = build_job_source(job_doc)
            cand_source = matching_repo.load_candidate_source(candidate_id)
        except SourceUnavailable as exc:
            raise ApiError(
                409,
                "screening_input_unavailable",
                matching_repo.safe_input_message(exc.code),
                {"reason": exc.code},
            ) from None

        doc, created = screening_repo.create_requested_run(
            candidate_id,
            job_oid,
            cand_source["revision"],
            job_source["revision"],
        )
        if not created:
            raise ApiError(
                409,
                "screening_run_in_progress",
                "A screening run is already in progress for this job.",
                {"run_id": str(doc["_id"])},
            )

        emit_event(
            "screening_run.requested",
            "screening_run",
            doc["_id"],
            {"candidate_user_id": candidate_id, "job_id": str(job_oid)},
        )
        return Response(
            {
                "run_id": str(doc["_id"]),
                "status": doc["status"],
                "candidate_id": candidate_id,
                "job_id": str(job_oid),
                "execution_mode": doc["execution_mode"],
            },
            status=202,
        )


class ScreeningRunDetailView(APIView):
    permission_classes = [IsAuthenticated, IsCandidate]

    @extend_schema(responses=ScreeningRunDetailOut, operation_id="screening_runs_retrieve")
    def get(self, request, run_id):
        doc = screening_repo.get_owned_run(request.user.user_id, run_id)
        if doc is None:
            raise ApiError(404, "not_found", "Resource not found.")
        return _run_detail(doc)


def _run_detail(doc):
    try:
        status, result, error = screening_repo.load_validated_run_state(doc)
    except ValueError:
        raise ApiError(
            409,
            "screening_evidence_invalid",
            "Stored screening evidence failed source verification.",
        ) from None

    return Response(
        {
            "run_id": str(doc["_id"]),
            "status": status,
            "candidate_id": str(doc["candidate_user_id"]),
            "job_id": str(doc["job_id"]),
            "execution_mode": doc.get("execution_mode", "live"),
            "candidate_revision": doc["candidate_revision"],
            "job_revision": doc["job_revision"],
            "created_at": to_iso(doc["created_at"]),
            "started_at": to_iso(doc["started_at"]) if doc.get("started_at") else None,
            "finished_at": to_iso(doc["finished_at"]) if doc.get("finished_at") else None,
            "progress": screening_repo.sanitize_public_dict(doc.get("progress")),
            "result": result,
            "error": error,
        }
    )


class ScreeningCapabilitiesView(APIView):
    permission_classes = [IsAuthenticated, IsCandidate]

    @extend_schema(
        responses=ScreeningCapabilitiesOut,
        operation_id="screening_capabilities_retrieve",
    )
    def get(self, request):
        return Response(screening_repo.get_capabilities())


screening_runs = ScreeningRunsView.as_view()
screening_run_detail = ScreeningRunDetailView.as_view()
screening_capabilities = ScreeningCapabilitiesView.as_view()
