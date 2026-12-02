"""Candidate-facing Matching v1 endpoints (never executes model inference in HTTP)."""

from drf_spectacular.utils import OpenApiParameter, extend_schema
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from api.errors import ApiError
from api.events import emit_event
from api.ids import parse_object_id
from api.matching_contract import (
    DEFAULT_MODEL,
    SourceUnavailable,
    build_job_source,
    model_metadata,
)
from api.pagination import parse_page_params
from api.permissions import IsCandidate, IsEmployer
from api.repositories import companies as companies_repo
from api.repositories import jobs as jobs_repo
from api.repositories import matching as matching_repo
from api.repositories.jobs import to_job_api
from api.serializers.matching import (
    ExplanationQueryIn,
    JobExplanationQueryIn,
    JobMatchingRunCreateOut,
    JobMatchingRunDetailOut,
    JobMatchListOut,
    MatchExplanationOut,
    MatchingRunCreateIn,
    MatchingRunCreateOut,
    MatchingRunDetailOut,
    MatchListOut,
)
from api.timeutils import to_iso


def _parse_run_request_model(data) -> str:
    if data in (None, {}):
        return DEFAULT_MODEL
    if not isinstance(data, dict):
        raise ApiError(
            400,
            "validation_error",
            "The request data is invalid.",
            {"non_field_errors": ["Request body must be a JSON object."]},
        )
    unknown = sorted(set(data.keys()) - {"model"})
    if unknown:
        raise ApiError(
            400,
            "validation_error",
            "The request data is invalid.",
            {k: ["Unknown field."] for k in unknown},
        )
    if "model" not in data:
        return DEFAULT_MODEL
    model = data["model"]
    if not isinstance(model, str):
        raise ApiError(
            400,
            "validation_error",
            "The request data is invalid.",
            {"model": ["Must be a string."]},
        )
    try:
        model_metadata(model)
    except ValueError:
        raise ApiError(
            400,
            "model_unavailable",
            "Requested model is not available.",
            {"model": model},
        ) from None
    return model


def _sanitized_run_error(err: dict | None) -> dict | None:
    if not isinstance(err, dict):
        return None
    return {
        "code": str(err.get("code") or "inference_failed"),
        "message": str(err.get("message") or "Matching run failed."),
    }


def _pending_explanation(run_doc: dict, candidate_id: str, job_id: str) -> dict:
    return {
        "run_id": str(run_doc["_id"]),
        "candidate_id": candidate_id,
        "job_id": job_id,
        "model": matching_repo.resolve_model_metadata(run_doc),
        "explanation_status": "pending",
        "evidence_kind": "document_evidence",
        "attribution_method": "not_computed",
        "matched_skills": [],
        "not_evidenced_skills": [],
        "evidence": [],
        "graph_paths": [],
    }


class MatchingRunsView(APIView):
    permission_classes = [IsAuthenticated, IsCandidate]

    @extend_schema(
        request=MatchingRunCreateIn,
        responses={202: MatchingRunCreateOut},
        operation_id="matching_runs_create",
    )
    def post(self, request):
        model_key = _parse_run_request_model(request.data)
        candidate_id = request.user.user_id

        active = matching_repo.find_active_run(candidate_id, model_key)
        if active is not None:
            raise ApiError(
                409,
                "matching_run_in_progress",
                "A matching run is already in progress for this model.",
                {"run_id": str(active["_id"])},
            )

        try:
            cand_source = matching_repo.load_candidate_source(candidate_id)
        except SourceUnavailable as exc:
            raise ApiError(
                409,
                "matching_input_unavailable",
                matching_repo.safe_input_message(exc.code),
                {"reason": exc.code},
            ) from None

        doc, created = matching_repo.create_requested_run(
            candidate_id, model_key, cand_source["revision"]
        )
        if not created:
            raise ApiError(
                409,
                "matching_run_in_progress",
                "A matching run is already in progress for this model.",
                {"run_id": str(doc["_id"])},
            )

        emit_event(
            "matching_run.requested",
            "score_run",
            doc["_id"],
            {"candidate_user_id": candidate_id, "model": model_key},
        )
        return Response(
            {
                "run_id": str(doc["_id"]),
                "status": doc["status"],
                "model": matching_repo.resolve_model_metadata(doc),
                "candidate_id": candidate_id,
            },
            status=202,
        )


class MatchingRunDetailView(APIView):
    permission_classes = [IsAuthenticated, IsCandidate]

    @extend_schema(responses=MatchingRunDetailOut, operation_id="matching_runs_retrieve")
    def get(self, request, run_id):
        doc = matching_repo.get_owned_run(request.user.user_id, run_id)
        if doc is None:
            raise ApiError(404, "not_found", "Resource not found.")
        return Response(
            {
                "run_id": str(doc["_id"]),
                "status": matching_repo.effective_run_status(doc),
                "model": matching_repo.resolve_model_metadata(doc),
                "candidate_id": str(doc["candidate_user_id"]),
                "created_at": to_iso(doc["created_at"]),
                "started_at": to_iso(doc["started_at"]) if doc.get("started_at") else None,
                "finished_at": to_iso(doc["finished_at"]) if doc.get("finished_at") else None,
                "result_count": int(doc.get("result_count", 0)),
                "error": _sanitized_run_error(doc.get("error")),
            }
        )


class MeMatchesView(APIView):
    permission_classes = [IsAuthenticated, IsCandidate]

    @extend_schema(
        parameters=[
            OpenApiParameter("run_id", str),
            OpenApiParameter("limit", int),
            OpenApiParameter("offset", int),
            OpenApiParameter("q", str),
            OpenApiParameter("employment_type", str),
            OpenApiParameter("work_mode", str),
        ],
        responses=MatchListOut,
        operation_id="me_matches_list",
    )
    def get(self, request):
        page = parse_page_params(request.query_params)
        run_id = request.query_params.get("run_id") or None
        filters = {k: request.query_params.get(k) for k in ("q", "employment_type", "work_mode")}
        try:
            run_doc, status, pairs, total = matching_repo.list_candidate_matches(
                request.user.user_id,
                run_id=run_id,
                filters=filters,
                page=page,
            )
        except LookupError:
            raise ApiError(404, "not_found", "Resource not found.") from None

        items = [
            {
                "job": to_job_api(job_doc),
                "score": float(score_doc["score"]),
                "rank": int(score_doc["rank_for_candidate"]),
                "evidence_status": score_doc["evidence_status"],
            }
            for job_doc, score_doc in pairs
        ]
        return Response(
            {
                "run_id": str(run_doc["_id"]) if run_doc else None,
                "status": status,
                "model": matching_repo.resolve_model_metadata(run_doc),
                "items": items,
                "total": total,
                "limit": page["limit"],
                "offset": page["offset"],
            }
        )


class MatchExplanationView(APIView):
    permission_classes = [IsAuthenticated, IsCandidate]

    @extend_schema(
        parameters=[
            OpenApiParameter("job_id", str, required=True),
            OpenApiParameter("candidate_id", str, required=True),
            OpenApiParameter("run_id", str, required=False),
        ],
        responses=MatchExplanationOut,
        operation_id="matches_explanation_retrieve",
    )
    def get(self, request):
        query = ExplanationQueryIn(data=request.query_params)
        query.is_valid(raise_exception=True)
        params = query.validated_data

        cand_oid = parse_object_id(params["candidate_id"])
        if str(cand_oid) != request.user.user_id:
            raise ApiError(404, "not_found", "Resource not found.")
        job_oid = parse_object_id(params["job_id"])
        run_id = params.get("run_id") or None

        try:
            run_doc, state, expl_doc = matching_repo.get_candidate_explanation(
                request.user.user_id,
                job_id=str(job_oid),
                run_id=run_id,
            )
        except LookupError:
            raise ApiError(404, "not_found", "Resource not found.") from None
        except ValueError as exc:
            code = str(exc)
            if code == "matching_run_failed":
                raise ApiError(409, code, "Matching run failed.") from None
            if code == "matching_result_stale":
                raise ApiError(
                    409,
                    code,
                    "Matching inputs changed since this run completed.",
                ) from None
            if code == "matching_evidence_invalid":
                raise ApiError(
                    409,
                    code,
                    "Stored explanation evidence failed source verification.",
                ) from None
            raise

        if state == "pending" or expl_doc is None:
            return Response(_pending_explanation(run_doc, str(cand_oid), str(job_oid)))

        return Response(
            {
                "run_id": str(run_doc["_id"]),
                "candidate_id": str(cand_oid),
                "job_id": str(job_oid),
                "model": matching_repo.resolve_model_metadata(run_doc),
                "explanation_status": expl_doc["explanation_status"],
                "evidence_kind": expl_doc["evidence_kind"],
                "attribution_method": expl_doc["attribution_method"],
                "matched_skills": list(expl_doc.get("matched_skills") or []),
                "not_evidenced_skills": list(expl_doc.get("not_evidenced_skills") or []),
                "evidence": list(expl_doc.get("evidence") or []),
                "graph_paths": list(expl_doc.get("graph_paths") or []),
            }
        )


def _require_owned_job(request, job_id: str) -> dict:
    """Return the job doc only if the authenticated employer belongs to its company."""
    job_doc = jobs_repo.get(job_id)
    if job_doc is None:
        raise ApiError(404, "not_found", "Resource not found.")
    company = companies_repo.get(job_doc["company_id"])
    user_oid = parse_object_id(request.user.user_id)
    if company is None or user_oid not in (company.get("member_ids") or []):
        raise ApiError(404, "not_found", "Resource not found.")
    return job_doc


class JobMatchingRunsView(APIView):
    permission_classes = [IsAuthenticated, IsEmployer]

    @extend_schema(
        request=MatchingRunCreateIn,
        responses={202: JobMatchingRunCreateOut},
        operation_id="job_matching_runs_create",
    )
    def post(self, request, job_id):
        job_doc = _require_owned_job(request, job_id)
        model_key = _parse_run_request_model(request.data)
        if job_doc.get("status") != "open":
            raise ApiError(
                409,
                "matching_job_not_open",
                "Only open jobs can be matched against public candidates.",
            )

        active = matching_repo.find_active_job_run(job_doc["_id"], model_key)
        if active is not None:
            raise ApiError(
                409,
                "matching_run_in_progress",
                "A matching run is already in progress for this job and model.",
                {"run_id": str(active["_id"])},
            )

        try:
            job_source = build_job_source(job_doc)
        except SourceUnavailable as exc:
            raise ApiError(
                409,
                "matching_input_unavailable",
                matching_repo.safe_input_message(exc.code),
                {"reason": exc.code},
            ) from None

        run_doc, created = matching_repo.create_job_run(
            job_doc["_id"],
            request.user.user_id,
            model=model_key,
            job_revision=job_source["revision"],
        )
        if not created:
            raise ApiError(
                409,
                "matching_run_in_progress",
                "A matching run is already in progress for this job and model.",
                {"run_id": str(run_doc["_id"])},
            )

        emit_event(
            "matching.job_run.requested",
            "score_run",
            run_doc["_id"],
            {"job_id": str(job_doc["_id"]), "model": model_key},
        )
        return Response(
            {
                "run_id": str(run_doc["_id"]),
                "status": run_doc["status"],
                "model": matching_repo.resolve_model_metadata(run_doc),
                "job_id": str(job_doc["_id"]),
            },
            status=202,
        )


class JobMatchingRunDetailView(APIView):
    permission_classes = [IsAuthenticated, IsEmployer]

    @extend_schema(
        responses=JobMatchingRunDetailOut,
        operation_id="job_matching_runs_retrieve",
    )
    def get(self, request, job_id, run_id):
        job_doc = _require_owned_job(request, job_id)
        run_doc = matching_repo.get_job_run(job_doc["_id"], run_id)
        if run_doc is None:
            raise ApiError(404, "not_found", "Resource not found.")
        return Response(
            {
                "run_id": str(run_doc["_id"]),
                "status": matching_repo.present_job_run_status(run_doc),
                "model": matching_repo.resolve_model_metadata(run_doc),
                "job_id": str(job_doc["_id"]),
                "created_at": to_iso(run_doc["created_at"]),
                "started_at": to_iso(run_doc["started_at"]) if run_doc.get("started_at") else None,
                "finished_at": (
                    to_iso(run_doc["finished_at"]) if run_doc.get("finished_at") else None
                ),
                "result_count": int(run_doc.get("result_count") or 0),
                "error": _sanitized_run_error(run_doc.get("error")),
            }
        )


class JobMatchesView(APIView):
    permission_classes = [IsAuthenticated, IsEmployer]

    @extend_schema(
        parameters=[
            OpenApiParameter("run_id", str, required=False),
            OpenApiParameter("limit", int, required=False),
            OpenApiParameter("offset", int, required=False),
        ],
        responses=JobMatchListOut,
        operation_id="job_matches_list",
    )
    def get(self, request, job_id):
        job_doc = _require_owned_job(request, job_id)
        page = parse_page_params(request.query_params)
        run_id_param = (request.query_params.get("run_id") or "").strip() or None
        try:
            run_doc, status, pairs, total = matching_repo.list_job_matches(
                job_doc["_id"], run_id=run_id_param, page=page
            )
        except LookupError:
            raise ApiError(404, "not_found", "Resource not found.") from None

        if run_doc is None:
            return Response(
                {
                    "run_id": None,
                    "status": "not_run",
                    "model": None,
                    "job_id": str(job_doc["_id"]),
                    "items": [],
                    "total": 0,
                    "limit": page["limit"],
                    "offset": page["offset"],
                }
            )

        items = [
            {
                "candidate": matching_repo.public_candidate_summary(profile),
                "score": float(score_doc["score"]),
                "rank": int(score_doc["rank_for_job"]),
                "evidence_status": score_doc["evidence_status"],
            }
            for profile, score_doc in pairs
        ]
        return Response(
            {
                "run_id": str(run_doc["_id"]),
                "status": status,
                "model": matching_repo.resolve_model_metadata(run_doc),
                "job_id": str(job_doc["_id"]),
                "items": items,
                "total": total,
                "limit": page["limit"],
                "offset": page["offset"],
            }
        )


class JobMatchExplanationView(APIView):
    permission_classes = [IsAuthenticated, IsEmployer]

    @extend_schema(
        parameters=[
            OpenApiParameter("candidate_id", str, required=True),
            OpenApiParameter("run_id", str, required=False),
        ],
        responses=MatchExplanationOut,
        operation_id="job_match_explanation_retrieve",
    )
    def get(self, request, job_id):
        job_doc = _require_owned_job(request, job_id)
        query = JobExplanationQueryIn(data=request.query_params)
        if not query.is_valid():
            raise ApiError(400, "validation_error", "The request data is invalid.", query.errors)
        data = query.validated_data
        cand_oid = parse_object_id(data["candidate_id"])
        run_id_param = data.get("run_id") or None

        try:
            run_doc, state, expl_doc = matching_repo.get_job_explanation(
                job_doc["_id"], candidate_id=str(cand_oid), run_id=run_id_param
            )
        except LookupError:
            raise ApiError(404, "not_found", "Resource not found.") from None
        except ValueError as exc:
            code = str(exc)
            if code == "matching_run_failed":
                raise ApiError(409, code, "The requested matching run failed.") from None
            if code == "matching_result_stale":
                raise ApiError(
                    409, code, "Matching inputs changed since this run completed."
                ) from None
            if code == "matching_evidence_invalid":
                raise ApiError(
                    409, code, "Stored explanation evidence failed source verification."
                ) from None
            raise

        if state == "pending" or expl_doc is None:
            return Response(_pending_explanation(run_doc, str(cand_oid), str(job_doc["_id"])))

        return Response(
            {
                "run_id": str(run_doc["_id"]),
                "candidate_id": str(cand_oid),
                "job_id": str(job_doc["_id"]),
                "model": matching_repo.resolve_model_metadata(run_doc),
                "explanation_status": expl_doc["explanation_status"],
                "evidence_kind": expl_doc["evidence_kind"],
                "attribution_method": expl_doc["attribution_method"],
                "matched_skills": list(expl_doc.get("matched_skills") or []),
                "not_evidenced_skills": list(expl_doc.get("not_evidenced_skills") or []),
                "evidence": list(expl_doc.get("evidence") or []),
                "graph_paths": list(expl_doc.get("graph_paths") or []),
            }
        )


matching_runs = MatchingRunsView.as_view()
matching_run_detail = MatchingRunDetailView.as_view()
me_matches = MeMatchesView.as_view()
match_explanation = MatchExplanationView.as_view()
job_matching_runs = JobMatchingRunsView.as_view()
job_matching_run_detail = JobMatchingRunDetailView.as_view()
job_matches = JobMatchesView.as_view()
job_match_explanation = JobMatchExplanationView.as_view()
