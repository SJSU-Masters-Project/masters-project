from django.conf import settings
from drf_spectacular.utils import OpenApiParameter, extend_schema
from rest_framework.permissions import AllowAny
from rest_framework.response import Response
from rest_framework.views import APIView

from api.pagination import page_response, parse_page_params
from api.repositories import external_jobs as repo
from api.serializers.external_jobs import ExternalJobListOut


class ExternalJobsView(APIView):
    """Open listings from employers' public job boards. Candidates apply on the employer's site."""

    permission_classes = [AllowAny]

    @extend_schema(
        parameters=[
            OpenApiParameter("q", str),
            OpenApiParameter("work_mode", str),
            OpenApiParameter("employment_type", str),
            OpenApiParameter("location", str),
            OpenApiParameter("limit", int),
            OpenApiParameter("offset", int),
        ],
        responses=ExternalJobListOut,
        operation_id="external_jobs_list",
    )
    def get(self, request):
        page = parse_page_params(request.query_params)
        if not settings.EXTERNAL_JOBS_ENABLED:
            return Response(page_response([], 0, page))
        filters = {
            k: request.query_params.get(k)
            for k in ("q", "work_mode", "employment_type", "location")
        }
        docs, total = repo.search(filters, page)
        return Response(page_response([repo.to_api(d) for d in docs], total, page))


external_jobs = ExternalJobsView.as_view()
