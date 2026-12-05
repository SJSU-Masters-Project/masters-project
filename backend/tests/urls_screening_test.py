"""Test-only URLconf mounting Screening v1 routes without modifying shared api/urls.py."""

from api.views import screening_runs as screening_views
from django.urls import include, path

urlpatterns = [
    path("api/v1/me/screening-runs", screening_views.screening_runs, name="screening-runs"),
    path(
        "api/v1/me/screening-runs/<str:run_id>",
        screening_views.screening_run_detail,
        name="screening-run-detail",
    ),
    path(
        "api/v1/me/screening-capabilities",
        screening_views.screening_capabilities,
        name="screening-capabilities",
    ),
    path("api/", include("api.urls")),
]
