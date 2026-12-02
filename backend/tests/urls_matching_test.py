"""Test-only URLconf mounting the matching v1 endpoints without modifying shared api/urls.py."""

from django.urls import include, path

from api.views import matching as matching_views

urlpatterns = [
    path("api/v1/me/matching-runs", matching_views.matching_runs, name="matching-runs"),
    path(
        "api/v1/me/matching-runs/<str:run_id>",
        matching_views.matching_run_detail,
        name="matching-run-detail",
    ),
    path("api/v1/me/matches", matching_views.me_matches, name="me-matches"),
    path(
        "api/v1/matches/explanation",
        matching_views.match_explanation,
        name="match-explanation",
    ),
    path("api/", include("api.urls")),
]
