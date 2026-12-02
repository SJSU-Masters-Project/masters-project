import pytest
from django.urls import resolve

from api.views import matching


@pytest.mark.parametrize(
    ("path", "view"),
    [
        ("/api/v1/me/matching-runs", matching.MatchingRunsView),
        ("/api/v1/me/matching-runs/000000000000000000000001", matching.MatchingRunDetailView),
        ("/api/v1/me/matches", matching.MeMatchesView),
        ("/api/v1/matches/explanation", matching.MatchExplanationView),
    ],
)
def test_matching_routes_are_registered_in_the_actual_application(path, view):
    assert resolve(path, urlconf="config.urls").func.view_class is view
