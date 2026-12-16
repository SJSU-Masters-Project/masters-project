from django.urls import path, re_path
from drf_spectacular.views import SpectacularAPIView, SpectacularSwaggerView

from api import views
from api.views import admin as admin_views
from api.views import applications as application_views
from api.views import companies as company_views
from api.views import external_jobs as external_job_views
from api.views import health as health_views
from api.views import jobs as job_views
from api.views import matching as matching_views
from api.views import me as me_views
from api.views import profiles as profile_views
from api.views import resumes as resume_views
from api.views import screening as screening_views
from api.views import screening_runs as screening_run_views

urlpatterns = [
    # Health at both the legacy and versioned paths.
    path("health/", health_views.health, name="health"),
    path("v1/health/", health_views.health, name="health-v1"),
    # Identity.
    path("v1/me", me_views.me, name="me"),
    path("v1/me/role", me_views.me_role, name="me-role"),
    # Screening (services/screening); 404 while SCREENING_ENABLED is off.
    path("v1/screening/status", screening_views.screening_status, name="screening-status"),
    path("v1/me/skills/corrections", screening_views.skill_corrections, name="skill-corrections"),
    path("v1/me/skills", screening_views.me_skills, name="me-skills"),
    path("v1/me/profile-suggestion", screening_views.profile_suggestion, name="profile-suggestion"),
    path("v1/me/applications", application_views.my_applications, name="me-applications"),
    path(
        "v1/applications/<str:application_id>/explanation",
        application_views.application_explanation,
        name="application-explanation",
    ),
    path(
        "v1/applications/<str:application_id>/resume",
        application_views.application_resume,
        name="application-resume",
    ),
    path(
        "v1/applications/<str:application_id>/review-requests/<str:request_id>",
        application_views.review_request_answer,
        name="review-request-answer",
    ),
    path(
        "v1/applications/<str:application_id>/review-requests",
        application_views.review_requests,
        name="review-requests",
    ),
    path(
        "v1/applications/<str:application_id>",
        application_views.application_detail,
        name="application-detail",
    ),
    path("v1/admin/tasks", admin_views.admin_tasks, name="admin-tasks"),
    path(
        "v1/admin/tasks/<str:task_id>/requeue",
        admin_views.admin_task_requeue,
        name="admin-task-requeue",
    ),
    path("v1/admin/pipeline-versions", admin_views.admin_versions, name="admin-versions"),
    path(
        "v1/admin/pipeline-versions/<str:version_id>/activate",
        admin_views.admin_version_activate,
        name="admin-version-activate",
    ),
    path("v1/admin/legal-holds", admin_views.legal_holds, name="legal-holds"),
    path(
        "v1/admin/legal-holds/<str:hold_id>",
        admin_views.legal_hold_release,
        name="legal-hold-release",
    ),
    # Companies (spec 02).
    path("v1/companies", company_views.companies, name="companies"),
    path("v1/companies/mine", company_views.company_mine, name="company-mine"),
    path("v1/companies/<str:company_id>", company_views.company_detail, name="company-detail"),
    path("v1/companies/<str:company_id>/jobs", job_views.company_jobs, name="company-jobs"),
    # Jobs (spec 02).
    path("v1/jobs", job_views.jobs, name="jobs"),
    path("v1/jobs/<str:job_id>", job_views.job_detail, name="job-detail"),
    path("v1/jobs/<str:job_id>/publish", job_views.job_publish, name="job-publish"),
    path("v1/jobs/<str:job_id>/close", job_views.job_close, name="job-close"),
    # Listings from employers' public job boards; candidates apply on the employer's site.
    path("v1/external-jobs", external_job_views.external_jobs, name="external-jobs"),
    path(
        "v1/jobs/<str:job_id>/requirements/retry",
        screening_views.job_requirements_retry,
        name="job-requirements-retry",
    ),
    path(
        "v1/jobs/<str:job_id>/requirements",
        screening_views.job_requirements,
        name="job-requirements",
    ),
    path(
        "v1/jobs/<str:job_id>/applications",
        application_views.job_applications,
        name="job-applications",
    ),
    # Profiles (spec 03). Specific routes before the {userId} catch.
    path("v1/profiles/me/shared", profile_views.profile_shared, name="profile-shared"),
    path("v1/profiles/me", profile_views.profile_me, name="profile-me"),
    path("v1/profiles/<str:user_id>", profile_views.profile_public, name="profile-public"),
    # Resumes (spec 03). download before {id}.
    path("v1/resumes", resume_views.resumes, name="resumes"),
    path(
        "v1/resumes/<str:resume_id>/download", resume_views.resume_download, name="resume-download"
    ),
    path("v1/resumes/<str:resume_id>", resume_views.resume_detail, name="resume-detail"),
    # Matching v1 (model work runs in the isolated worker, never in these views).
    path("v1/me/matching-runs", matching_views.matching_runs, name="matching-runs"),
    path(
        "v1/me/matching-runs/<str:run_id>",
        matching_views.matching_run_detail,
        name="matching-run-detail",
    ),
    path("v1/me/matches", matching_views.me_matches, name="me-matches"),
    path(
        "v1/matches/explanation",
        matching_views.match_explanation,
        name="match-explanation",
    ),
    # Employer job-scoped matching (public profiles & public evidence only).
    path(
        "v1/jobs/<str:job_id>/matching-runs",
        matching_views.job_matching_runs,
        name="job-matching-runs",
    ),
    path(
        "v1/jobs/<str:job_id>/matching-runs/<str:run_id>",
        matching_views.job_matching_run_detail,
        name="job-matching-run-detail",
    ),
    path(
        "v1/jobs/<str:job_id>/matches",
        matching_views.job_matches,
        name="job-matches",
    ),
    path(
        "v1/jobs/<str:job_id>/matches/explanation",
        matching_views.job_match_explanation,
        name="job-match-explanation",
    ),
    # Screening v1: model execution stays in the isolated worker.
    path("v1/me/screening-runs", screening_run_views.screening_runs, name="screening-runs"),
    path(
        "v1/me/screening-runs/<str:run_id>",
        screening_run_views.screening_run_detail,
        name="screening-run-detail",
    ),
    path(
        "v1/me/screening-capabilities",
        screening_run_views.screening_capabilities,
        name="screening-capabilities",
    ),
    # OpenAPI schema and docs.
    path("v1/schema/", SpectacularAPIView.as_view(), name="schema"),
    path(
        "v1/docs/",
        SpectacularSwaggerView.as_view(url_name="schema"),
        name="docs",
    ),
    # Catch-all: any other /api/ URL returns the JSON 404 envelope. Keep this last.
    re_path(r"^.*$", views.not_found, name="not-found"),
]
