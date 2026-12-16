"""Index definitions for every collection.

Created idempotently by ``python manage.py ensure_indexes``.
"""

from pymongo import IndexModel

_TTL_30_DAYS = 30 * 24 * 3600

INDEXES = {
    # Spec 01
    "users": [
        IndexModel([("email", 1)], unique=True, name="email_unique"),
        IndexModel(
            [("auth.provider", 1), ("auth.subject", 1)],
            unique=True,
            name="auth_identity",
        ),
    ],
    "events": [
        IndexModel([("created_at", 1)], expireAfterSeconds=_TTL_30_DAYS, name="ttl_30d"),
        IndexModel([("type", 1), ("_id", 1)], name="type_id"),
    ],
    # Spec 02
    "companies": [
        IndexModel([("member_ids", 1)], name="members"),
    ],
    "jobs": [
        IndexModel([("status", 1), ("published_at", -1)], name="status_published"),
        IndexModel([("company_id", 1), ("status", 1)], name="company_status"),
        IndexModel([("skills.name_lower", 1)], name="skill"),
        IndexModel(
            [("title", "text"), ("skills.name", "text"), ("description", "text")],
            weights={"title": 5, "skills.name": 3, "description": 1},
            name="job_text",
        ),
    ],
    # Listings from employers' public job boards (api/external_jobs.py).
    "external_jobs": [
        IndexModel(
            [("source", 1), ("board", 1), ("source_id", 1)], unique=True, name="source_board_id"
        ),
        IndexModel([("status", 1), ("posted_at", -1)], name="status_posted"),
        IndexModel([("status", 1), ("last_seen_at", 1)], name="status_last_seen"),
        IndexModel(
            [("title", "text"), ("company_name", "text")],
            weights={"title": 3, "company_name": 2},
            name="external_job_text",
        ),
        # Closed listings are deleted 30 days after closing; open ones (closed_at null) stay.
        IndexModel([("closed_at", 1)], expireAfterSeconds=_TTL_30_DAYS, name="ttl_closed_30d"),
    ],
    # Spec 03
    "profiles": [
        IndexModel([("user_id", 1)], unique=True, name="user_unique"),
    ],
    "resumes": [
        IndexModel(
            [("user_id", 1), ("deleted_at", 1), ("created_at", -1)],
            name="user_active",
        ),
        IndexModel([("user_id", 1), ("sha256", 1)], name="user_sha"),
    ],
    # Matching v1: candidate-scoped and employer job-scoped queues and result sets.
    "score_runs": [
        IndexModel(
            [("candidate_user_id", 1), ("model", 1)],
            unique=True,
            partialFilterExpression={
                "candidate_user_id": {"$exists": True},
                "status": {"$in": ["requested", "running"]},
            },
            name="matching_active_candidate_model",
        ),
        IndexModel(
            [("job_id", 1), ("model", 1)],
            unique=True,
            partialFilterExpression={
                "scope": "job",
                "status": {"$in": ["requested", "running"]},
            },
            name="matching_active_job_model",
        ),
        IndexModel(
            [("candidate_user_id", 1), ("status", 1), ("finished_at", -1)],
            name="matching_latest_candidate",
        ),
        IndexModel(
            [("job_id", 1), ("scope", 1), ("status", 1), ("finished_at", -1)],
            name="matching_latest_job",
        ),
        IndexModel([("status", 1), ("created_at", 1), ("_id", 1)], name="matching_queue"),
    ],
    "match_scores": [
        IndexModel(
            [("run_id", 1), ("candidate_user_id", 1), ("job_id", 1)],
            unique=True,
            name="matching_pair_unique",
        ),
        IndexModel(
            [("run_id", 1), ("candidate_user_id", 1), ("rank_for_candidate", 1), ("job_id", 1)],
            name="matching_candidate_rank",
        ),
    ],
    "explanations": [
        IndexModel(
            [("run_id", 1), ("candidate_user_id", 1), ("job_id", 1)],
            unique=True,
            name="matching_explanation_unique",
        ),
    ],
    "screening_runs": [
        IndexModel(
            [("candidate_user_id", 1), ("job_id", 1)],
            unique=True,
            partialFilterExpression={"status": {"$in": ["requested", "running"]}},
            name="screening_active_candidate_job",
        ),
        IndexModel(
            [("candidate_user_id", 1), ("job_id", 1), ("created_at", -1)],
            name="screening_candidate_history",
        ),
        IndexModel(
            [("schema_version", 1), ("status", 1), ("created_at", 1), ("_id", 1)],
            name="screening_queue",
        ),
        IndexModel([("status", 1), ("lease_until", 1)], name="screening_expired_lease"),
    ],
    # Screening service queue (services/screening); the worker creates the same indexes.
    "tasks": [
        IndexModel([("kind", 1), ("key", 1)], unique=True, name="kind_1_key_1"),
        IndexModel(
            [
                ("kind", 1),
                ("status", 1),
                ("pipeline_version", 1),
                ("priority", 1),
                ("run_after", 1),
            ],
            name="kind_1_status_1_pipeline_version_1_priority_1_run_after_1",
        ),
        IndexModel([("user_id", 1), ("status", 1)], name="user_id_1_status_1"),
        IndexModel([("resume_id", 1), ("status", 1)], name="resume_id_1_status_1"),
        IndexModel(
            [("updated_at", 1)],
            expireAfterSeconds=_TTL_30_DAYS,
            partialFilterExpression={"status": {"$in": ["done", "cancelled"]}},
            name="updated_at_1",
        ),
    ],
    "pipeline_versions": [IndexModel([("version", 1)], unique=True, name="version_1")],
    # Screening collections written by the API (the worker creates its own).
    "applications": [
        IndexModel([("job_id", 1), ("candidate_user_id", 1)], unique=True, name="job_candidate"),
        IndexModel([("candidate_user_id", 1), ("created_at", -1)], name="candidate_recent"),
        IndexModel([("resume_id", 1)], name="resume"),
    ],
    "job_requirements": [
        IndexModel([("job_id", 1), ("version", 1)], unique=True, name="job_version")
    ],
    "requirement_proposals": [
        IndexModel(
            [("job_id", 1), ("revision", 1), ("pipeline_version", 1)],
            unique=True,
            name="job_revision",
        )
    ],
    "extracted_skills": [
        IndexModel(
            [("entity_id", 1), ("backend", 1), ("pipeline_version", 1)], unique=True, name="entity"
        )
    ],
    "match_evaluations": [
        IndexModel(
            [("application_id", 1), ("screen_revision", 1), ("pipeline_version", 1)],
            unique=True,
            name="application_revision",
        )
    ],
    "skill_corrections": [
        IndexModel([("user_id", 1), ("esco_uri", 1)], unique=True, name="user_skill")
    ],
    "profile_suggestions": [
        IndexModel([("resume_id", 1), ("pipeline_version", 1)], unique=True, name="resume_version")
    ],
    "review_requests": [IndexModel([("application_id", 1), ("created_at", 1)], name="application")],
    "legal_holds": [IndexModel([("user_id", 1), ("released_at", 1)], name="user_open")],
    "deleted_subjects": [
        IndexModel([("provider", 1), ("subject", 1)], unique=True, name="subject"),
        IndexModel([("deleted_at", 1)], expireAfterSeconds=24 * 3600, name="ttl_1d"),
    ],
}
