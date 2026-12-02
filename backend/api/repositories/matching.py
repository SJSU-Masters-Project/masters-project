"""Matching v1 repository: candidate run requests, status, ranked matches, and explanations.

Read-only with respect to scores and explanations (owned by the isolated worker).
Never loads ML models or runs inference inside HTTP requests.
"""

from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from api.ids import parse_object_id
from api.matching_contract import (
    DEFAULT_MODEL,
    DEFAULT_SCORING_CONFIG,
    SCHEMA_VERSION,
    SourceUnavailable,
    build_candidate_source,
    build_job_source,
    build_public_candidate_source,
    job_pool_revision,
    model_metadata,
    public_candidate_pool_revision,
    validate_explanation_evidence,
)
from api.mongo import get_database
from api.repositories import profiles as profiles_repo
from api.repositories import resumes as resumes_repo
from api.timeutils import utcnow

_SAFE_INPUT_MESSAGES = {
    "profile_missing": "Create a candidate profile before requesting matching.",
    "primary_resume_missing": "Selected primary resume is missing or unavailable.",
    "primary_resume_not_ready": "Selected primary resume text is not ready for matching.",
    "resume_not_selected": "Primary resume is not selected on the profile.",
    "candidate_text_empty": "Add profile details or a processed resume before requesting matching.",
    "job_text_missing": "An open job is missing description text.",
    "job_text_empty": "An open job has empty description text.",
}


def safe_input_message(code: str) -> str:
    return _SAFE_INPUT_MESSAGES.get(code, "Matching input is unavailable.")


def _runs():
    return get_database().score_runs


def _scores():
    return get_database().match_scores


def _explanations():
    return get_database().explanations


def _jobs():
    return get_database().jobs


def _safe_load_resume(candidate_user_id: ObjectId, resume_id: str | None) -> dict | None:
    if not resume_id or not ObjectId.is_valid(str(resume_id)):
        return None
    return resumes_repo.get_owned_active(candidate_user_id, str(resume_id))


def load_candidate_source(candidate_user_id) -> dict:
    """Build the current canonical candidate source snapshot or raise SourceUnavailable."""
    cand_oid = parse_object_id(candidate_user_id)
    profile = profiles_repo.get_by_user(cand_oid)
    resume = None
    if profile is not None:
        career = profile.get("career") or {}
        primary_id = career.get("resumeId")
        if primary_id:
            resume = _safe_load_resume(cand_oid, str(primary_id))
    return build_candidate_source(profile, resume)


def load_open_jobs_state() -> tuple[dict[ObjectId, dict], dict[ObjectId, dict], str]:
    """Load open jobs, per-job source snapshots, and the deterministic pool revision."""
    open_jobs = list(_jobs().find({"status": "open"}))
    pool_rev = job_pool_revision(open_jobs)
    jobs_by_id = {job["_id"]: job for job in open_jobs}
    sources_by_id = {job["_id"]: build_job_source(job) for job in open_jobs}
    return jobs_by_id, sources_by_id, pool_rev


def resolve_model_metadata(run_doc: dict | None) -> dict | None:
    """Return the full model metadata dict for a score_run document."""
    if run_doc is None:
        return None
    stored = run_doc.get("model_metadata")
    required_keys = {"name", "checkpoint", "revision", "score_type"}
    if isinstance(stored, dict) and required_keys <= stored.keys():
        return dict(stored)
    model_key = run_doc.get("model") or DEFAULT_MODEL
    return model_metadata(model_key)


def _check_run_freshness(
    run_doc: dict,
) -> tuple[bool, dict | None, dict[ObjectId, dict], dict[ObjectId, dict]]:
    """Verify a done run's candidate and job-pool revisions match current live state."""
    if run_doc.get("status") != "done" or not run_doc.get("job_pool_revision"):
        return False, None, {}, {}
    # A completion marker is insufficient when a write was lost or later damaged.
    # Check the unfiltered set before filters/pagination can hide a missing row.
    expected_count = run_doc.get("result_count")
    pair_scope = {"run_id": run_doc["_id"], "candidate_user_id": run_doc["candidate_user_id"]}
    if (
        not isinstance(expected_count, int)
        or expected_count < 0
        or _scores().count_documents(pair_scope) != expected_count
    ):
        return False, None, {}, {}
    try:
        cand_source = load_candidate_source(run_doc["candidate_user_id"])
        jobs_by_id, job_sources_by_id, pool_rev = load_open_jobs_state()
    except SourceUnavailable:
        return False, None, {}, {}
    if cand_source["revision"] != run_doc.get("candidate_revision") or pool_rev != run_doc.get(
        "job_pool_revision"
    ):
        return False, None, {}, {}
    return True, cand_source, jobs_by_id, job_sources_by_id


def effective_run_status(run_doc: dict) -> str:
    """Return effective status for display; never persists stale as a queue state."""
    status = run_doc["status"]
    if status != "done":
        return status
    fresh, _, _, _ = _check_run_freshness(run_doc)
    return "done" if fresh else "stale"


def find_active_run(candidate_user_id, model: str) -> dict | None:
    cand_oid = parse_object_id(candidate_user_id)
    return _runs().find_one(
        {
            "candidate_user_id": cand_oid,
            "model": model,
            "status": {"$in": ["requested", "running"]},
        }
    )


def get_owned_run(candidate_user_id, run_id) -> dict | None:
    return _runs().find_one(
        {
            "_id": parse_object_id(run_id),
            "candidate_user_id": parse_object_id(candidate_user_id),
        }
    )


def get_latest_completed_run(candidate_user_id) -> dict | None:
    return _runs().find_one(
        {"candidate_user_id": parse_object_id(candidate_user_id), "status": "done"},
        sort=[("finished_at", -1), ("created_at", -1), ("_id", -1)],
    )


def create_requested_run(
    candidate_user_id, model: str, candidate_revision: str
) -> tuple[dict, bool]:
    """Create a requested score_run, or return the active in-flight run with created=False."""
    existing = find_active_run(candidate_user_id, model)
    if existing is not None:
        return existing, False

    cand_oid = parse_object_id(candidate_user_id)
    now = utcnow()
    doc = {
        "_id": ObjectId(),
        "schema_version": SCHEMA_VERSION,
        "candidate_user_id": cand_oid,
        "requested_by": cand_oid,
        "model": model,
        "model_metadata": model_metadata(model),
        "config": dict(DEFAULT_SCORING_CONFIG),
        "status": "requested",
        "candidate_revision": candidate_revision,
        "job_pool_revision": None,
        "created_at": now,
        "started_at": None,
        "finished_at": None,
        "result_count": 0,
        "error": None,
    }
    try:
        _runs().insert_one(doc)
    except DuplicateKeyError:
        existing = find_active_run(candidate_user_id, model)
        if existing is not None:
            return existing, False
        raise
    return doc, True


def _job_matches_filters(job: dict, filters: dict) -> bool:
    work_mode = filters.get("work_mode")
    if work_mode and job.get("work_mode") != work_mode:
        return False
    employment_type = filters.get("employment_type")
    if employment_type and job.get("employment_type") != employment_type:
        return False
    q = (filters.get("q") or "").strip().lower()
    if q:
        skill_text = " ".join(s.get("name", "") for s in job.get("skills", []))
        haystack = " ".join(
            [
                job.get("title") or "",
                job.get("description") or "",
                job.get("company_name") or "",
                job.get("location") or "",
                skill_text,
            ]
        ).lower()
        if not all(term in haystack for term in q.split()):
            return False
    return True


def list_candidate_matches(
    candidate_user_id,
    *,
    run_id: str | None,
    filters: dict,
    page: dict,
) -> tuple[dict | None, str, list[tuple[dict, dict]], int]:
    """Resolve candidate matches for an explicit run or latest completed run.

    Returns ``(run_doc_or_none, status, paged_pairs, total)`` where each pair is
    ``(job_doc, match_score_doc)``.
    """
    if run_id:
        run_doc = get_owned_run(candidate_user_id, run_id)
        if run_doc is None:
            raise LookupError("run_not_found")
    else:
        run_doc = get_latest_completed_run(candidate_user_id)
        if run_doc is None:
            return None, "not_run", [], 0

    status = run_doc["status"]
    if status in ("requested", "running", "failed"):
        return run_doc, status, [], 0

    fresh, cand_source, jobs_by_id, job_sources_by_id = _check_run_freshness(run_doc)
    if not fresh or cand_source is None:
        return run_doc, "stale", [], 0

    cand_oid = parse_object_id(candidate_user_id)
    score_docs = list(
        _scores()
        .find({"run_id": run_doc["_id"], "candidate_user_id": cand_oid})
        .sort([("rank_for_candidate", 1), ("job_id", 1)])
    )

    filtered_pairs: list[tuple[dict, dict]] = []
    for score_doc in score_docs:
        if score_doc.get("candidate_revision") != cand_source["revision"] or score_doc.get(
            "model"
        ) != run_doc.get("model"):
            return run_doc, "stale", [], 0

        job = jobs_by_id.get(score_doc["job_id"])
        if job is None:
            continue

        job_source = job_sources_by_id[job["_id"]]
        if score_doc.get("job_revision") != job_source["revision"]:
            return run_doc, "stale", [], 0

        if _job_matches_filters(job, filters):
            filtered_pairs.append((job, score_doc))

    total = len(filtered_pairs)
    offset = page["offset"]
    limit = page["limit"]
    return run_doc, "done", filtered_pairs[offset : offset + limit], total


def get_candidate_explanation(
    candidate_user_id,
    *,
    job_id: str,
    run_id: str | None = None,
) -> tuple[dict, str, dict | None]:
    """Load and verify same-run explanation state for (run, candidate, job).

    Returns ``(run_doc, state, explanation_doc_or_none)`` where ``state`` is one of
    ``"ready"`` or ``"pending"``. Raises ``LookupError`` for missing/inaccessible records
    and ``ValueError`` with ``"matching_run_failed"`` / ``"matching_result_stale"`` /
    ``"matching_evidence_invalid"`` for 409 error conditions.
    """
    cand_oid = parse_object_id(candidate_user_id)
    job_oid = parse_object_id(job_id)

    if run_id:
        run_doc = get_owned_run(cand_oid, run_id)
    else:
        run_doc = get_latest_completed_run(cand_oid)
    if run_doc is None:
        raise LookupError("run_not_found")

    status = run_doc["status"]
    if status in ("requested", "running"):
        job_doc = _jobs().find_one({"_id": job_oid, "status": "open"})
        if job_doc is None:
            raise LookupError("job_not_found")
        return run_doc, "pending", None

    if status == "failed":
        raise ValueError("matching_run_failed")

    pair_key = {"run_id": run_doc["_id"], "candidate_user_id": cand_oid, "job_id": job_oid}
    expl_doc = _explanations().find_one(pair_key)
    if expl_doc is None:
        raise LookupError("explanation_not_found")

    fresh, cand_source, jobs_by_id, job_sources_by_id = _check_run_freshness(run_doc)
    if not fresh or cand_source is None:
        raise ValueError("matching_result_stale")

    job_doc = jobs_by_id.get(job_oid)
    if job_doc is None:
        raise ValueError("matching_result_stale")

    job_source = job_sources_by_id[job_oid]
    if (
        expl_doc.get("candidate_revision") != cand_source["revision"]
        or expl_doc.get("job_revision") != job_source["revision"]
        or expl_doc.get("model") != run_doc.get("model")
    ):
        raise ValueError("matching_result_stale")

    score_doc = _scores().find_one(pair_key)
    if score_doc is not None and (
        score_doc.get("candidate_revision") != cand_source["revision"]
        or score_doc.get("job_revision") != job_source["revision"]
        or score_doc.get("model") != run_doc.get("model")
    ):
        raise ValueError("matching_result_stale")

    sources = cand_source["sources"] + [job_source]
    try:
        validate_explanation_evidence(expl_doc, sources)
    except ValueError:
        raise ValueError("matching_evidence_invalid") from None

    return run_doc, "ready", expl_doc


# ---------------------------------------------------------------------------
# Employer job-scoped matching (public profiles & public evidence ONLY)
# ---------------------------------------------------------------------------


def _profiles():
    return get_database().profiles


def find_active_job_run(job_id, model: str) -> dict | None:
    return _runs().find_one(
        {
            "scope": "job",
            "job_id": parse_object_id(job_id),
            "model": model,
            "status": {"$in": ["requested", "running"]},
        }
    )


def get_job_run(job_id, run_id) -> dict | None:
    return _runs().find_one(
        {
            "_id": parse_object_id(run_id),
            "scope": "job",
            "job_id": parse_object_id(job_id),
        }
    )


def get_latest_completed_job_run(job_id) -> dict | None:
    return _runs().find_one(
        {"scope": "job", "job_id": parse_object_id(job_id), "status": "done"},
        sort=[("finished_at", -1), ("_id", -1)],
    )


def create_job_run(
    job_id, requested_by_user_id, *, model: str, job_revision: str
) -> tuple[dict, bool]:
    job_oid = parse_object_id(job_id)
    req_oid = parse_object_id(requested_by_user_id)
    now = utcnow()
    doc = {
        "_id": ObjectId(),
        "schema_version": SCHEMA_VERSION,
        "scope": "job",
        "job_id": job_oid,
        "requested_by": req_oid,
        "model": model,
        "model_metadata": model_metadata(model),
        "config": dict(DEFAULT_SCORING_CONFIG),
        "status": "requested",
        "job_revision": job_revision,
        "candidate_pool_revision": None,
        "created_at": now,
        "started_at": None,
        "finished_at": None,
        "result_count": 0,
        "error": None,
    }
    try:
        _runs().insert_one(doc)
    except DuplicateKeyError:
        existing = find_active_job_run(job_id, model)
        if existing is not None:
            return existing, False
        raise
    return doc, True


def _check_job_run_freshness(
    run_doc: dict,
) -> tuple[bool, dict | None, dict[ObjectId, dict], dict[ObjectId, dict]]:
    job_doc = _jobs().find_one({"_id": run_doc["job_id"], "status": "open"})
    if job_doc is None:
        return False, None, {}, {}
    try:
        job_source = build_job_source(job_doc)
    except SourceUnavailable:
        return False, None, {}, {}
    if job_source["revision"] != run_doc.get("job_revision"):
        return False, None, {}, {}

    raw_profiles = list(_profiles().find({"visibility": "public"}))
    pool_rev = public_candidate_pool_revision(raw_profiles)
    if pool_rev != run_doc.get("candidate_pool_revision"):
        return False, job_source, {}, {}

    profiles_by_uid: dict[ObjectId, dict] = {}
    sources_by_uid: dict[ObjectId, dict] = {}
    for p in raw_profiles:
        try:
            src = build_public_candidate_source(p)
        except SourceUnavailable:
            continue
        profiles_by_uid[p["user_id"]] = p
        sources_by_uid[p["user_id"]] = src

    expected = run_doc.get("result_count")
    if expected != len(profiles_by_uid):
        return False, job_source, {}, {}
    if (
        _scores().count_documents({"run_id": run_doc["_id"], "job_id": run_doc["job_id"]})
        != expected
    ):
        return False, job_source, {}, {}
    return True, job_source, profiles_by_uid, sources_by_uid


def present_job_run_status(run_doc: dict) -> str:
    status = run_doc["status"]
    if status != "done":
        return status
    fresh, _, _, _ = _check_job_run_freshness(run_doc)
    return "done" if fresh else "stale"


def public_candidate_summary(profile: dict) -> dict:
    """Safe public candidate summary for employer match lists (no private fields/resumes)."""
    personal = profile.get("personal") or {}
    career = profile.get("career") or {}
    return {
        "id": str(profile["user_id"]),
        "full_name": personal.get("fullName") or None,
        "headline": career.get("headline") or None,
        "location": personal.get("location") or None,
        "skills": list(career.get("skills") or []),
    }


def list_job_matches(
    job_id,
    *,
    run_id: str | None,
    page: dict,
) -> tuple[dict | None, str, list[tuple[dict, dict]], int]:
    if run_id:
        run_doc = get_job_run(job_id, run_id)
        if run_doc is None:
            raise LookupError("run_not_found")
    else:
        run_doc = get_latest_completed_job_run(job_id)
        if run_doc is None:
            return None, "not_run", [], 0

    status = run_doc["status"]
    if status in ("requested", "running", "failed"):
        return run_doc, status, [], 0

    fresh, job_source, profiles_by_uid, sources_by_uid = _check_job_run_freshness(run_doc)
    if not fresh or job_source is None:
        return run_doc, "stale", [], 0

    job_oid = parse_object_id(job_id)
    score_docs = list(
        _scores()
        .find({"run_id": run_doc["_id"], "job_id": job_oid})
        .sort([("rank_for_job", 1), ("candidate_user_id", 1)])
    )
    pairs: list[tuple[dict, dict]] = []
    for score_doc in score_docs:
        if score_doc.get("job_revision") != job_source["revision"] or score_doc.get(
            "model"
        ) != run_doc.get("model"):
            return run_doc, "stale", [], 0
        profile = profiles_by_uid.get(score_doc["candidate_user_id"])
        if profile is None:
            continue
        cand_src = sources_by_uid[profile["user_id"]]
        if score_doc.get("candidate_revision") != cand_src["revision"]:
            return run_doc, "stale", [], 0
        pairs.append((profile, score_doc))

    total = len(pairs)
    offset = page["offset"]
    limit = page["limit"]
    return run_doc, "done", pairs[offset : offset + limit], total


def get_job_explanation(
    job_id,
    *,
    candidate_id: str,
    run_id: str | None = None,
) -> tuple[dict, str, dict | None]:
    job_oid = parse_object_id(job_id)
    cand_oid = parse_object_id(candidate_id)

    if run_id:
        run_doc = get_job_run(job_oid, run_id)
    else:
        run_doc = get_latest_completed_job_run(job_oid)
    if run_doc is None:
        raise LookupError("run_not_found")

    status = run_doc["status"]
    if status in ("requested", "running"):
        profile = _profiles().find_one({"user_id": cand_oid, "visibility": "public"})
        if profile is None:
            raise LookupError("candidate_not_found")
        return run_doc, "pending", None
    if status == "failed":
        raise ValueError("matching_run_failed")

    fresh, job_source, profiles_by_uid, sources_by_uid = _check_job_run_freshness(run_doc)
    if not fresh or job_source is None:
        raise ValueError("matching_result_stale")
    if cand_oid not in profiles_by_uid:
        raise LookupError("candidate_not_found")
    cand_source = sources_by_uid[cand_oid]

    explanation = _explanations().find_one(
        {"run_id": run_doc["_id"], "candidate_user_id": cand_oid, "job_id": job_oid}
    )
    if explanation is None:
        raise LookupError("explanation_not_found")

    if (
        explanation.get("candidate_revision") != cand_source["revision"]
        or explanation.get("job_revision") != job_source["revision"]
        or explanation.get("model") != run_doc.get("model")
    ):
        raise ValueError("matching_result_stale")

    # Enforce strict public-evidence policy: no resume quotes allowed for employer reads
    for item in explanation.get("evidence") or []:
        if item.get("source_kind") != "profile":
            raise ValueError("matching_evidence_invalid")

    try:
        validate_explanation_evidence(explanation, cand_source["sources"] + [job_source])
    except ValueError:
        raise ValueError("matching_evidence_invalid") from None

    return run_doc, "ready", explanation
