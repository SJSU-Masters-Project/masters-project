"""Screening v1 repository: candidate run creation, validated reads, and worker capabilities.

Never imports ML libraries, model weights, LLM clients, or worker packages.
"""

import re
from datetime import UTC, datetime

from bson import ObjectId
from pymongo.errors import DuplicateKeyError

from api.ids import parse_object_id
from api.matching_contract import SourceUnavailable, build_job_source
from api.mongo import get_database
from api.repositories import jobs as jobs_repo
from api.repositories import matching as matching_repo
from api.screening_contract import SCHEMA_VERSION, validate_screening_result
from api.timeutils import to_iso, utcnow

HEARTBEAT_MAX_AGE_SECONDS = 120

_SENSITIVE_KEY_TOKENS = (
    "prompt",
    "raw_text",
    "raw_cv",
    "raw_job",
    "snapshot",
    "secret",
    "api_key",
    "token",
    "password",
    "path",
    "llm_url",
    "base_url",
    "endpoint",
)
_LOCAL_PATH = re.compile(r"(?:^|[\s=(:'\"])(?:/(?:users|home|root|var|private|tmp)/|[cd]:\\)", re.I)
_SOURCE_QUOTE_FIELDS = ("source_kind", "source_id", "text_sha256", "quote", "start", "end")


def _runs():
    return get_database().screening_runs


def _runtime():
    return get_database().screening_runtime


def _is_sensitive_key(key: str) -> bool:
    lower = key.lower()
    return any(tok in lower for tok in _SENSITIVE_KEY_TOKENS)


def _is_sensitive_string(value: str) -> bool:
    stripped = value.strip()
    lower = stripped.lower()
    if _LOCAL_PATH.search(stripped):
        return True
    return lower.startswith(("sk-", "bearer "))


def sanitize_public_value(value):
    """Strip prompts, raw snapshots, secrets, and local paths from public dicts/lists."""
    if isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, datetime):
        return to_iso(value)
    if isinstance(value, dict):
        cleaned = {}
        for k, v in value.items():
            key_str = str(k)
            if _is_sensitive_key(key_str):
                continue
            sanitized = sanitize_public_value(v)
            if sanitized is not None or v is None:
                cleaned[key_str] = sanitized
        return cleaned
    if isinstance(value, list):
        return [sanitize_public_value(item) for item in value]
    if isinstance(value, str) and _is_sensitive_string(value):
        return "[redacted]"
    return value


def sanitize_public_dict(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    return sanitize_public_value(value)


def sanitize_error(err: dict | None) -> dict | None:
    if not isinstance(err, dict):
        return None
    code = str(err.get("code") or "screening_failed")
    message = str(err.get("message") or "Screening run failed.")
    if _is_sensitive_string(message):
        message = "Screening run failed."
    return {"code": code, "message": message}


def _sanitize_result(result: dict) -> dict:
    requirements = [
        {
            "uri": req["uri"],
            "label": req["label"],
            "weight": float(req["weight"]),
            "source_mentions": [
                {key: m[key] for key in _SOURCE_QUOTE_FIELDS}
                for m in (req.get("source_mentions") or [])
            ],
        }
        for req in result["requirements"]
    ]
    evidence = [
        {
            "evidence_id": ev["evidence_id"],
            "origin": ev["origin"],
            "uri": ev.get("uri"),
            "credit": float(ev["credit"]),
            "status": ev["status"],
            "source": (
                {key: ev["source"][key] for key in _SOURCE_QUOTE_FIELDS}
                if ev.get("source") is not None
                else None
            ),
            "relation": ev.get("relation"),
            "supporting_uri": ev.get("supporting_uri"),
            "call_id": ev.get("call_id"),
            "knowledge_citation": sanitize_public_dict(ev.get("knowledge_citation")),
        }
        for ev in result["evidence"]
    ]
    contributions = [
        {
            "requirement_uri": c["requirement_uri"],
            "requirement_weight": float(c["requirement_weight"]),
            "credits": {k: c["credits"][k] for k in ("B", "BU", "BT", "BTU")},
        }
        for c in result["contributions"]
    ]
    limitations = [
        str(item)
        for item in (result.get("limitations") or [])
        if isinstance(item, str) and not _is_sensitive_string(item)
    ]
    return {
        "schema_version": result["schema_version"],
        "execution_mode": result["execution_mode"],
        "method": result["method"],
        "threshold": float(result["threshold"]),
        "omega": float(result["omega"]),
        "configurations": {
            k: {
                "status": result["configurations"][k]["status"],
                "score": result["configurations"][k]["score"],
                "advances": result["configurations"][k]["advances"],
            }
            for k in ("B", "BU", "BT", "BTU")
        },
        "stages": {
            k: {
                "status": result["stages"][k]["status"],
                "reason": sanitize_public_value(result["stages"][k].get("reason")),
            }
            for k in ("B", "U", "T_base", "T_both")
        },
        "requirements": requirements,
        "evidence": evidence,
        "contributions": contributions,
        "provenance": sanitize_public_dict(result.get("provenance")) or {},
        "limitations": limitations,
    }


def find_active_run(candidate_user_id, job_id) -> dict | None:
    return _runs().find_one(
        {
            "candidate_user_id": parse_object_id(candidate_user_id),
            "job_id": parse_object_id(job_id),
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


def get_latest_owned_job_run(candidate_user_id, job_id) -> dict | None:
    return _runs().find_one(
        {
            "schema_version": SCHEMA_VERSION,
            "execution_mode": "live",
            "candidate_user_id": parse_object_id(candidate_user_id),
            "job_id": parse_object_id(job_id),
        },
        sort=[("created_at", -1), ("_id", -1)],
    )


def create_requested_run(
    candidate_user_id,
    job_id,
    candidate_revision: str,
    job_revision: str,
) -> tuple[dict, bool]:
    """Insert a requested screening_run, or return the active in-flight run."""
    existing = find_active_run(candidate_user_id, job_id)
    if existing is not None:
        return existing, False

    cand_oid = parse_object_id(candidate_user_id)
    job_oid = parse_object_id(job_id)
    now = utcnow()
    doc = {
        "_id": ObjectId(),
        "schema_version": SCHEMA_VERSION,
        "candidate_user_id": cand_oid,
        "job_id": job_oid,
        "requested_by": cand_oid,
        "execution_mode": "live",
        "candidate_revision": candidate_revision,
        "job_revision": job_revision,
        "status": "requested",
        "created_at": now,
        "started_at": None,
        "finished_at": None,
        "updated_at": now,
        "progress": None,
        "result": None,
        "error": None,
        "lease_until": None,
        "claim_token": None,
    }
    try:
        _runs().insert_one(doc)
    except DuplicateKeyError:
        existing = find_active_run(cand_oid, job_oid)
        if existing is not None:
            return existing, False
        raise
    return doc, True


def load_validated_run_state(run_doc: dict) -> tuple[str, dict | None, dict | None]:
    """Return ``(effective_status, sanitized_result_or_none, sanitized_error_or_none)``.

    Raises ``ValueError("screening_evidence_invalid")`` when stored live evidence fails
    contract or source-quote verification, or if a non-live execution mode is stored.
    """
    if run_doc.get("execution_mode") != "live":
        raise ValueError("screening_evidence_invalid")

    status = run_doc["status"]
    if status in ("requested", "running"):
        return status, None, None
    if status == "failed":
        return "failed", None, sanitize_error(run_doc.get("error"))
    if status not in ("done", "partial"):
        raise ValueError("screening_evidence_invalid")

    try:
        cand_source = matching_repo.load_candidate_source(run_doc["candidate_user_id"])
        job_doc = jobs_repo.get(run_doc["job_id"])
        if job_doc is None or job_doc.get("status") != "open":
            return "stale", None, None
        job_source = build_job_source(job_doc)
    except SourceUnavailable:
        return "stale", None, None

    if cand_source["revision"] != run_doc.get("candidate_revision") or job_source[
        "revision"
    ] != run_doc.get("job_revision"):
        return "stale", None, None

    raw_result = run_doc.get("result")
    if not isinstance(raw_result, dict):
        raise ValueError("screening_evidence_invalid")

    sources = cand_source["sources"] + [job_source]
    try:
        validate_screening_result(raw_result, sources, allow_frozen=False)
    except ValueError:
        raise ValueError("screening_evidence_invalid") from None

    clean_result = _sanitize_result(raw_result)
    has_unavailable_config = any(
        cfg["status"] == "unavailable" for cfg in clean_result["configurations"].values()
    )
    effective_status = "partial" if has_unavailable_config or status == "partial" else "done"
    return effective_status, clean_result, sanitize_error(run_doc.get("error"))


def _unavailable_stages(reason: str) -> dict:
    return {stage: {"status": "unavailable", "reason": reason} for stage in ("B", "U", "T")}


def get_capabilities(now: datetime | None = None) -> dict:
    """Read safe worker heartbeat from ``screening_runtime/_id='default'``."""
    current = now or utcnow()
    doc = _runtime().find_one({"_id": "default"})
    if doc is None or not isinstance(doc.get("updated_at"), datetime):
        return {
            "schema_version": SCHEMA_VERSION,
            "worker_status": "unavailable",
            "updated_at": None,
            "stages": _unavailable_stages("worker_heartbeat_missing"),
        }

    updated_at = doc["updated_at"]
    if updated_at.tzinfo is None:
        updated_at = updated_at.replace(tzinfo=UTC)
    age_seconds = (current - updated_at).total_seconds()
    if age_seconds > HEARTBEAT_MAX_AGE_SECONDS:
        return {
            "schema_version": SCHEMA_VERSION,
            "worker_status": "unavailable",
            "updated_at": to_iso(updated_at),
            "stages": _unavailable_stages("worker_heartbeat_stale"),
        }

    raw_stages = doc.get("stages") if isinstance(doc.get("stages"), dict) else {}
    stages = {}
    for key in ("B", "U", "T"):
        entry = raw_stages.get(key)
        if isinstance(entry, dict) and isinstance(entry.get("status"), str):
            reason = entry.get("reason")
            safe_reason = (
                None
                if reason is None
                else ("[redacted]" if _is_sensitive_string(str(reason)) else str(reason))
            )
            stages[key] = {"status": entry["status"], "reason": safe_reason}
        else:
            stages[key] = {"status": "unavailable", "reason": "stage_unknown"}

    reported = doc.get("worker_status")
    all_ready = all(stages[k]["status"] in ("ready", "not_needed") for k in ("B", "U", "T"))
    any_ready = any(stages[k]["status"] == "ready" for k in ("B", "U", "T"))
    if reported == "ready" and all_ready:
        worker_status = "ready"
    elif reported in ("ready", "partial") and any_ready:
        worker_status = "partial"
    else:
        worker_status = "unavailable"

    return {
        "schema_version": SCHEMA_VERSION,
        "worker_status": worker_status,
        "updated_at": to_iso(updated_at),
        "stages": stages,
    }
