"""Matching v1 primitives shared by the API and isolated worker; stdlib only.

Import with backend on PYTHONPATH. Sources are immutable snapshots. Evidence offsets
are Python/Unicode code-point offsets within an individual source's exact text.
"""

import hashlib
import json
import os

SCHEMA_VERSION = "matching.v1"
DEFAULT_MODEL = "minilm_cosine_v1"
EXPERIMENTAL_GNN_MODEL = "gnn_residual_v1"
MODERNBERT_LISTWISE_MODEL = "modernbert_listwise_v1"
EXPERIMENTAL_GNN_SPEC = {
    "name": EXPERIMENTAL_GNN_MODEL,
    "checkpoint": "fold0-s295-mentions.pt",
    "revision": "3c3fc5f89a09b14a5b746207408df9c44c535c1c",
    "score_type": "gnn_residual_logit",
    "experimental": True,
    "provenance": {
        "checkpoint_sha256": "3c3fc5f89a09b14a5b746207408df9c44c535c1c47cec67bbfd4ed27dd979e91",
        "dataset": "Djinni",
        "fold": 0,
        "seed": 295,
        "condition": "mentions",
    },
}
MODERNBERT_LISTWISE_SPEC = {
    "name": MODERNBERT_LISTWISE_MODEL,
    "checkpoint": "answerdotai/ModernBERT-base (listwise-distilled)",
    "revision": "76ac9c4baf0a3902557576888f0d514e633b3c4f",
    "score_type": "calibrated_probability",
    "provenance": {
        "checkpoint_sha256": "76ac9c4baf0a3902557576888f0d514e633b3c4f9aed38645539edef0e13144e",
        "teacher": "Qwen/Qwen2.5-7B-Instruct",
        "distillation": "listwise_rank_distillm_10k",
        "calibration": "platt_sigmoid",
    },
}
RUN_STATUSES = ("requested", "running", "done", "failed")
MODEL_SPECS = {
    DEFAULT_MODEL: {
        "name": DEFAULT_MODEL,
        "checkpoint": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "score_type": "cosine_similarity",
    }
}
DEFAULT_SCORING_CONFIG = {
    "max_seq_length": 256,
    "max_chars": 4000,
    "normalize_embeddings": True,
}


class SourceUnavailable(ValueError):
    """A stable input-error code, never raw document content."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def _json_default(value):
    if type(value).__name__ == "ObjectId":
        return str(value)
    raise TypeError(f"Unsupported fingerprint type: {type(value).__name__}")


def canonical_json(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
        default=_json_default,
    )


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint(value):
    return text_hash(canonical_json(value))


def model_metadata(name=DEFAULT_MODEL):
    if (
        name == EXPERIMENTAL_GNN_MODEL
        and os.environ.get("MATCHING_ENABLE_EXPERIMENTAL_GNN", "").lower() == "true"
    ):
        return json.loads(json.dumps(EXPERIMENTAL_GNN_SPEC))
    if (
        name == MODERNBERT_LISTWISE_MODEL
        and os.environ.get("MATCHING_ENABLE_MODERNBERT", "").lower() == "true"
    ):
        return json.loads(json.dumps(MODERNBERT_LISTWISE_SPEC))
    if name not in MODEL_SPECS:
        raise ValueError("model_unavailable")
    return dict(MODEL_SPECS[name])


def _source(kind, source_id, text):
    return {"kind": kind, "source_id": str(source_id), "text": text, "text_sha256": text_hash(text)}


def build_candidate_source(profile, resume=None):
    """Resume first, then canonical qualification-related profile fields.

    Dedicated name/contact/personal fields are excluded. This is not a claim that
    free text is anonymized. Explicit primary resumes must be owned, active and
    extracted; do not silently replace an unavailable primary resume.
    """
    if not profile or not profile.get("_id") or not profile.get("user_id"):
        raise SourceUnavailable("profile_missing")
    candidate_id = str(profile["user_id"])
    career = profile.get("career") or {}
    primary = str(career["resumeId"]) if career.get("resumeId") else None
    projection = {
        "headline": career.get("headline") or "",
        "skills": career.get("skills") or [],
        **{
            key: profile.get(key)
            for key in ("sections", "education", "academic", "certifications", "achievements")
        },
    }
    sources = []
    if primary:
        if (
            not resume
            or str(resume.get("_id")) != primary
            or str(resume.get("user_id")) != candidate_id
            or resume.get("deleted_at") is not None
        ):
            raise SourceUnavailable("primary_resume_missing")
        if (
            resume.get("text_status") != "done"
            or not isinstance(resume.get("text"), str)
            or not resume["text"].strip()
        ):
            raise SourceUnavailable("primary_resume_not_ready")
        sources.append(_source("resume", primary, resume["text"]))
    elif resume is not None:
        raise SourceUnavailable("resume_not_selected")
    if any(projection.values()):
        sources.append(_source("profile", profile["_id"], canonical_json(projection)))
    if not sources:
        raise SourceUnavailable("candidate_text_empty")
    revision = fingerprint(
        {
            "schema_version": SCHEMA_VERSION,
            "candidate_id": candidate_id,
            "primary_resume_id": primary,
            "sources": [{k: s[k] for k in ("kind", "source_id", "text_sha256")} for s in sources],
        }
    )
    return {
        "candidate_id": candidate_id,
        "primary_resume_id": primary,
        "sources": sources,
        "text": "\n\n".join(s["text"] for s in sources),
        "revision": revision,
    }


def build_public_candidate_source(profile):
    """Public-only candidate source for employer job-scoped matching.

    Privacy policy:
      - Only profiles with ``visibility == "public"`` are eligible.
      - Private resumes (``resumes`` collection) are NEVER included.
      - Hidden custom sections and hidden education are excluded.
      - Dedicated personal/contact fields are excluded.
    """
    if not profile or not profile.get("_id") or not profile.get("user_id"):
        raise SourceUnavailable("profile_missing")
    if profile.get("visibility") != "public":
        raise SourceUnavailable("profile_not_public")
    candidate_id = str(profile["user_id"])
    career = profile.get("career") or {}
    visible_sections = [
        s for s in (profile.get("sections") or []) if isinstance(s, dict) and s.get("visible")
    ]
    education = profile.get("education")
    visible_education = (
        education if isinstance(education, dict) and education.get("visible") else None
    )
    projection = {
        "headline": career.get("headline") or "",
        "skills": career.get("skills") or [],
        "sections": visible_sections,
        "education": visible_education,
        "academic": profile.get("academic"),
        "certifications": profile.get("certifications"),
        "achievements": profile.get("achievements"),
    }
    if not any(projection.values()):
        raise SourceUnavailable("candidate_text_empty")
    source = _source("profile", profile["_id"], canonical_json(projection))
    revision = fingerprint(
        {
            "schema_version": SCHEMA_VERSION,
            "scope": "public_profile",
            "candidate_id": candidate_id,
            "sources": [{k: source[k] for k in ("kind", "source_id", "text_sha256")}],
        }
    )
    return {
        "candidate_id": candidate_id,
        "primary_resume_id": None,
        "sources": [source],
        "text": source["text"],
        "revision": revision,
    }


def public_candidate_pool_revision(profiles):
    """Order-independent hash of all eligible public candidate profiles."""
    entries = []
    seen = set()
    for profile in profiles:
        if not profile or profile.get("visibility") != "public":
            continue
        try:
            src = build_public_candidate_source(profile)
        except SourceUnavailable:
            continue
        cid = src["candidate_id"]
        if cid in seen:
            raise ValueError("duplicate_candidate_id")
        seen.add(cid)
        entries.append({"candidate_id": cid, "revision": src["revision"]})
    return fingerprint(sorted(entries, key=lambda e: e["candidate_id"]))


def build_job_source(job):
    if not job or not job.get("_id") or not isinstance(job.get("description"), str):
        raise SourceUnavailable("job_text_missing")
    if not job["description"].strip():
        raise SourceUnavailable("job_text_empty")
    skills = [
        {"name": s["name"], "required": bool(s.get("required"))}
        for s in job.get("skills", [])
        if s.get("name")
    ]
    source = _source("job", job["_id"], job["description"])
    source.update(
        {
            "required_skills": list(dict.fromkeys(s["name"] for s in skills if s["required"])),
            "revision": fingerprint(
                {
                    "schema_version": SCHEMA_VERSION,
                    "job_id": str(job["_id"]),
                    "title": job.get("title") or "",
                    "text_sha256": source["text_sha256"],
                    "skills": skills,
                    "status": job.get("status"),
                }
            ),
        }
    )
    return source


def job_pool_revision(jobs):
    sources = [build_job_source(j) for j in jobs if j.get("status") == "open"]
    if len({s["source_id"] for s in sources}) != len(sources):
        raise ValueError("duplicate_job_id")
    return fingerprint(
        sorted(
            [{"job_id": s["source_id"], "revision": s["revision"]} for s in sources],
            key=lambda s: s["job_id"],
        )
    )


def validate_evidence(item, sources):
    matches = [
        s
        for s in sources
        if s["kind"] == item.get("source_kind") and s["source_id"] == str(item.get("source_id"))
    ]
    if len(matches) != 1:
        raise ValueError("evidence_source_unknown")
    source = matches[0]
    start, end, quote = item.get("start"), item.get("end"), item.get("quote")
    if (
        source["text_sha256"] != text_hash(source["text"])
        or item.get("text_sha256") != source["text_sha256"]
        or type(start) is not int
        or type(end) is not int
        or not isinstance(quote, str)
        or not quote
        or not 0 <= start < end <= len(source["text"])
        or source["text"][start:end] != quote
    ):
        raise ValueError("evidence_content_mismatch")
    return True


def validate_explanation_evidence(explanation, sources):
    """Validate both document quotes and graph source mentions before persistence/read."""
    try:
        for item in explanation.get("evidence") or []:
            validate_evidence(item, sources)
        for path in explanation.get("graph_paths") or []:
            for mention in path.get("source_mentions") or []:
                validate_evidence(mention, sources)
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("evidence_shape_invalid") from exc
    return True
