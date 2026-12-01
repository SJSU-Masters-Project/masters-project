"""Conservative document-evidence extraction with strict offset/hash validation.

This module produces source-bound document evidence for structured required job
skills. It distinguishes resume quotations (source_kind="resume") from profile
declarations (source_kind="profile"). Missing evidence is recorded in
``not_evidenced_skills`` and is never treated as proof that a candidate lacks
the skill. This is document evidence, not causal attribution for cosine scores.
"""

import json
import re

from services.matching_worker.contract import validate_evidence


def _compile_skill_pattern(skill: str) -> re.Pattern[str]:
    """Build a conservative boundary-aware case-insensitive regex for a skill."""
    escaped = re.escape(skill.strip())
    # Allow symbols like C++, C#, .NET, Node.js while avoiding matches inside
    # larger alphanumeric identifiers (e.g. "Go" inside "Google" or "C" inside "C++").
    prefix = r"(?<![A-Za-z0-9_])"
    suffix = r"(?![A-Za-z0-9_+#])" if skill.strip()[-1].isalnum() else r"(?![A-Za-z0-9_])"
    return re.compile(f"{prefix}{escaped}{suffix}", re.IGNORECASE)


def _find_resume_span(resume_text: str, skill: str) -> tuple[int, int] | None:
    pattern = _compile_skill_pattern(skill)
    match = pattern.search(resume_text)
    if match is None:
        return None
    return match.start(), match.end()


def _iter_profile_strings(value):
    """Yield all non-empty string leaf values from the canonical profile projection."""
    if isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, list):
        for item in value:
            yield from _iter_profile_strings(item)
    elif isinstance(value, dict):
        for v in value.values():
            yield from _iter_profile_strings(v)


def _find_profile_span(profile_text: str, skill: str) -> tuple[int, int] | None:
    """Locate a conservative skill declaration inside canonical profile JSON text.

    Only searches actual profile values (never JSON keys), preferring exact
    entries in ``career.skills`` before other qualification text values.
    Returned offsets are exact Unicode code-point indices into ``profile_text``.
    """
    try:
        projection = json.loads(profile_text)
    except json.JSONDecodeError:
        return None
    if not isinstance(projection, dict):
        return None

    target_lower = skill.strip().casefold()
    pattern = _compile_skill_pattern(skill)

    # 1. Exact declared skill chip in projection["skills"]
    declared_skills = projection.get("skills") or []
    skills_anchor = profile_text.find('"skills":[')
    search_from = skills_anchor if skills_anchor >= 0 else 0
    for entry in declared_skills:
        if isinstance(entry, str) and entry.strip().casefold() == target_lower:
            encoded = json.dumps(entry, ensure_ascii=False)
            pos = profile_text.find(encoded, search_from)
            if pos >= 0:
                inner = encoded[1:-1]
                # Only use inner substring if JSON escaping didn't alter characters
                if inner == entry:
                    return pos + 1, pos + 1 + len(entry)

    # 2. Boundary-aware match inside any string value of the profile projection
    for value in _iter_profile_strings(projection):
        match = pattern.search(value)
        if match is None:
            continue
        matched_quote = value[match.start() : match.end()]
        encoded_val = json.dumps(value, ensure_ascii=False)
        pos = profile_text.find(encoded_val)
        if pos >= 0:
            inner = encoded_val[1:-1]
            # Find matched_quote within the raw JSON string literal
            rel = inner.find(matched_quote)
            if rel >= 0:
                start = pos + 1 + rel
                end = start + len(matched_quote)
                if profile_text[start:end] == matched_quote:
                    return start, end
    return None


def _make_evidence_item(
    requirement: str,
    source: dict,
    start: int,
    end: int,
) -> dict:
    return {
        "requirement": requirement,
        "skill": requirement,
        "status": "matched",
        "source_kind": source["kind"],
        "source_id": source["source_id"],
        "text_sha256": source["text_sha256"],
        "quote": source["text"][start:end],
        "start": start,
        "end": end,
    }


def build_document_evidence(candidate_source: dict, job_source: dict) -> dict:
    """Build and strictly validate document evidence for a (candidate, job) pair.

    Returns a dict containing:
      - explanation_status: "ready" | "no_direct_evidence"
      - evidence_status: "ready" | "no_direct_evidence"
      - evidence_kind: "document_evidence"
      - attribution_method: "not_computed"
      - matched_skills: list[str]
      - not_evidenced_skills: list[str]
      - evidence: list[dict] (every item validated with validate_evidence)
      - graph_paths: []
    """
    required_skills = [
        s.strip() for s in job_source.get("required_skills", []) if isinstance(s, str) and s.strip()
    ]
    sources_by_kind = {s["kind"]: s for s in candidate_source.get("sources", [])}
    resume_source = sources_by_kind.get("resume")
    profile_source = sources_by_kind.get("profile")
    all_sources = list(candidate_source.get("sources", [])) + [job_source]

    matched_skills: list[str] = []
    not_evidenced_skills: list[str] = []
    evidence_items: list[dict] = []

    for skill in required_skills:
        skill_items: list[dict] = []

        if resume_source is not None:
            span = _find_resume_span(resume_source["text"], skill)
            if span is not None:
                item = _make_evidence_item(skill, resume_source, span[0], span[1])
                validate_evidence(item, all_sources)
                skill_items.append(item)

        if profile_source is not None:
            span = _find_profile_span(profile_source["text"], skill)
            if span is not None:
                item = _make_evidence_item(skill, profile_source, span[0], span[1])
                validate_evidence(item, all_sources)
                skill_items.append(item)

        if skill_items:
            matched_skills.append(skill)
            evidence_items.extend(skill_items)
        else:
            not_evidenced_skills.append(skill)

    status = "ready" if evidence_items else "no_direct_evidence"
    return {
        "explanation_status": status,
        "evidence_status": status,
        "evidence_kind": "document_evidence",
        "attribution_method": "not_computed",
        "matched_skills": matched_skills,
        "not_evidenced_skills": not_evidenced_skills,
        "evidence": evidence_items,
        "graph_paths": [],
    }
