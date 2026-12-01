"""Focused tests for conservative source-bound document evidence."""

import json
from pathlib import Path

from services.matching_worker.contract import (
    build_candidate_source,
    build_job_source,
    validate_evidence,
)
from services.matching_worker.evidence import build_document_evidence


def test_matches_contract_example_resume_offsets():
    examples_path = (
        Path(__file__).resolve().parents[3]
        / "backend"
        / "contracts"
        / "matching-v1.examples.json"
    )
    examples = json.loads(examples_path.read_text(encoding="utf-8"))
    cand_src = build_candidate_source(examples["raw_profile"], examples["raw_resume"])
    job_src = build_job_source(examples["raw_job"])

    ev = build_document_evidence(cand_src, job_src)
    assert ev["explanation_status"] == "ready"
    assert ev["evidence_status"] == "ready"
    assert ev["evidence_kind"] == "document_evidence"
    assert ev["attribution_method"] == "not_computed"
    assert ev["matched_skills"] == ["Python"]
    assert ev["not_evidenced_skills"] == []
    assert ev["graph_paths"] == []

    resume_items = [item for item in ev["evidence"] if item["source_kind"] == "resume"]
    assert len(resume_items) == 1
    assert resume_items[0]["quote"] == "Python"
    assert resume_items[0]["start"] == 6
    assert resume_items[0]["end"] == 12


def test_distinguishes_profile_declaration_from_resume_quote():
    profile = {
        "_id": "000000000000000000000012",
        "user_id": "000000000000000000000011",
        "career": {
            "headline": "Engineer",
            "skills": ["Kubernetes"],
            "resumeId": "000000000000000000000013",
        },
        "sections": [],
    }
    resume = {
        "_id": "000000000000000000000013",
        "user_id": "000000000000000000000011",
        "text_status": "done",
        "text": "Built backend APIs with Python and MongoDB.",
        "deleted_at": None,
    }
    job = {
        "_id": "000000000000000000000014",
        "title": "Platform Engineer",
        "description": "Requires Python, Kubernetes, and Rust. Nice to have: GraphQL.",
        "status": "open",
        "skills": [
            {"name": "Python", "required": True},
            {"name": "Kubernetes", "required": True},
            {"name": "Rust", "required": True},
            {"name": "GraphQL", "required": False},
        ],
    }

    cand_src = build_candidate_source(profile, resume)
    job_src = build_job_source(job)
    ev = build_document_evidence(cand_src, job_src)

    assert ev["matched_skills"] == ["Python", "Kubernetes"]
    assert ev["not_evidenced_skills"] == ["Rust"]
    assert "GraphQL" not in ev["matched_skills"]
    assert "GraphQL" not in ev["not_evidenced_skills"]

    by_skill = {}
    for item in ev["evidence"]:
        validate_evidence(item, cand_src["sources"] + [job_src])
        by_skill.setdefault(item["skill"], set()).add(item["source_kind"])

    # Python is only in resume, Kubernetes is only in profile
    assert by_skill["Python"] == {"resume"}
    assert by_skill["Kubernetes"] == {"profile"}


def test_boundary_and_unicode_safety():
    profile = {
        "_id": "000000000000000000000022",
        "user_id": "000000000000000000000021",
        "career": {"headline": "", "skills": [], "resumeId": "000000000000000000000023"},
        "sections": [],
    }
    resume = {
        "_id": "000000000000000000000023",
        "user_id": "000000000000000000000021",
        "text_status": "done",
        "text": "🚀 Used Google Cloud, React, and C++ daily. Built Node.js services.",
        "deleted_at": None,
    }
    job = {
        "_id": "000000000000000000000024",
        "title": "Systems Engineer",
        "description": "C++, Node.js, Go, R, C",
        "status": "open",
        "skills": [
            {"name": "C++", "required": True},
            {"name": "Node.js", "required": True},
            {"name": "Go", "required": True},
            {"name": "R", "required": True},
            {"name": "C", "required": True},
        ],
    }

    cand_src = build_candidate_source(profile, resume)
    job_src = build_job_source(job)
    ev = build_document_evidence(cand_src, job_src)

    assert ev["matched_skills"] == ["C++", "Node.js"]
    assert ev["not_evidenced_skills"] == ["Go", "R", "C"]
    for item in ev["evidence"]:
        validate_evidence(item, cand_src["sources"] + [job_src])


def test_no_direct_evidence_status_when_nothing_matches():
    profile = {
        "_id": "000000000000000000000032",
        "user_id": "000000000000000000000031",
        "career": {"headline": "Designer", "skills": ["Figma"]},
        "sections": [],
    }
    job = {
        "_id": "000000000000000000000034",
        "title": "Rust Engineer",
        "description": "Systems programming in Rust.",
        "status": "open",
        "skills": [{"name": "Rust", "required": True}],
    }
    cand_src = build_candidate_source(profile, None)
    job_src = build_job_source(job)
    ev = build_document_evidence(cand_src, job_src)

    assert ev["explanation_status"] == "no_direct_evidence"
    assert ev["evidence_status"] == "no_direct_evidence"
    assert ev["matched_skills"] == []
    assert ev["not_evidenced_skills"] == ["Rust"]
    assert ev["evidence"] == []
