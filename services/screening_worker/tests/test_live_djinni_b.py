"""Real live Stage B verification on an eligible Djinni development job + pool CV.

Uses actual JobBERT skill & knowledge taggers, actual pinned ESCO v1.2.1
(verifying all 3 frozen SHA-256 pins), and actual frozen MiniLM (1110a243...).
Does NOT mock ML models and does NOT claim U/T success when LLM/Wikipedia are absent.
"""

import json
import os
from pathlib import Path

import pytest
from bson import ObjectId

from services.screening_worker.contract import (
    build_candidate_source,
    build_job_source,
    validate_screening_result,
)
from services.screening_worker.engine import LiveScreeningEngine

_REQUIRED = (
    "DJINNI_DOCS_DIR",
    "DJINNI_DEV_JOB_IDS_PATH",
    "SCREENING_ESCO_DIR",
    "SCREENING_TAGGER_DIR",
)


@pytest.mark.skipif(
    any(not os.environ.get(v) for v in _REQUIRED),
    reason=(
        "Set DJINNI_DOCS_DIR, DJINNI_DEV_JOB_IDS_PATH, "
        "SCREENING_ESCO_DIR, and SCREENING_TAGGER_DIR."
    ),
)
def test_live_djinni_dev_pair_stage_b_and_source_invalidation():
    docs_dir = Path(os.environ["DJINNI_DOCS_DIR"])
    dev_ids = set(json.loads(Path(os.environ["DJINNI_DEV_JOB_IDS_PATH"]).read_text()))

    # Select first eligible development job from jobs.jsonl (never historical test jobs)
    djinni_job = None
    for line in (docs_dir / "jobs.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["id"] in dev_ids:
            djinni_job = row
            break
    assert djinni_job is not None, "No eligible development job found"
    djinni_cv = json.loads((docs_dir / "pool.jsonl").read_text(encoding="utf-8").splitlines()[0])

    uid, pid, rid, jid = ObjectId(), ObjectId(), ObjectId(), ObjectId()
    profile = {
        "_id": pid,
        "user_id": uid,
        "career": {"headline": "", "skills": [], "resumeId": str(rid)},
        "sections": [],
    }
    resume = {
        "_id": rid,
        "user_id": uid,
        "text_status": "done",
        "text": djinni_cv["text"],
        "deleted_at": None,
    }
    job = {
        "_id": jid,
        "title": "Software Engineer",
        "description": djinni_job["text"],
        "status": "open",
        "skills": [],
    }

    cand_src = build_candidate_source(profile, resume)
    job_src = build_job_source(job)

    engine = LiveScreeningEngine.from_env()
    caps = engine.preflight()
    assert caps["stages"]["B"]["status"] == "ready"

    res = engine.screen_pair(cand_src, job_src, job_title=job["title"], trace_id="live-b-test")
    validate_screening_result(res, cand_src["sources"] + [job_src])

    # Verify all 3 ESCO v1.2.1 files matched their frozen SHA-256 pins
    for key in ("skills", "groups", "occupations"):
        assert res["provenance"]["esco"][key]["matches_frozen_pin"] is True

    assert res["stages"]["B"]["status"] == "ready"
    assert len(res["requirements"]) > 0
    assert res["configurations"]["B"]["status"] == "ready"

    # Without LLM/Wikipedia configured, U and T must remain explicitly unavailable (no fake success)
    if not (os.environ.get("SCREENING_LLM_BASE_URL") and os.environ.get("SCREENING_LLM_MODEL")):
        assert res["stages"]["U"]["status"] in {"unavailable", "not_needed"}
        assert res["stages"]["T_base"]["status"] in {"unavailable", "not_needed"}
        if res["stages"]["U"]["status"] == "unavailable":
            assert res["configurations"]["BU"]["status"] == "unavailable"
            assert res["configurations"]["BTU"]["status"] == "unavailable"

    # Reordered resume copy changes candidate_revision and produces fresh bound result
    cur_text = resume["text"]
    mid = len(cur_text) // 2
    resume_edited = dict(resume, text=cur_text[mid:] + " " + cur_text[:mid])
    cand_src_2 = build_candidate_source(profile, resume_edited)
    assert cand_src_2["revision"] != cand_src["revision"]
    res_2 = engine.screen_pair(
        cand_src_2,
        job_src,
        job_title=job["title"],
        trace_id="live-b-test-2",
    )
    validate_screening_result(res_2, cand_src_2["sources"] + [job_src])
    assert res_2["provenance"]["candidate_revision"] == cand_src_2["revision"]
