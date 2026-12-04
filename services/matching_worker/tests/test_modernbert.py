"""Unit tests for ModernBERTListwiseScorer and worker integration (no heavy weights required)."""

import json
import math
from pathlib import Path

import pytest
from bson import ObjectId

from services.matching_worker.config import WorkerConfig
from services.matching_worker.contract import (
    MODERNBERT_LISTWISE_MODEL,
    SCHEMA_VERSION,
    build_candidate_source,
    build_job_source,
)
from services.matching_worker.modernbert import (
    ModernBERTListwiseScorer,
    _sigmoid_clamped,
)
from services.matching_worker.runner import MatchingWorker
from services.matching_worker.storage import MatchingStorage, utcnow
from services.matching_worker.tests.fakes import FakeDatabase


class RecordingModernBERTScorer:
    """Stub scorer that records (job_text, cand_text) pair ordering for both scopes."""

    model_key = MODERNBERT_LISTWISE_MODEL

    def __init__(self, scores_by_pair: dict[tuple[str, str], float]):
        self.scores_by_pair = scores_by_pair
        self.calls: list[tuple[str, str, str]] = []

    @property
    def metadata(self) -> dict:
        return {
            "name": self.model_key,
            "checkpoint": "answerdotai/ModernBERT-base (listwise-distilled)",
            "revision": "0" * 40,
            "score_type": "calibrated_probability",
            "provenance": {"calibration": "platt_sigmoid"},
        }

    def effective_config(self) -> dict:
        return {"max_length": 1024, "calibrated": True}

    def score_jobs(self, candidate_text: str, job_texts: list[str]) -> list[float]:
        out = []
        for jt in job_texts:
            self.calls.append(("score_jobs", jt, candidate_text))
            out.append(self.scores_by_pair[(jt, candidate_text)])
        return out

    def score_candidates(self, job_text: str, candidate_texts: list[str]) -> list[float]:
        out = []
        for ct in candidate_texts:
            self.calls.append(("score_candidates", job_text, ct))
            out.append(self.scores_by_pair[(job_text, ct)])
        return out


def test_platt_calibration_maps_logits_to_bounded_probabilities():
    scorer = ModernBERTListwiseScorer(WorkerConfig(modernbert_checkpoint_path="/tmp/unused"))
    scorer._platt_coef = 0.2
    scorer._platt_intercept = -0.7
    probs = scorer._calibrate_logits([-10.0, 0.0, 10.0, 1000.0, -1000.0])
    assert all(0.0 <= p <= 1.0 and math.isfinite(p) for p in probs)
    assert probs[0] < probs[1] < probs[2]
    assert math.isclose(probs[1], _sigmoid_clamped(-0.7), rel_tol=1e-9)


def test_platt_calibration_rejects_non_finite_logits():
    scorer = ModernBERTListwiseScorer(WorkerConfig(modernbert_checkpoint_path="/tmp/unused"))
    with pytest.raises(ValueError, match="Non-finite"):
        scorer._calibrate_logits([float("nan")])


def test_missing_checkpoint_dir_fails_cleanly(tmp_path: Path):
    scorer = ModernBERTListwiseScorer(WorkerConfig(modernbert_checkpoint_path=str(tmp_path)))
    with pytest.raises(RuntimeError, match="missing model.safetensors"):
        scorer._load()


def test_scorer_requires_checkpoint_path():
    with pytest.raises(ValueError, match="must be configured"):
        ModernBERTListwiseScorer(WorkerConfig(modernbert_checkpoint_path=None))


def test_worker_executes_candidate_and_job_runs_with_asymmetric_pair_order():
    db = FakeDatabase()
    cand_uid = ObjectId()
    resume_id = ObjectId()
    profile = {
        "_id": ObjectId(),
        "user_id": cand_uid,
        "visibility": "public",
        "career": {
            "headline": "Python backend engineer",
            "skills": ["Python"],
            "resumeId": resume_id,
        },
    }
    resume = {
        "_id": resume_id,
        "user_id": cand_uid,
        "deleted_at": None,
        "text_status": "done",
        "text": "Senior Python and PostgreSQL developer.",
    }
    job = {
        "_id": ObjectId(),
        "title": "Backend Engineer",
        "description": "Requirements: Python and PostgreSQL.",
        "skills": [{"name": "Python", "required": True}],
        "status": "open",
    }
    db.profiles.insert_one(profile)
    db.resumes.insert_one(resume)
    db.jobs.insert_one(job)

    cand_src = build_candidate_source(profile, resume)
    job_src = build_job_source(job)

    from services.matching_worker.contract import build_public_candidate_source

    pub_cand_src = build_public_candidate_source(profile)
    stub = RecordingModernBERTScorer(
        {
            (job_src["text"], cand_src["text"]): 0.8421,
            (job_src["text"], pub_cand_src["text"]): 0.7712,
        }
    )

    now = utcnow()
    cand_run_id = ObjectId()
    db.score_runs.insert_one(
        {
            "_id": cand_run_id,
            "schema_version": SCHEMA_VERSION,
            "candidate_user_id": cand_uid,
            "model": MODERNBERT_LISTWISE_MODEL,
            "model_metadata": stub.metadata,
            "status": "requested",
            "candidate_revision": cand_src["revision"],
            "created_at": now,
        }
    )
    job_run_id = ObjectId()
    db.score_runs.insert_one(
        {
            "_id": job_run_id,
            "schema_version": SCHEMA_VERSION,
            "scope": "job",
            "job_id": job["_id"],
            "model": MODERNBERT_LISTWISE_MODEL,
            "model_metadata": stub.metadata,
            "status": "requested",
            "job_revision": job_src["revision"],
            "created_at": now,
        }
    )

    worker = MatchingWorker(
        MatchingStorage(db),
        WorkerConfig(),
        scorers={MODERNBERT_LISTWISE_MODEL: stub},
    )

    res1 = worker.process_next_run()
    assert res1 is not None and res1["status"] == "done"
    assert res1["model"] == MODERNBERT_LISTWISE_MODEL

    res2 = worker.process_next_run()
    assert res2 is not None and res2["status"] == "done"
    assert res2["model"] == MODERNBERT_LISTWISE_MODEL

    assert stub.calls[0][0] == "score_jobs"
    assert stub.calls[0][1] == job_src["text"]
    assert stub.calls[0][2] == cand_src["text"]

    assert stub.calls[1][0] == "score_candidates"
    assert stub.calls[1][1] == job_src["text"]
    assert stub.calls[1][2] == pub_cand_src["text"]

    stored_cand_score = db.match_scores.find_one({"run_id": cand_run_id})
    assert math.isclose(stored_cand_score["score"], 0.8421, rel_tol=1e-6)
    stored_job_score = db.match_scores.find_one({"run_id": job_run_id})
    assert math.isclose(stored_job_score["score"], 0.7712, rel_tol=1e-6)


def test_platt_file_loaded_from_checkpoint_metadata(tmp_path: Path, monkeypatch):
    """Verify Platt JSON parsing without loading HuggingFace weights."""
    (tmp_path / "platt_calibrator.json").write_text(
        json.dumps({"coef": 0.25, "intercept": -0.5}), encoding="utf-8"
    )
    scorer = ModernBERTListwiseScorer(WorkerConfig(modernbert_checkpoint_path=str(tmp_path)))
    cal = json.loads((tmp_path / "platt_calibrator.json").read_text(encoding="utf-8"))
    scorer._platt_coef = float(cal["coef"])
    scorer._platt_intercept = float(cal["intercept"])
    assert math.isclose(scorer._calibrate_logits([2.0])[0], 0.5, rel_tol=1e-9)
