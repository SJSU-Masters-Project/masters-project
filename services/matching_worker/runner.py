"""Core matching run lifecycle orchestrator.

Atomically claims candidate-scoped requested runs, verifies source revisions,
executes actual model inference, validates all evidence items, writes idempotent
same-run match_scores and explanations, and publishes done only after all writes
succeed.
"""

import logging
import math
from pathlib import Path

from services.matching_worker.config import WorkerConfig
from services.matching_worker.contract import (
    DEFAULT_MODEL,
    SCHEMA_VERSION,
    SourceUnavailable,
    build_candidate_source,
    build_job_source,
    build_public_candidate_source,
    job_pool_revision,
    public_candidate_pool_revision,
    validate_explanation_evidence,
)
from services.matching_worker.evidence import build_document_evidence
from services.matching_worker.minilm import MiniLMScorer
from services.matching_worker.storage import MatchingStorage, utcnow

logger = logging.getLogger("matching_worker")

_SAFE_ERROR_MESSAGES = {
    "profile_missing": "Candidate profile is missing.",
    "primary_resume_missing": "Selected primary resume is missing or deleted.",
    "primary_resume_not_ready": "Selected primary resume text is not ready.",
    "resume_not_selected": "Resume provided without a selected primary resume.",
    "candidate_text_empty": "Candidate has no usable profile or resume text.",
    "job_text_missing": "An open job is missing description text.",
    "job_text_empty": "An open job has empty description text.",
    "job_not_open": "The requested job is missing or no longer open.",
    "input_changed": "Source inputs changed since the run was requested.",
    "model_unavailable": "Requested model is not available in this worker.",
    "evidence_validation_failed": "Generated evidence failed strict source validation.",
    "inference_failed": "Model inference failed to complete.",
}


def _safe_message(code: str) -> str:
    return _SAFE_ERROR_MESSAGES.get(code, "Matching run failed.")


class MatchingWorker:
    """Single-process matching worker supporting --once and polling execution."""

    def __init__(
        self,
        storage: MatchingStorage,
        config: WorkerConfig,
        scorers: dict | None = None,
    ):
        self.storage = storage
        self.config = config
        if scorers is not None:
            self.scorers = scorers
        else:
            minilm = MiniLMScorer(config)
            registry: dict = {DEFAULT_MODEL: minilm}
            if (
                config.gnn_checkpoint_path
                and config.gnn_esco_path
                and config.gnn_tagger_dir
                and Path(config.gnn_checkpoint_path).is_file()
                and Path(config.gnn_esco_path).is_file()
                and Path(config.gnn_tagger_dir).is_dir()
            ):
                from services.matching_worker.gnn.scorer import (
                    GNN_MODEL_KEY,
                    GNNResidualScorer,
                )

                registry[GNN_MODEL_KEY] = GNNResidualScorer(config, minilm_scorer=minilm)
            if (
                config.modernbert_checkpoint_path
                and (Path(config.modernbert_checkpoint_path) / "model.safetensors").is_file()
            ):
                from services.matching_worker.modernbert import ModernBERTListwiseScorer

                mb_scorer = ModernBERTListwiseScorer(config)
                registry[mb_scorer.model_key] = mb_scorer
            self.scorers = registry

    def process_next_run(self) -> dict | None:
        """Claim and execute at most one requested run. Returns summary dict or None if idle."""
        run = self.storage.claim_next_run()
        if run is None:
            return None
        try:
            return self._execute_claimed_run(run)
        except Exception:
            logger.exception("Matching run lifecycle failed for run %s", run["_id"])
            self.storage.mark_run_failed(
                run["_id"], code="inference_failed", message=_safe_message("inference_failed")
            )
            return {
                "run_id": str(run["_id"]),
                "status": "failed",
                "error_code": "inference_failed",
            }

    def _execute_claimed_run(self, run: dict) -> dict:
        if run.get("scope") == "job":
            return self._execute_claimed_job_run(run)
        run_id = run["_id"]
        candidate_user_id = run["candidate_user_id"]
        model_key = run.get("model") or DEFAULT_MODEL

        if model_key not in self.scorers:
            self.storage.mark_run_failed(
                run_id,
                code="model_unavailable",
                message=_safe_message("model_unavailable"),
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": "model_unavailable"}

        scorer = self.scorers[model_key]

        try:
            # 1. Load current candidate profile & explicitly selected primary resume
            profile = self.storage.get_candidate_profile(candidate_user_id)
            resume = None
            if profile is not None:
                career = profile.get("career") or {}
                primary_id = career.get("resumeId")
                if primary_id:
                    resume = self.storage.get_owned_active_resume(
                        candidate_user_id, str(primary_id)
                    )

            candidate_source = build_candidate_source(profile, resume)
        except SourceUnavailable as exc:
            self.storage.mark_run_failed(
                run_id,
                code=exc.code,
                message=_safe_message(exc.code),
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": exc.code}

        # 2. Enforce request-time candidate revision coherence
        expected_rev = run.get("candidate_revision")
        if expected_rev and candidate_source["revision"] != expected_rev:
            self.storage.mark_run_failed(
                run_id,
                code="input_changed",
                message=_safe_message("input_changed"),
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": "input_changed"}

        # 3. Snapshot all eligible open jobs and compute pool revision
        try:
            raw_jobs = self.storage.list_open_jobs()
            pool_rev = job_pool_revision(raw_jobs)
            job_entries = [(raw_job, build_job_source(raw_job)) for raw_job in raw_jobs]
        except SourceUnavailable as exc:
            self.storage.mark_run_failed(
                run_id,
                code=exc.code,
                message=_safe_message(exc.code),
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": exc.code}
        except Exception:
            logger.exception("Failed to snapshot open jobs for run %s", run_id)
            self.storage.mark_run_failed(
                run_id,
                code="inference_failed",
                message=_safe_message("inference_failed"),
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": "inference_failed"}

        # 4. Run actual inference (or complete cleanly with 0 results if job pool is empty)
        try:
            requested_meta = run.get("model_metadata") or {}
            if model_key == "gnn_residual_v1" and requested_meta.get("revision"):
                if scorer.metadata["revision"] != requested_meta["revision"]:
                    raise ValueError("Configured GNN checkpoint differs from requested pin.")
            job_texts = [job_source["text"] for _, job_source in job_entries]
            if hasattr(scorer, "score_and_explain"):
                raw_scores, extra_explanations = scorer.score_and_explain(
                    candidate_source, [js for _, js in job_entries]
                )
            else:
                raw_scores = scorer.score_jobs(candidate_source["text"], job_texts)
                extra_explanations = None

            if len(raw_scores) != len(job_entries):
                raise RuntimeError("Scorer returned mismatched score count.")
            for val in raw_scores:
                if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise ValueError("Scorer returned a non-finite score.")

            effective_config = (
                scorer.effective_config()
                if hasattr(scorer, "effective_config")
                else self.config.scoring_config_dict()
            )
            self.storage.update_run_snapshot(
                run_id,
                job_pool_revision=pool_rev,
                model_meta=scorer.metadata,
                config=effective_config,
            )
        except Exception:
            logger.exception("Inference failed for run %s (model=%s)", run_id, model_key)
            self.storage.mark_run_failed(
                run_id,
                code="inference_failed",
                message=_safe_message("inference_failed"),
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": "inference_failed"}

        # 5. Deterministic server-side ranking: score desc, string job_id asc
        ranked_indices = sorted(
            range(len(job_entries)),
            key=lambda idx: (-float(raw_scores[idx]), job_entries[idx][1]["source_id"]),
        )

        # 6. Build validated evidence and persist match_scores + explanations idempotently
        now = utcnow()
        try:
            for rank, idx in enumerate(ranked_indices, start=1):
                raw_job, job_source = job_entries[idx]
                job_oid = raw_job["_id"]
                score_val = float(raw_scores[idx])

                if extra_explanations is not None:
                    ev = extra_explanations[idx]
                else:
                    ev = build_document_evidence(candidate_source, job_source)

                validate_explanation_evidence(ev, candidate_source["sources"] + [job_source])

                score_doc = {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "candidate_user_id": candidate_user_id,
                    "job_id": job_oid,
                    "model": model_key,
                    "candidate_revision": candidate_source["revision"],
                    "job_revision": job_source["revision"],
                    "score": score_val,
                    "rank_for_candidate": rank,
                    "evidence_status": ev["evidence_status"],
                    "created_at": now,
                }
                explanation_doc = {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "candidate_user_id": candidate_user_id,
                    "job_id": job_oid,
                    "model": model_key,
                    "candidate_revision": candidate_source["revision"],
                    "job_revision": job_source["revision"],
                    "created_at": now,
                    "explanation_status": ev["explanation_status"],
                    "evidence_kind": ev["evidence_kind"],
                    "attribution_method": ev["attribution_method"],
                    "matched_skills": ev["matched_skills"],
                    "not_evidenced_skills": ev["not_evidenced_skills"],
                    "evidence": ev["evidence"],
                    "graph_paths": ev["graph_paths"],
                }
                self.storage.upsert_match_score(score_doc)
                self.storage.upsert_explanation(explanation_doc)
        except ValueError:
            logger.exception("Evidence validation failed for run %s", run_id)
            self.storage.mark_run_failed(
                run_id,
                code="evidence_validation_failed",
                message=_safe_message("evidence_validation_failed"),
            )
            return {
                "run_id": str(run_id),
                "status": "failed",
                "error_code": "evidence_validation_failed",
            }
        except Exception:
            logger.exception("Persistence failed for run %s", run_id)
            self.storage.mark_run_failed(
                run_id,
                code="inference_failed",
                message=_safe_message("inference_failed"),
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": "inference_failed"}

        # 7. Publish done only after all match_scores and explanations are written
        if not self.storage.mark_run_done(run_id, result_count=len(ranked_indices)):
            raise RuntimeError("Completion could not be confirmed for the claimed run.")
        return {
            "run_id": str(run_id),
            "status": "done",
            "model": model_key,
            "result_count": len(ranked_indices),
            "candidate_revision": candidate_source["revision"],
            "job_pool_revision": pool_rev,
        }

    def _execute_claimed_job_run(self, run: dict) -> dict:
        """Execute an employer job-scoped run over eligible public profiles only."""
        run_id = run["_id"]
        job_id = run["job_id"]
        model_key = run.get("model") or DEFAULT_MODEL

        if model_key not in self.scorers:
            self.storage.mark_run_failed(
                run_id, code="model_unavailable", message=_safe_message("model_unavailable")
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": "model_unavailable"}

        scorer = self.scorers[model_key]
        raw_job = self.storage.get_open_job(job_id)
        if raw_job is None:
            self.storage.mark_run_failed(
                run_id, code="job_not_open", message=_safe_message("job_not_open")
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": "job_not_open"}

        try:
            job_source = build_job_source(raw_job)
        except SourceUnavailable as exc:
            self.storage.mark_run_failed(
                run_id, code=exc.code, message=_safe_message(exc.code)
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": exc.code}

        expected_job_rev = run.get("job_revision")
        if expected_job_rev and job_source["revision"] != expected_job_rev:
            self.storage.mark_run_failed(
                run_id, code="input_changed", message=_safe_message("input_changed")
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": "input_changed"}

        raw_profiles = self.storage.list_public_profiles()
        pool_rev = public_candidate_pool_revision(raw_profiles)
        cand_entries: list[tuple[dict, dict]] = []
        for profile in raw_profiles:
            try:
                cand_entries.append((profile, build_public_candidate_source(profile)))
            except SourceUnavailable:
                continue

        try:
            requested_meta = run.get("model_metadata") or {}
            if model_key == "gnn_residual_v1" and requested_meta.get("revision"):
                if scorer.metadata["revision"] != requested_meta["revision"]:
                    raise ValueError("Configured GNN checkpoint differs from requested pin.")

            extra_explanations: list[dict] | None = None
            if hasattr(scorer, "score_and_explain"):
                raw_scores = []
                extra_explanations = []
                for _, cand_src in cand_entries:
                    s_list, e_list = scorer.score_and_explain(cand_src, [job_source])
                    raw_scores.append(float(s_list[0]))
                    extra_explanations.append(e_list[0])
            else:
                cand_texts = [cs["text"] for _, cs in cand_entries]
                if hasattr(scorer, "score_candidates"):
                    raw_scores = scorer.score_candidates(job_source["text"], cand_texts)
                else:
                    raw_scores = scorer.score_jobs(job_source["text"], cand_texts)

            for val in raw_scores:
                if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise ValueError("Scorer returned a non-finite score.")

            effective_config = (
                scorer.effective_config()
                if hasattr(scorer, "effective_config")
                else self.config.scoring_config_dict()
            )
            self.storage.update_job_run_snapshot(
                run_id,
                candidate_pool_revision=pool_rev,
                model_meta=scorer.metadata,
                config=effective_config,
            )
        except Exception:
            logger.exception("Job-scoped inference failed for run %s (model=%s)", run_id, model_key)
            self.storage.mark_run_failed(
                run_id, code="inference_failed", message=_safe_message("inference_failed")
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": "inference_failed"}

        ranked_indices = sorted(
            range(len(cand_entries)),
            key=lambda idx: (-float(raw_scores[idx]), cand_entries[idx][1]["candidate_id"]),
        )

        now = utcnow()
        try:
            for rank, idx in enumerate(ranked_indices, start=1):
                raw_profile, cand_src = cand_entries[idx]
                cand_oid = raw_profile["user_id"]
                score_val = float(raw_scores[idx])
                ev = (
                    extra_explanations[idx]
                    if extra_explanations is not None
                    else build_document_evidence(cand_src, job_source)
                )
                validate_explanation_evidence(ev, cand_src["sources"] + [job_source])
                self.storage.upsert_match_score(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "scope": "job",
                        "run_id": run_id,
                        "candidate_user_id": cand_oid,
                        "job_id": job_id,
                        "model": model_key,
                        "candidate_revision": cand_src["revision"],
                        "job_revision": job_source["revision"],
                        "score": score_val,
                        "rank_for_job": rank,
                        "evidence_status": ev["evidence_status"],
                        "created_at": now,
                    }
                )
                self.storage.upsert_explanation(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "scope": "job",
                        "run_id": run_id,
                        "candidate_user_id": cand_oid,
                        "job_id": job_id,
                        "model": model_key,
                        "candidate_revision": cand_src["revision"],
                        "job_revision": job_source["revision"],
                        "created_at": now,
                        "explanation_status": ev["explanation_status"],
                        "evidence_kind": ev["evidence_kind"],
                        "attribution_method": ev["attribution_method"],
                        "matched_skills": ev["matched_skills"],
                        "not_evidenced_skills": ev["not_evidenced_skills"],
                        "evidence": ev["evidence"],
                        "graph_paths": ev["graph_paths"],
                    }
                )
        except ValueError:
            logger.exception("Public evidence validation failed for job run %s", run_id)
            self.storage.mark_run_failed(
                run_id,
                code="evidence_validation_failed",
                message=_safe_message("evidence_validation_failed"),
            )
            return {
                "run_id": str(run_id),
                "status": "failed",
                "error_code": "evidence_validation_failed",
            }
        except Exception:
            logger.exception("Persistence failed for job run %s", run_id)
            self.storage.mark_run_failed(
                run_id, code="inference_failed", message=_safe_message("inference_failed")
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": "inference_failed"}

        if not self.storage.mark_run_done(run_id, result_count=len(ranked_indices)):
            self.storage.mark_run_failed(
                run_id, code="inference_failed", message=_safe_message("inference_failed")
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": "inference_failed"}
        return {
            "run_id": str(run_id),
            "status": "done",
            "scope": "job",
            "model": model_key,
            "result_count": len(ranked_indices),
            "job_revision": job_source["revision"],
            "candidate_pool_revision": pool_rev,
        }
