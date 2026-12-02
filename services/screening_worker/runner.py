"""Screening worker lifecycle runner with lease fencing and background heartbeat."""

import logging
import threading

from services.screening_worker.config import ScreeningConfig
from services.screening_worker.contract import (
    CONFIGURATIONS,
    SourceUnavailable,
    build_candidate_source,
    build_job_source,
)
from services.screening_worker.engine import LiveScreeningEngine
from services.screening_worker.storage import ScreeningStorage

logger = logging.getLogger("screening_worker")

_SAFE_ERRORS = {
    "profile_missing": "Candidate profile is missing.",
    "primary_resume_missing": "Selected primary resume is missing or deleted.",
    "primary_resume_not_ready": "Selected primary resume text is not ready.",
    "resume_not_selected": "Resume provided without a selected primary resume.",
    "candidate_text_empty": "Candidate has no usable profile or resume text.",
    "job_not_open": "Requested job is missing or no longer open.",
    "job_text_missing": "Requested job is missing description text.",
    "job_text_empty": "Requested job has empty description text.",
    "input_changed": "Candidate or job inputs changed since the screening run was requested.",
    "worker_unavailable": "Required Stage B screening assets are unavailable.",
    "screening_failed": "Screening execution failed to complete.",
}


def _safe_msg(code: str) -> str:
    return _SAFE_ERRORS.get(code, "Screening run failed.")


class _LeaseLost(RuntimeError):
    """Stop this execution when its claim can no longer authorize writes."""


class ScreeningWorker:
    """Single-process screening worker with fenced claims and periodic heartbeat."""

    def __init__(
        self,
        storage: ScreeningStorage,
        config: ScreeningConfig,
        engine: LiveScreeningEngine | None = None,
    ):
        self.storage = storage
        self.config = config
        self.engine = engine or LiveScreeningEngine(config)

    def publish_heartbeat(self) -> dict:
        caps = self.engine.preflight()
        self.storage.write_heartbeat(caps)
        return caps

    def process_next_run(self) -> dict | None:
        """Expire stale leases, publish heartbeat, and claim/execute at most one run."""
        self.storage.expire_stale_leases()
        self.publish_heartbeat()
        run = self.storage.claim_next_run(lease_seconds=self.config.lease_seconds)
        if run is None:
            return None
        return self._execute_claimed_run(run)

    def _execute_claimed_run(self, run: dict) -> dict:
        run_id = run["_id"]
        claim_token = run["claim_token"]
        cand_uid = run["candidate_user_id"]
        job_id = run["job_id"]

        # Background heartbeat refresher while inference runs
        stop_hb = threading.Event()
        lease_lost = threading.Event()
        hb_interval = max(5.0, min(25.0, float(self.config.heartbeat_interval_seconds)))

        def _hb_loop():
            while not stop_hb.wait(hb_interval):
                try:
                    renewed = self.storage.renew_lease(
                        run_id, claim_token, lease_seconds=self.config.lease_seconds
                    )
                    if not renewed:
                        lease_lost.set()
                        return
                except Exception:
                    # Without a successful fenced renewal, do not authorize
                    # additional expensive agent work at the next callback.
                    lease_lost.set()
                    logger.warning(
                        "Lease renewal failed for screening run %s", run_id, exc_info=True
                    )
                    return
                try:
                    self.publish_heartbeat()
                except Exception:
                    logger.debug("Heartbeat refresh failed", exc_info=True)

        hb_thread = threading.Thread(target=_hb_loop, daemon=True)
        hb_thread.start()

        try:
            # 1. Load current candidate & job sources
            profile = self.storage.get_candidate_profile(cand_uid)
            resume = None
            if profile is not None:
                primary_id = (profile.get("career") or {}).get("resumeId")
                if primary_id:
                    resume = self.storage.get_owned_active_resume(cand_uid, str(primary_id))
            try:
                candidate_source = build_candidate_source(profile, resume)
            except SourceUnavailable as exc:
                self.storage.mark_terminal(
                    run_id,
                    claim_token,
                    status="failed",
                    error={"code": exc.code, "message": _safe_msg(exc.code)},
                )
                return {"run_id": str(run_id), "status": "failed", "error_code": exc.code}

            job_doc = self.storage.get_open_job(job_id)
            if job_doc is None:
                self.storage.mark_terminal(
                    run_id,
                    claim_token,
                    status="failed",
                    error={"code": "job_not_open", "message": _safe_msg("job_not_open")},
                )
                return {"run_id": str(run_id), "status": "failed", "error_code": "job_not_open"}

            try:
                job_source = build_job_source(job_doc)
            except SourceUnavailable as exc:
                self.storage.mark_terminal(
                    run_id,
                    claim_token,
                    status="failed",
                    error={"code": exc.code, "message": _safe_msg(exc.code)},
                )
                return {"run_id": str(run_id), "status": "failed", "error_code": exc.code}

            # 2. Verify request-time revisions still match
            if (
                run.get("candidate_revision")
                and candidate_source["revision"] != run["candidate_revision"]
            ) or (run.get("job_revision") and job_source["revision"] != run["job_revision"]):
                self.storage.mark_terminal(
                    run_id,
                    claim_token,
                    status="failed",
                    error={"code": "input_changed", "message": _safe_msg("input_changed")},
                )
                return {"run_id": str(run_id), "status": "failed", "error_code": "input_changed"}

            # 3. Check Stage B preflight
            caps = self.engine.preflight()
            if caps["stages"]["B"]["status"] != "ready":
                self.storage.mark_terminal(
                    run_id,
                    claim_token,
                    status="failed",
                    error={
                        "code": "worker_unavailable",
                        "message": _safe_msg("worker_unavailable"),
                    },
                )
                return {
                    "run_id": str(run_id),
                    "status": "failed",
                    "error_code": "worker_unavailable",
                }

            # 4. Run live screening with fenced progress updates
            if lease_lost.is_set():
                raise _LeaseLost()
            prev_cb = self.engine.progress_callback

            def _on_progress(p: dict):
                if lease_lost.is_set():
                    raise _LeaseLost()
                saved = self.storage.update_progress(
                    run_id, claim_token, p, lease_seconds=self.config.lease_seconds
                )
                if not saved:
                    lease_lost.set()
                    raise _LeaseLost()

            self.engine.progress_callback = _on_progress
            try:
                result = self.engine.screen_pair(
                    candidate_source,
                    job_source,
                    job_title=job_doc.get("title") or "",
                    trace_id=str(run_id),
                )
            finally:
                self.engine.progress_callback = prev_cb

            if lease_lost.is_set():
                raise _LeaseLost()

            # 5. Determine done vs partial (never advertise partial as done)
            configs = result["configurations"]
            any_unavailable = any(configs[c]["status"] == "unavailable" for c in CONFIGURATIONS)
            terminal_status = "partial" if any_unavailable else "done"

            saved = self.storage.mark_terminal(
                run_id, claim_token, status=terminal_status, result=result, error=None
            )
            if not saved:
                logger.warning("Lost fencing lease for screening run %s", run_id)
                return {"run_id": str(run_id), "status": "lease_lost"}
            return {
                "run_id": str(run_id),
                "status": terminal_status,
                "stages": result["stages"],
                "configurations": result["configurations"],
            }
        except _LeaseLost:
            logger.warning("Lost fencing lease for screening run %s", run_id)
            return {"run_id": str(run_id), "status": "lease_lost"}
        except Exception:
            logger.exception("Screening execution failed for run %s", run_id)
            self.storage.mark_terminal(
                run_id,
                claim_token,
                status="failed",
                error={"code": "screening_failed", "message": _safe_msg("screening_failed")},
            )
            return {"run_id": str(run_id), "status": "failed", "error_code": "screening_failed"}
        finally:
            stop_hb.set()
            hb_thread.join(timeout=1.0)
