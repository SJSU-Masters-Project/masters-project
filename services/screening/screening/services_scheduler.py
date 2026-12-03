"""The services scheduler: run-document duties on the team services host, under its own database user.

    python -m screening.services_scheduler

Every minute it marks `failed` the scorer, allocation and audit runs whose task is no longer running, and creates
a version's fairness run once its re-processing has ended: when every open application re-processed at that
version has a current evaluation at the version for its current `screen_revision`, or is `cannot_screen`, or
belongs to a job without saved requirements. Applications made later do not hold it up. A run is keyed on the
version and its `reprocessed_at`, so a rollback gets its own. Past 6 hours of waiting it raises an alarm; a version
retired before its run is created gets none.
"""
import logging
import signal
import threading
from datetime import UTC, datetime, timedelta

from screening import metrics
from screening import queue as q

log = logging.getLogger("screening.services_scheduler")
RUNS = ("score_runs", "allocation_rounds", "audit_runs")
FAIRNESS_WAIT_ALARM = timedelta(hours=6)


def fail_abandoned_runs(db):
    """Runs still `running` whose task has ended, died or vanished are marked `failed`."""
    failed = 0
    for coll in RUNS:
        for run in db[coll].find({"status": "running"}, {"task_id": 1}):
            task = run.get("task_id") and db.tasks.find_one({"_id": run["task_id"]}, {"status": 1})
            if task is None or task["status"] not in ("queued", "running"):
                failed += db[coll].update_one({"_id": run["_id"], "status": "running"},
                                              {"$set": {"status": "failed", "failed_at": datetime.now(UTC)}}
                                              ).modified_count
    return failed


def _settled(db, app, version):
    if app.get("screening_status") == "cannot_screen":
        return True
    if not app.get("requirements_version"):
        return True  # the job has no saved requirements: its screen waits for them, not for this version
    ev = app.get("current_evaluation_id") and db.match_evaluations.find_one(
        {"_id": app["current_evaluation_id"]}, {"pipeline_version": 1, "screen_revision": 1})
    return bool(ev and ev["pipeline_version"] == version and ev["screen_revision"] == app["screen_revision"])


def create_fairness_runs(db, now=None):
    """Create the fairness run of the active version once its re-screening has settled. Returns the runs made."""
    now, made = now or datetime.now(UTC), []
    v = db.pipeline_versions.find_one({"active": True, "reprocessed_at": {"$ne": None}},
                                      {"version": 1, "reprocessed_at": 1})
    if v is None:
        return made
    key = {"kind": "fairness", "pipeline_version": v["version"], "reprocessed_at": v["reprocessed_at"]}
    if db.audit_runs.find_one(key, {"_id": 1}):
        return made
    open_jobs = {j["_id"] for j in db.jobs.find({"status": "open"}, {"_id": 1})}
    waiting = [a["_id"] for a in db.applications.find(
        {"reprocess_version": v["version"], "status": {"$ne": "withdrawn"},
         "screening_status": {"$ne": "resume_removed"}})
               if a["job_id"] in open_jobs and not _settled(db, a, v["version"])]
    if waiting:
        if now - v["reprocessed_at"] > FAIRNESS_WAIT_ALARM:
            metrics.emit("fairness_wait_too_long", 1)
        return made

    def txn(session):
        if db.audit_runs.find_one(key, {"_id": 1}, session=session):
            return None
        cur = db.pipeline_versions.find_one({"version": v["version"]}, {"active": 1}, session=session)
        if not cur or not cur.get("active"):
            return None
        run_id = db.audit_runs.insert_one({**key, "status": "queued", "created_at": now},
                                          session=session).inserted_id
        db.tasks.update_one({"kind": "audit.run", "key": str(run_id)},
                            {"$setOnInsert": {"kind": "audit.run", "key": str(run_id), "status": "queued",
                                              "priority": 1, "attempts": 0, "run_after": now, "created_at": now,
                                              "updated_at": now, "pipeline_version": None}},
                            upsert=True, session=session)
        return run_id

    run_id = q.transaction(db, txn)
    if run_id:
        made.append(run_id)
        log.info("fairness run %s for %s", run_id, v["version"])
    return made


def main():
    from screening.settings import database
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    db, stopping = database(), threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    while not stopping.is_set():
        failed = fail_abandoned_runs(db)
        create_fairness_runs(db)
        metrics.emit("services_scheduler_heartbeat", 1)
        if failed:
            log.info("marked %d abandoned runs failed", failed)
        stopping.wait(60)


if __name__ == "__main__":
    main()
