"""The screening worker: leases tasks of the kinds it handles at the pipeline version it implements, renews its
lease while working, runs the scheduler sweep every minute, and reports progress to the systemd watchdog.

    SCREENING_VERSION=v1-off python -m screening.worker

At start it activates its version if an activation was requested; it leases nothing while its
version is neither active nor requested. For a version with its agents on, it leases `resume.resolve` only while
the version's knowledge snapshot checks out, and LLM work only while the pinned endpoint does.

Settings (screening.settings): MONGODB_URI, KNOWLEDGE_URI, OPENROUTER_API_KEY, LLM_URL (each may instead be read
from an SSM parameter named by the same variable with `_PARAMETER` appended).
"""
import logging
import os
import signal
import socket
import threading
import time

from screening import metrics, versions
from screening import queue as q
from screening.knowledge.search import SearchOutage
from screening.llm import BudgetStop, Outage

log = logging.getLogger("screening.worker")
POLL_SECONDS = 2
SWEEP_SECONDS = 60
SNAPSHOT_CHECK_SECONDS = 300
BUDGET_PAUSE_SECONDS = 900
WATCHDOG_STALE_SECONDS = 300
BASE_KINDS = ["resume.extract", "job.process", "job.requirements_apply", "version.reprocess"]
LLM_KINDS = ["resume.resolve", "application.screen"]


class Worker:
    def __init__(self, db, version, models, knowledge_db=None):
        self.db, self.version, self.models, self.knowledge_db = db, version, models, knowledge_db
        if hasattr(models.gateway, "db"):  # every LLM call writes its llm_calls row to this database
            models.gateway.db = db
        self.stopping = models.stopping
        self.progress = time.monotonic()
        self.current = None
        self._snapshot = (None, 0.0)  # (reason it fails or None, when checked)
        self._paused_until = 0.0

    def mark_progress(self):
        self.progress = time.monotonic()

    # what may be leased ----------------------------------------------------------------------------------------

    def snapshot_problem(self):
        pins = self.models.version.get("knowledge")
        if not pins:
            return "the version pins no knowledge snapshot"
        reason, at = self._snapshot
        if time.monotonic() - at > SNAPSHOT_CHECK_SECONDS or at == 0.0:
            from screening.knowledge.search import check_snapshot
            try:
                reason = check_snapshot(self.knowledge_db, pins)
            except Exception as e:  # the knowledge cluster unreachable counts as a failed check
                reason = f"knowledge check failed: {type(e).__name__}"
            self._snapshot = (reason, time.monotonic())
        return reason

    def endpoint_problem(self):
        if time.monotonic() < self._paused_until:
            return "LLM work paused after a budget stop"
        try:
            self.models.gateway.check_endpoint()
        except Outage as e:
            return str(e)
        return None

    def kinds(self):
        if not self.models.agents:
            return BASE_KINDS + LLM_KINDS
        kinds = list(BASE_KINDS)
        llm = self.endpoint_problem()
        if llm:
            metrics.emit("llm_endpoint_failing", 1, reason=llm)
            return kinds
        kinds.append("application.screen")
        knowledge = self.snapshot_problem()
        if knowledge:
            metrics.emit("knowledge_snapshot_failing", 1, reason=knowledge)
        else:
            kinds.append("resume.resolve")
        return kinds

    # the loop --------------------------------------------------------------------------------------------------

    def _renew_loop(self):
        while not self.stopping.wait(120):
            task = self.current
            if task is not None and not q.renew(self.db, task):
                log.warning("lease for task %s could not be renewed", task["_id"])

    def _watchdog_loop(self):
        addr = os.environ.get("NOTIFY_SOCKET")
        sock = target = None
        if addr:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            target = "\0" + addr[1:] if addr.startswith("@") else addr
            sock.sendto(b"READY=1", target)
        while not self.stopping.wait(30):
            if time.monotonic() - self.progress < WATCHDOG_STALE_SECONDS:  # a hung loop stops the pings
                metrics.emit("heartbeat", 1, version=self.version)
                if sock:
                    sock.sendto(b"WATCHDOG=1", target)

    def run_one(self):
        task = q.lease(self.db, self.kinds(), self.version)
        self.mark_progress()
        if task is None:
            return False
        if q.cancel_if_owner_gone(self.db, task):
            return True
        self.current = task
        gateway = self.models.gateway
        if hasattr(gateway, "context"):
            gateway.context = {"task_id": task["_id"], "pipeline_version": task["pipeline_version"]}
        start = time.monotonic()
        try:
            from screening.handlers import HANDLERS
            outcome = HANDLERS[task["kind"]](self.db, task, self.models)
            log.info("task %s %s: %s", task["kind"], task["_id"], outcome)
            metrics.emit("task_seconds", round(time.monotonic() - start, 3), kind=task["kind"])
        except BudgetStop as e:
            self._paused_until = time.monotonic() + BUDGET_PAUSE_SECONDS
            metrics.emit("llm_budget_stop", 1)
            log.error("task %s %s: %s; LLM work paused", task["kind"], task["_id"], e)
            q.outage(self.db, task, str(e))
        except (Outage, SearchOutage) as e:  # queue rule 9: back in 5 minutes, attempt taken back
            metrics.emit("dependency_outage", 1, kind=task["kind"], dependency=type(e).__name__)
            log.warning("task %s %s: dependency outage: %s", task["kind"], task["_id"], e)
            q.outage(self.db, task, f"{type(e).__name__}: {e}")
        except Exception as e:  # back with backoff, or dead after five failures
            log.exception("task %s %s failed", task["kind"], task["_id"])
            q.fail(self.db, task, f"{type(e).__name__}: {e}")
        finally:
            self.current = None
            self.mark_progress()
        return True

    def version_ready(self):
        active = q.active_version(self.db)
        if active == self.version:
            return True
        metrics.emit("worker_version_inactive", 1, version=self.version, active=active)
        log.error("version %s is not active (active: %s); leasing nothing", self.version, active)
        return False

    def hourly(self):
        """The LLM key's remaining credit and age, for their alarms."""
        import os
        from datetime import UTC, datetime
        if not self.models.agents:
            return
        try:
            remaining = self.models.gateway.credit_remaining()
            if remaining is not None:
                metrics.emit("openrouter_credit_remaining", remaining)
        except Outage as e:
            log.warning("could not read the key's credit: %s", e)
        parameter = os.environ.get("OPENROUTER_API_KEY_PARAMETER")
        if parameter:
            import boto3
            changed = boto3.client("ssm").get_parameter(Name=parameter)["Parameter"]["LastModifiedDate"]
            metrics.emit("key_age_days", (datetime.now(UTC) - changed).days)

    def nightly(self):
        """Once a day: retention clean-up and yesterday's drift signals."""
        from datetime import UTC, datetime, timedelta

        from screening import drift, retention
        removed = retention.nightly(self.db)
        breaches = drift.record_day(self.db, (datetime.now(UTC) - timedelta(days=1)).date())
        log.info("nightly clean-up %s; drift breaches %s", removed, breaches)

    def run(self):
        threading.Thread(target=self._renew_loop, daemon=True).start()
        threading.Thread(target=self._watchdog_loop, daemon=True).start()
        last_sweep = last_night = last_hour = 0.0
        while not self.stopping.is_set():
            if time.monotonic() - last_hour >= 3600:
                self.hourly()
                last_hour = time.monotonic()
            if time.monotonic() - last_night >= 24 * 3600:
                self.nightly()
                last_night = time.monotonic()
            if time.monotonic() - last_sweep >= SWEEP_SECONDS:
                counts = q.sweep(self.db)
                metrics.queue_state(self.db)
                last_sweep = time.monotonic()
                log.info("sweep %s", counts)
                if not self.version_ready():
                    self.mark_progress()
                    self.stopping.wait(SWEEP_SECONDS)
                    last_sweep = 0.0
                    continue
            if not self.run_one():
                self.stopping.wait(POLL_SECONDS)


def load_models(version=None, device=None, knowledge_db=None, gateway=None):
    """The models for one pipeline version record (agents on or off). `gateway` replaces the configured one."""
    from screening.assets import check_esco, esco_occupations, esco_skills
    from screening.esco_graph import EscoGraph
    from screening.extract import Tagger
    from screening.handlers import Models
    from screening.link import Linker
    from screening.llm import Gateway, Unavailable
    from screening.mechanisms import Inferrer, TermResolver
    from screening.settings import secret

    version = version or {"agents": False}
    from screening.versions import check_prompts
    check_prompts(version)
    check_esco()
    esco = esco_skills()
    labels = dict(zip(esco.uri, esco.preferred_label))
    linker = Linker(device=device)
    occ = esco_occupations()
    thresholds = version.get("thresholds") or {}
    occupations = Linker(occ.uri.tolist(), [" ".join([p, *a, d]) for p, a, d in
                                            zip(occ.preferred_label, occ.alt_labels, occ.description)],
                         device=device, threshold=thresholds.get("occupation", 0.55))
    taggers = [Tagger("skill_tagger", device), Tagger("knowledge_tagger", device)]
    retrieval = version.get("retrieval") or {}
    if version.get("agents"):
        from screening.knowledge.search import KnowledgeSearch
        gateway = gateway or Gateway(version["llm"], key=secret("OPENROUTER_API_KEY"), url=secret("LLM_URL"))
        search = KnowledgeSearch(knowledge_db[version["knowledge"]["collection"]], linker.encode)
        resolver = TermResolver(linker, esco, gateway, search, k=retrieval.get("passages", 3),
                                candidates=retrieval.get("term_candidates", 5),
                                placement_floor=thresholds.get("placement", 0.45),
                                passage_candidates=retrieval.get("passage_candidates", 3))
        inferrer = Inferrer(EscoGraph(), gateway)
    else:
        gateway = Unavailable()
        resolver = TermResolver(linker, esco, gateway, None)  # only its exact-label shortcut is used
        inferrer = None
    return Models(taggers, linker, labels, version=version, resolver=resolver, inferrer=inferrer, gateway=gateway,
                  occupations=occupations)


def main():
    from screening.settings import database, knowledge_database
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    db = database()
    q.ensure_indexes(db)
    from screening import retention
    retention.ensure_indexes(db)
    version_id = os.environ.get("SCREENING_VERSION", "v1-off")
    versions.activate_on_start(db, version_id)
    record = db.pipeline_versions.find_one({"version": version_id}) or versions.load(version_id)
    knowledge_db = knowledge_database() if record.get("agents") else None
    models = load_models(record, knowledge_db=knowledge_db)
    worker = Worker(db, version_id, models, knowledge_db)
    signal.signal(signal.SIGTERM, lambda *_: worker.stopping.set())  # finish or stop at a batch boundary
    log.info("worker ready at version %s (agents %s)", version_id, "on" if models.agents else "off")
    worker.run()


if __name__ == "__main__":
    main()
