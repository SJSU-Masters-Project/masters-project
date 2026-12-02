"""The screening worker: leases tasks of the kinds it handles at the pipeline version it implements, renews its
lease while working, runs the scheduler sweep every minute, and reports progress to the systemd watchdog.

    SCREENING_VERSION=v1-off python -m screening.worker
"""
import logging
import os
import signal
import socket
import threading
import time

from screening import queue as q
from screening.assets import check_esco, esco_skills
from screening.extract import Tagger
from screening.handlers import HANDLERS, Models
from screening.link import Linker
from screening.mechanisms import TermResolver
from screening.settings import database

log = logging.getLogger("screening.worker")
POLL_SECONDS = 2
SWEEP_SECONDS = 60
WATCHDOG_STALE_SECONDS = 300


class Worker:
    def __init__(self, db, version, models):
        self.db, self.version, self.models = db, version, models
        self.stopping = threading.Event()
        self.progress = time.monotonic()
        self.current = None

    def mark_progress(self):
        self.progress = time.monotonic()

    def _renew_loop(self):
        while not self.stopping.wait(120):
            task = self.current
            if task is not None and not q.renew(self.db, task):
                log.warning("lease for task %s could not be renewed", task["_id"])

    def _watchdog_loop(self):
        addr = os.environ.get("NOTIFY_SOCKET")
        if not addr:
            return
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        target = "\0" + addr[1:] if addr.startswith("@") else addr
        sock.sendto(b"READY=1", target)
        while not self.stopping.wait(30):
            if time.monotonic() - self.progress < WATCHDOG_STALE_SECONDS:  # a hung loop stops the pings
                sock.sendto(b"WATCHDOG=1", target)

    def run_one(self):
        task = q.lease(self.db, list(HANDLERS), self.version)
        self.mark_progress()
        if task is None:
            return False
        if q.cancel_if_owner_gone(self.db, task):
            return True
        self.current = task
        try:
            outcome = HANDLERS[task["kind"]](self.db, task, self.models)
            log.info("task %s %s: %s", task["kind"], task["_id"], outcome)
        except Exception as e:  # the task goes back with backoff, or dead after five failures
            log.exception("task %s %s failed", task["kind"], task["_id"])
            q.fail(self.db, task, f"{type(e).__name__}: {e}")
        finally:
            self.current = None
            self.mark_progress()
        return True

    def run(self):
        threading.Thread(target=self._renew_loop, daemon=True).start()
        threading.Thread(target=self._watchdog_loop, daemon=True).start()
        last_sweep = 0.0
        while not self.stopping.is_set():
            if time.monotonic() - last_sweep >= SWEEP_SECONDS:
                q.sweep(self.db)
                last_sweep = time.monotonic()
            if not self.run_one():
                self.stopping.wait(POLL_SECONDS)


def load_models(device=None):
    check_esco()
    esco = esco_skills()
    labels = dict(zip(esco.uri, esco.preferred_label))
    linker = Linker(device=device)
    models = Models([Tagger("skill_tagger", device), Tagger("knowledge_tagger", device)], linker, labels)
    models.resolver = TermResolver(linker, esco, None, None)  # its exact-label shortcut; agents come later
    return models


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    db = database()
    q.ensure_indexes(db)
    version = os.environ.get("SCREENING_VERSION", "v1-off")
    worker = Worker(db, version, load_models())
    signal.signal(signal.SIGTERM, lambda *_: worker.stopping.set())  # finish the current task, then stop
    log.info("worker ready at version %s", version)
    worker.run()


if __name__ == "__main__":
    main()
