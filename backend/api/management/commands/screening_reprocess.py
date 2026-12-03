"""Queue the re-processing of the active pipeline version (first switch-on in an environment, design
7.5).

    python manage.py screening_reprocess

Refused while SCREENING_ENABLED is off. The worker then re-extracts every primary resume and every
resume used by an open application, proposes requirements for draft and open jobs without frozen
ones, and re-screens open applications."""

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from api import task_queue
from api.mongo import get_database
from api.screening import transaction


class Command(BaseCommand):
    help = "Queue version.reprocess for the active screening pipeline version."

    def handle(self, *args, **options):
        if not settings.SCREENING_ENABLED:
            raise CommandError("screening is off (SCREENING_ENABLED); nothing to re-process")
        db = get_database()
        v = db.pipeline_versions.find_one({"active": True}, {"version": 1})
        if v is None:
            raise CommandError("no active pipeline version; run the worker's bootstrap first")

        def txn(session):
            dead = db.tasks.find_one(
                {"kind": "version.reprocess", "key": v["version"], "status": "dead"},
                {"_id": 1},
                session=session,
            )
            if dead:
                db.tasks.update_one(
                    {"_id": dead["_id"]},
                    {"$set": {"status": "done", "outcome": None}},
                    session=session,
                )
            return task_queue.enqueue(
                db, "version.reprocess", v["version"], session=session, priority=1
            )

        task = transaction(txn)
        self.stdout.write(f"queued version.reprocess for {v['version']} ({task['status']})")
