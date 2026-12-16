"""Sync listings from employers' public job boards into ``external_jobs`` (api/external_jobs.py).

Run every few hours by the careers-jobs-sync systemd timer. ``--board source:board[:Company]``
limits the run to the given boards (a board not in the list can be tried this way); ``--dry-run``
fetches and parses without writing and prints sample locations, to check a board before adding it.
"""

import json
import logging

from django.core.management.base import BaseCommand, CommandError

from api import external_jobs


class Command(BaseCommand):
    help = "Sync job listings from employers' public job boards."

    def add_arguments(self, parser):
        parser.add_argument(
            "--board", action="append", default=[], metavar="SOURCE:BOARD[:COMPANY]"
        )
        parser.add_argument("--dry-run", action="store_true")

    def handle(self, *args, **options):
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
        boards = external_jobs.load_boards()
        if options["board"]:
            known = {(b["source"], b["board"]): b for b in boards}
            boards = []
            for spec in options["board"]:
                source, _, rest = spec.partition(":")
                board, _, company = rest.partition(":")
                boards.append(
                    known.get((source, board))
                    or {"source": source, "board": board, "company": company or board}
                )

        if options["dry_run"]:
            for entry in boards:
                self._dry_run(entry)
            return

        summary = external_jobs.sync(boards, full_run=not options["board"])
        self.stdout.write(json.dumps(summary))
        if summary["boards"] and summary["failed"] == summary["boards"]:
            raise CommandError("every board failed")

    def _dry_run(self, entry):
        name = f"{entry['source']}:{entry['board']}"
        try:
            data = external_jobs.fetch_board(entry["source"], entry["board"])
            kept = external_jobs.board_listings(entry, fetch=lambda *_: data)
        except Exception as e:  # noqa: BLE001
            self.stdout.write(f"{name}: FAILED {e}")
            return
        kept_locs = {k["location"] or "(none)" for k in kept}
        dropped = sorted(
            {
                external_jobs._clean(loc, 200) or "(none)"
                for loc in _raw_locations(entry["source"], data)
            }
            - kept_locs
        )
        self.stdout.write(
            f"{name}: {len(kept)} US listings kept\n  kept: {sorted(kept_locs)[:10]}\n"
            f"  dropped: {dropped[:10]}"
        )


def _raw_locations(source, data) -> list:
    if source == "lever":
        return [(p.get("categories") or {}).get("location") for p in data]
    jobs = data.get("jobs", [])
    if source == "greenhouse":
        return [(j.get("location") or {}).get("name") for j in jobs]
    return [j.get("location") for j in jobs]
