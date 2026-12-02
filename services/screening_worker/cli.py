"""CLI entrypoint for the isolated live screening worker."""

import argparse
import json
import logging
import signal
import time
from dataclasses import replace

from services.screening_worker.config import ScreeningConfig
from services.screening_worker.engine import LiveScreeningEngine
from services.screening_worker.runner import ScreeningWorker
from services.screening_worker.storage import ScreeningStorage, connect_database


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="screening-worker",
        description="Isolated live B/U/T candidate-job screening worker.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Process at most one run and exit.")
    mode.add_argument("--drain", action="store_true", help="Drain all queued runs and exit.")
    mode.add_argument(
        "--preflight-only",
        action="store_true",
        help="Print safe preflight capabilities JSON and exit.",
    )
    parser.add_argument("--poll-interval", type=float, default=None)
    parser.add_argument("--heartbeat-interval", type=float, default=None)
    parser.add_argument("--mongo-uri", type=str, default=None)
    parser.add_argument("--mongo-db", type=str, default=None)
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    config = ScreeningConfig.from_env()
    overrides = {}
    if args.mongo_uri is not None:
        overrides["mongodb_uri"] = args.mongo_uri
    if args.mongo_db is not None:
        overrides["mongodb_database"] = args.mongo_db
    if args.poll_interval is not None:
        overrides["poll_interval_seconds"] = args.poll_interval
    if args.heartbeat_interval is not None:
        overrides["heartbeat_interval_seconds"] = args.heartbeat_interval
    if overrides:
        config = replace(config, **overrides)

    engine = LiveScreeningEngine(config)
    if args.preflight_only:
        print(json.dumps(engine.preflight(), indent=2), flush=True)
        return 0

    client, db = connect_database(config.mongodb_uri, config.mongodb_database)
    storage = ScreeningStorage(db)
    worker = ScreeningWorker(storage, config, engine=engine)

    stop_requested = False

    def _stop(_sig, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    try:
        if args.once:
            res = worker.process_next_run()
            print(json.dumps(res or {"status": "idle"}), flush=True)
            return 0

        if args.drain:
            processed = 0
            while not stop_requested:
                res = worker.process_next_run()
                if res is None:
                    break
                processed += 1
                print(json.dumps(res), flush=True)
            if processed == 0:
                print(json.dumps({"status": "idle"}), flush=True)
            return 0

        last_hb = 0.0
        while not stop_requested:
            now = time.monotonic()
            if now - last_hb >= config.heartbeat_interval_seconds:
                worker.publish_heartbeat()
                last_hb = now
            res = worker.process_next_run()
            if res is not None:
                print(json.dumps(res), flush=True)
                last_hb = time.monotonic()
            else:
                time.sleep(config.poll_interval_seconds)
        return 0
    finally:
        client.close()
