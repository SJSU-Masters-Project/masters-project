"""CLI entrypoint for the isolated matching worker."""

import argparse
import json
import logging
import signal
import time
from dataclasses import replace

from services.matching_worker.config import WorkerConfig
from services.matching_worker.runner import MatchingWorker
from services.matching_worker.storage import MatchingStorage, connect_database


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="matching-worker",
        description="Isolated candidate-job matching and evidence worker.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--once",
        action="store_true",
        help="Claim and process at most one requested run, then exit.",
    )
    mode.add_argument(
        "--drain",
        action="store_true",
        help="Process all currently requested runs until queue is empty, then exit.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=None,
        help="Seconds to sleep between idle polls in polling mode.",
    )
    parser.add_argument("--mongo-uri", type=str, default=None, help="MongoDB connection URI.")
    parser.add_argument("--mongo-db", type=str, default=None, help="MongoDB database name.")
    parser.add_argument(
        "--minilm-path",
        type=str,
        default=None,
        help="Optional local path to pinned MiniLM snapshot directory.",
    )
    parser.add_argument(
        "--hf-cache-dir",
        type=str,
        default=None,
        help="Optional HuggingFace hub cache directory.",
    )
    parser.add_argument(
        "--allow-network",
        action="store_true",
        help="Allow HuggingFace Hub network downloads if checkpoint is not cached locally.",
    )
    parser.add_argument(
        "--gnn-checkpoint",
        type=str,
        default=None,
        help="Optional local path to a ResidualScorer/SkillGraphScorer .pt checkpoint (P1).",
    )
    parser.add_argument(
        "--gnn-esco-path",
        type=str,
        default=None,
        help="Optional local path to ESCO skills.jsonl vocabulary (P1).",
    )
    parser.add_argument(
        "--gnn-tagger-dir",
        type=str,
        default=None,
        help="Optional local directory containing JobBERT skill/knowledge taggers (P1).",
    )
    parser.add_argument(
        "--gnn-explainer-epochs",
        type=int,
        default=None,
        help="PyG GNNExplainer optimization epochs per pair (P1).",
    )
    parser.add_argument(
        "--modernbert-checkpoint",
        type=str,
        default=None,
        help="Optional local directory containing the listwise-distilled ModernBERT checkpoint.",
    )
    parser.add_argument(
        "--modernbert-max-length",
        type=int,
        default=None,
        help="Maximum sequence length for ModernBERT pair tokenization (default 1024).",
    )
    parser.add_argument(
        "--modernbert-device",
        type=str,
        default=None,
        help="Torch device for ModernBERT inference (auto, mps, cuda, cpu).",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    config = WorkerConfig.from_env()
    overrides = {}
    if args.mongo_uri is not None:
        overrides["mongodb_uri"] = args.mongo_uri
    if args.mongo_db is not None:
        overrides["mongodb_database"] = args.mongo_db
    if args.poll_interval is not None:
        overrides["poll_interval_seconds"] = args.poll_interval
    if args.minilm_path is not None:
        overrides["minilm_model_path"] = args.minilm_path
    if args.hf_cache_dir is not None:
        overrides["hf_cache_dir"] = args.hf_cache_dir
    if args.allow_network:
        overrides["local_files_only"] = False
    if args.gnn_checkpoint is not None:
        overrides["gnn_checkpoint_path"] = args.gnn_checkpoint
    if args.gnn_esco_path is not None:
        overrides["gnn_esco_path"] = args.gnn_esco_path
    if args.gnn_tagger_dir is not None:
        overrides["gnn_tagger_dir"] = args.gnn_tagger_dir
    if args.gnn_explainer_epochs is not None:
        overrides["gnn_explainer_epochs"] = args.gnn_explainer_epochs
    if args.modernbert_checkpoint is not None:
        overrides["modernbert_checkpoint_path"] = args.modernbert_checkpoint
    if args.modernbert_max_length is not None:
        overrides["modernbert_max_length"] = args.modernbert_max_length
    if args.modernbert_device is not None:
        overrides["modernbert_device"] = args.modernbert_device
    if overrides:
        config = replace(config, **overrides)

    client, db = connect_database(config.mongodb_uri, config.mongodb_database)
    storage = MatchingStorage(db)
    worker = MatchingWorker(storage, config)

    stop_requested = False

    def _handle_signal(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        if args.once:
            result = worker.process_next_run()
            print(json.dumps(result or {"status": "idle"}), flush=True)
            return 0

        if args.drain:
            processed = []
            while not stop_requested:
                result = worker.process_next_run()
                if result is None:
                    break
                processed.append(result)
                print(json.dumps(result), flush=True)
            if not processed:
                print(json.dumps({"status": "idle"}), flush=True)
            return 0

        # Default: simple single-process polling mode
        logging.getLogger("matching_worker").info(
            "Polling %s/%s every %.1fs",
            config.mongodb_uri,
            config.mongodb_database,
            config.poll_interval_seconds,
        )
        while not stop_requested:
            result = worker.process_next_run()
            if result is not None:
                print(json.dumps(result), flush=True)
            else:
                time.sleep(config.poll_interval_seconds)
        return 0
    finally:
        client.close()
