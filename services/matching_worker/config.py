"""Worker runtime configuration via environment variables and CLI flags.

No personal absolute paths or credentials are hardcoded here.
"""

import os
from dataclasses import dataclass

from services.matching_worker.contract import DEFAULT_SCORING_CONFIG


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class WorkerConfig:
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "careers"
    poll_interval_seconds: float = 2.0
    max_seq_length: int = int(DEFAULT_SCORING_CONFIG["max_seq_length"])
    max_chars: int = int(DEFAULT_SCORING_CONFIG["max_chars"])
    normalize_embeddings: bool = bool(DEFAULT_SCORING_CONFIG["normalize_embeddings"])
    device: str = "cpu"
    local_files_only: bool = True
    hf_cache_dir: str | None = None
    minilm_model_path: str | None = None
    batch_size: int = 32
    torch_num_threads: int = 2
    # Optional P1 GNN configuration (never enabled silently unless configured)
    gnn_checkpoint_path: str | None = None
    gnn_esco_path: str | None = None
    gnn_tagger_dir: str | None = None
    gnn_explainer_epochs: int = 60
    # Optional listwise-distilled ModernBERT cross-encoder configuration
    modernbert_checkpoint_path: str | None = None
    modernbert_max_length: int = 1024
    modernbert_batch_size: int = 8
    modernbert_device: str | None = None

    @classmethod
    def from_env(cls) -> "WorkerConfig":
        return cls(
            mongodb_uri=os.environ.get("MONGODB_URI", "mongodb://localhost:27017"),
            mongodb_database=os.environ.get("MONGODB_DATABASE", "careers"),
            poll_interval_seconds=float(os.environ.get("MATCHING_POLL_INTERVAL", "2.0")),
            max_seq_length=int(
                os.environ.get("MATCHING_MAX_SEQ_LENGTH", DEFAULT_SCORING_CONFIG["max_seq_length"])
            ),
            max_chars=int(
                os.environ.get("MATCHING_MAX_CHARS", DEFAULT_SCORING_CONFIG["max_chars"])
            ),
            normalize_embeddings=_env_bool(
                "MATCHING_NORMALIZE_EMBEDDINGS",
                bool(DEFAULT_SCORING_CONFIG["normalize_embeddings"]),
            ),
            device=os.environ.get("MATCHING_DEVICE", "cpu"),
            local_files_only=_env_bool("MATCHING_LOCAL_FILES_ONLY", True),
            hf_cache_dir=os.environ.get("HF_HUB_CACHE") or None,
            minilm_model_path=os.environ.get("MATCHING_MINILM_PATH") or None,
            batch_size=int(os.environ.get("MATCHING_BATCH_SIZE", "32")),
            torch_num_threads=int(os.environ.get("MATCHING_TORCH_THREADS", "2")),
            gnn_checkpoint_path=os.environ.get("MATCHING_GNN_CHECKPOINT") or None,
            gnn_esco_path=os.environ.get("MATCHING_GNN_ESCO_PATH") or None,
            gnn_tagger_dir=os.environ.get("MATCHING_GNN_TAGGER_DIR") or None,
            gnn_explainer_epochs=int(os.environ.get("MATCHING_GNN_EXPLAINER_EPOCHS", "60")),
            modernbert_checkpoint_path=os.environ.get("MATCHING_MODERNBERT_CHECKPOINT") or None,
            modernbert_max_length=int(os.environ.get("MATCHING_MODERNBERT_MAX_LENGTH", "1024")),
            modernbert_batch_size=int(os.environ.get("MATCHING_MODERNBERT_BATCH_SIZE", "8")),
            modernbert_device=os.environ.get("MATCHING_MODERNBERT_DEVICE") or None,
        )

    def scoring_config_dict(self) -> dict:
        return {
            "max_seq_length": self.max_seq_length,
            "max_chars": self.max_chars,
            "normalize_embeddings": self.normalize_embeddings,
            "device": self.device,
            "local_files_only": self.local_files_only,
        }
