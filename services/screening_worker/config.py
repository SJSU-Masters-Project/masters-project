"""Environment and CLI configuration for the isolated screening worker.

No personal absolute paths or credentials are hardcoded here.
"""

import os
from dataclasses import dataclass


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ScreeningConfig:
    mongodb_uri: str = "mongodb://127.0.0.1:27017"
    mongodb_database: str = "careers"
    esco_dir: str | None = None
    tagger_dir: str | None = None
    minilm_path: str | None = None
    hf_cache_dir: str | None = None
    knowledge_db: str | None = None
    llm_base_url: str | None = None
    llm_model: str | None = None
    llm_api_key: str | None = None
    max_calls_per_run: int = 32
    llm_timeout_seconds: float = 60.0
    device: str = "cpu"
    local_files_only: bool = True
    poll_interval_seconds: float = 2.0
    heartbeat_interval_seconds: float = 25.0
    lease_seconds: int = 900
    torch_num_threads: int = 2
    batch_size: int = 64

    @classmethod
    def from_env(cls) -> "ScreeningConfig":
        return cls(
            mongodb_uri=os.environ.get("MONGODB_URI", "mongodb://127.0.0.1:27017"),
            mongodb_database=os.environ.get("MONGODB_DATABASE", "careers"),
            esco_dir=os.environ.get("SCREENING_ESCO_DIR") or None,
            tagger_dir=os.environ.get("SCREENING_TAGGER_DIR") or None,
            minilm_path=os.environ.get("SCREENING_MINILM_PATH") or None,
            hf_cache_dir=os.environ.get("HF_HUB_CACHE") or None,
            knowledge_db=os.environ.get("SCREENING_KNOWLEDGE_DB") or None,
            llm_base_url=os.environ.get("SCREENING_LLM_BASE_URL") or None,
            llm_model=os.environ.get("SCREENING_LLM_MODEL") or None,
            llm_api_key=os.environ.get("SCREENING_LLM_API_KEY") or None,
            max_calls_per_run=int(os.environ.get("SCREENING_MAX_CALLS_PER_RUN", "32")),
            llm_timeout_seconds=float(os.environ.get("SCREENING_LLM_TIMEOUT_SECONDS", "60")),
            device=os.environ.get("SCREENING_DEVICE", "cpu"),
            local_files_only=_env_bool("SCREENING_LOCAL_FILES_ONLY", True),
            poll_interval_seconds=float(os.environ.get("SCREENING_POLL_INTERVAL", "2.0")),
            heartbeat_interval_seconds=float(
                os.environ.get("SCREENING_HEARTBEAT_INTERVAL", "25.0")
            ),
            lease_seconds=int(os.environ.get("SCREENING_LEASE_SECONDS", "900")),
            torch_num_threads=int(os.environ.get("SCREENING_TORCH_THREADS", "2")),
            batch_size=int(os.environ.get("SCREENING_BATCH_SIZE", "64")),
        )
