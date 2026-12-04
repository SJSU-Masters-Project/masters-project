"""Portable bridge to the shared stdlib-only matching v1 contract."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from api.matching_contract import (  # noqa: E402, F401
    DEFAULT_MODEL,
    DEFAULT_SCORING_CONFIG,
    MODEL_SPECS,
    MODERNBERT_LISTWISE_MODEL,
    RUN_STATUSES,
    SCHEMA_VERSION,
    SourceUnavailable,
    build_candidate_source,
    build_job_source,
    build_public_candidate_source,
    canonical_json,
    fingerprint,
    job_pool_revision,
    model_metadata,
    public_candidate_pool_revision,
    text_hash,
    validate_evidence,
    validate_explanation_evidence,
)
