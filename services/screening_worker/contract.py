"""Portable bridge to stdlib-only matching.v1 and screening.v1 contracts."""

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from api.matching_contract import (  # noqa: E402, F401
    SourceUnavailable,
    build_candidate_source,
    build_job_source,
    text_hash,
    validate_evidence,
)
from api.screening_contract import (  # noqa: E402, F401
    CONFIG_ORIGINS,
    CONFIG_STAGES,
    CONFIGURATIONS,
    OMEGA,
    SCHEMA_VERSION,
    THRESHOLD,
    configuration_result,
    validate_screening_result,
)
