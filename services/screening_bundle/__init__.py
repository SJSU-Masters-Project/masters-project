"""Frozen run-bundle adapter (replay only). See ``reader`` for guarantees."""

from services.screening_bundle.reader import (
    CONFIGS,
    EXECUTION_MODE,
    ROLE_PINS,
    THRESHOLD,
    BundleError,
    BundleIntegrityError,
    FrozenBundle,
    FrozenPair,
    FrozenRun,
    config_entry,
)

__all__ = [
    "CONFIGS",
    "EXECUTION_MODE",
    "ROLE_PINS",
    "THRESHOLD",
    "BundleError",
    "BundleIntegrityError",
    "FrozenBundle",
    "FrozenPair",
    "FrozenRun",
    "config_entry",
]
