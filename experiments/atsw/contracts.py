"""Shared protocols and auditable provenance for ATSW.

ATSW = Asymmetric Taxonomy-Substitutability Weighting. Taxonomy features (Agent 1) and
substitutability features (Agent 2) arrive through the two protocols below; this module only
defines their shapes, the configuration and the provenance record. Direction convention:
``s_c`` is the CANDIDATE skill, ``s_r`` the REQUIRED skill, so ``child_to_parent`` means the
candidate holds a more specific skill than the requirement.

Missing information is never invented: an unavailable value stays ``None`` in provenance and
yields zero transfer credit with an explicit ``gated_out_reason``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable

RELATION_TYPES = (
    "exact",
    "child_to_parent",
    "parent_to_child",
    "sibling",
    "occupation_related",
    "oov",
    "distant",
)
UNEVALUATED = "unevaluated"  # provenance only: evidence gate closed before any lookup
PREREQ_TO_ADV = "prereq_to_adv"  # candidate skill is a prerequisite of the (advanced) requirement

TAXONOMY_KEYS = (
    "s_c",
    "s_r",
    "relation_type",
    "mica",
    "ic_c",
    "ic_r",
    "ic_mica",
    "w_tax",
    "w_sym_faith",
    "non_transversal_mask",
    "prereq_relation",
    "s_c_reuse_level",
    "s_r_reuse_level",
)
SUBSTITUTABILITY_KEYS = (
    "s_c",
    "s_r",
    "s_2nd_inc",
    "s_2nd_sym",
    "comp_conj",
    "s_sub_dist",
    "n_or",
    "n_and",
    "s_alt",
    "s_sub",
)


@runtime_checkable
class TaxonomyProvider(Protocol):
    """Agent 1's taxonomy features for one ordered pair. Keys: ``TAXONOMY_KEYS``."""

    def score_pair(self, s_c: str, s_r: str, *, beta: float = 0.1) -> dict: ...


@runtime_checkable
class SubstitutabilityProvider(Protocol):
    """Agent 2's corpus substitutability for one ordered pair. Keys: ``SUBSTITUTABILITY_KEYS``.

    ``eta`` is the complement-discount strength inside ``s_sub`` (``eta = 0`` disables it).
    """

    def score_pair(self, s_c: str, s_r: str, *, eta: float = 0.7) -> dict: ...


class ContractViolation(ValueError):
    """A provider returned a result that does not match the agreed contract."""


def _require(result: Any, keys: tuple[str, ...], who: str, s_c: str, s_r: str) -> dict:
    if not isinstance(result, dict):
        raise ContractViolation(f"{who} must return a dict, got {type(result).__name__}")
    missing = [k for k in keys if k not in result]
    if missing:
        raise ContractViolation(f"{who} result is missing keys: {missing}")
    if result["s_c"] != s_c or result["s_r"] != s_r:
        raise ContractViolation(f"{who} answered a different pair than it was asked about")
    return result


def checked_taxonomy(provider: TaxonomyProvider, s_c: str, s_r: str, *, beta: float) -> dict:
    out = _require(provider.score_pair(s_c, s_r, beta=beta), TAXONOMY_KEYS, "taxonomy", s_c, s_r)
    if out["relation_type"] not in RELATION_TYPES:
        raise ContractViolation(f"unknown relation_type: {out['relation_type']!r}")
    if s_c == s_r:
        # identical ids are exact by definition, even when a taxonomy calls an unknown term "oov"
        out = {**out, "relation_type": "exact"}
    elif out["relation_type"] == "exact":
        raise ContractViolation("relation_type 'exact' requires s_c == s_r")
    if out["non_transversal_mask"] not in (0, 1):
        raise ContractViolation("non_transversal_mask must be 0 or 1")
    return out


def checked_substitutability(
    provider: SubstitutabilityProvider, s_c: str, s_r: str, *, eta: float
) -> dict | None:
    try:
        result = provider.score_pair(s_c, s_r, eta=eta)
    except KeyError:
        return None  # the provider does not know one of the skills: unavailable, not zero
    return _require(result, SUBSTITUTABILITY_KEYS, "substitutability", s_c, s_r)


def finite_or_none(value: Any) -> float | None:
    """A usable finite float, else None (never a silent zero)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


@dataclass(frozen=True)
class ATSWProvenance:
    """Why one (candidate skill -> requirement) pair received its weight."""

    s_c: str
    s_r: str
    verbatim_quote: str  # "" unless the quote passed the Stage-T verification gate
    relation_type: str
    mica: str | None
    ic_ratio: float | None  # IC(MICA) / IC(required skill)
    s_sub: float | None
    w_atsw: float
    gated_out_reason: str | None  # None iff no gate removed the credit

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ATSWConfig:
    """Frozen study constants. Tuning, if any, happens only inside inner CV folds."""

    beta: float = 0.1
    eta: float = 0.7
    tau_min: float = 0.25
    tau_sub: float = 0.30
    tau_edge: float = 0.55
    top_k_skill_edges: int = 5
    enforce_transversal_exclusion: bool = True
    enforce_complement_discount: bool = True

    @property
    def effective_eta(self) -> float:
        return self.eta if self.enforce_complement_discount else 0.0

    def to_dict(self) -> dict:
        return asdict(self)
