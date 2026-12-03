"""The piecewise ATSW weight.

    g_ev = 0 (Stage-T quote check failed)          -> w = 0
    exact (s_c == s_r)                             -> w = 1
    child_to_parent                                -> w = w_tax            (prerequisite floor)
    parent_to_child                                -> w = w_tax if >= tau_min else 0
                                                      (prerequisite: capped strictly below c->p)
    sibling | occupation_related                -> w = 0 if transversal-excluded or S_sub < tau_sub
                                                      else sqrt(max(0, w_tax) * max(0, S_sub))
    oov (Stage-U out of taxonomy)                  -> same gates, w = S_sub
    distant                                        -> w = 0
    clamp to [0, 1]

Interpretation of the two prerequisite rules (``prereq_relation == "prereq_to_adv"``):
* child_to_parent: a prerequisite holder gets the weight only if it also clears ``tau_min``
  (floor check); otherwise 0.
* parent_to_child: the weight is capped strictly below the weight of the reverse
  (child_to_parent) direction for the same two skills, then gated at ``tau_min``. If the
  taxonomy cannot supply that reverse weight the credit is gated out (conservative).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from experiments.atsw.contracts import (
    PREREQ_TO_ADV,
    UNEVALUATED,
    ATSWConfig,
    ATSWProvenance,
    SubstitutabilityProvider,
    TaxonomyProvider,
    checked_substitutability,
    checked_taxonomy,
    finite_or_none,
)

PREREQ_CAP_MARGIN = 1e-6  # "strictly below" the child_to_parent weight


@dataclass(frozen=True)
class StructuralWeight:
    """Weight from taxonomy and corpus structure alone (no document evidence involved)."""

    relation_type: str
    mica: str | None
    ic_ratio: float | None
    s_sub: float | None
    weight: float
    gated_out_reason: str | None
    s_c_reuse_level: str | None
    s_r_reuse_level: str | None


def _clamp(x: float) -> float:
    return min(1.0, max(0.0, x))


def _ic_ratio(tax: dict) -> float | None:
    num, den = finite_or_none(tax["ic_mica"]), finite_or_none(tax["ic_r"])
    if num is None or den is None or den <= 0:
        return None
    return num / den


def structural_weight(
    s_c: str,
    s_r: str,
    taxonomy: TaxonomyProvider,
    subst: SubstitutabilityProvider,
    config: ATSWConfig,
) -> StructuralWeight:
    tax = checked_taxonomy(taxonomy, s_c, s_r, beta=config.beta)
    relation = tax["relation_type"]
    w_tax = finite_or_none(tax["w_tax"])
    s_sub: float | None = None
    reason: str | None = None
    weight = 0.0

    if relation == "exact":
        weight = 1.0
    elif relation == "distant":
        reason = "distant_relation"
    elif relation in ("child_to_parent", "parent_to_child"):
        prereq = tax["prereq_relation"] == PREREQ_TO_ADV
        if w_tax is None:
            reason = "taxonomy_weight_unavailable"
        elif relation == "child_to_parent":
            if prereq and w_tax < config.tau_min:
                reason = "prereq_floor_below_tau_min"
            else:
                weight = w_tax
        else:
            candidate_w = w_tax
            if prereq:
                reverse = checked_taxonomy(taxonomy, s_r, s_c, beta=config.beta)
                ceiling = finite_or_none(reverse["w_tax"])
                if reverse["relation_type"] != "child_to_parent" or ceiling is None:
                    candidate_w, reason = None, "prereq_cap_reference_unavailable"
                else:
                    candidate_w = min(w_tax, ceiling - PREREQ_CAP_MARGIN)
            if candidate_w is not None:
                if candidate_w < config.tau_min:
                    reason = "below_tau_min"
                else:
                    weight = candidate_w
    else:  # sibling, occupation_related, oov
        if config.enforce_transversal_exclusion and tax["non_transversal_mask"] == 0:
            reason = "transversal_excluded"
        else:
            sub = checked_substitutability(subst, s_c, s_r, eta=config.effective_eta)
            s_sub = None if sub is None else finite_or_none(sub["s_sub"])
            if s_sub is None:
                reason = "substitutability_unavailable"
            elif s_sub < config.tau_sub:
                reason = "below_tau_sub"
            elif relation == "oov":
                weight = s_sub
            elif w_tax is None:
                reason = "taxonomy_weight_unavailable"
            else:  # geometric-mean veto: either factor near zero removes the credit
                weight = math.sqrt(max(0.0, w_tax) * max(0.0, s_sub))
                if weight == 0.0:
                    reason = "geometric_mean_veto"

    return StructuralWeight(
        relation,
        tax["mica"],
        _ic_ratio(tax),
        s_sub,
        _clamp(weight),
        reason,
        tax["s_c_reuse_level"],
        tax["s_r_reuse_level"],
    )


def compute_atsw_weight(
    s_c: str,
    s_r: str,
    *,
    evidence_verified: bool,
    verbatim_quote: str,
    taxonomy: TaxonomyProvider,
    subst: SubstitutabilityProvider,
    config: ATSWConfig,
) -> ATSWProvenance:
    """Weight for one candidate skill against one requirement, with auditable provenance."""
    if evidence_verified is not True or not (verbatim_quote or "").strip():
        reason = "evidence_not_verified" if evidence_verified is not True else "missing_quote"
        # providers are not consulted and an unverified quote is never carried forward
        return ATSWProvenance(s_c, s_r, "", UNEVALUATED, None, None, None, 0.0, reason)
    sw = structural_weight(s_c, s_r, taxonomy, subst, config)
    return ATSWProvenance(
        s_c,
        s_r,
        verbatim_quote,
        sw.relation_type,
        sw.mica,
        sw.ic_ratio,
        sw.s_sub,
        sw.weight,
        sw.gated_out_reason,
    )
