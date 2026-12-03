"""Weighted max-alignment screener, the 5-D DPGNN pair feature vector and skill edges.

    Score_screen(C -> J) = sum_r rho(r) * max_c w(c -> r) / sum_r rho(r),   rho in {1.0, 0.5}

Unknown stays unknown: if candidate skills were never extracted (``None``) or the job has no
requirements, the score is ``None``, not 0. An extracted-but-empty skill list is real zero
coverage. Features whose denominator does not exist are reported as 0.0 together with an
``available = False`` flag so a model can mask them.

This module is separate from the frozen screening study baseline (omega = 0.5) and never
changes it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from experiments.atsw.contracts import (
    ATSWConfig,
    ATSWProvenance,
    SubstitutabilityProvider,
    TaxonomyProvider,
)
from experiments.atsw.fusion import compute_atsw_weight, structural_weight

RHO = {"required": 1.0, "preferred": 0.5}
PAIR_FEATURE_NAMES = (
    "exact_required_coverage",
    "incremental_atsw_required_coverage",
    "combined_preferred_coverage",
    "hard_skill_transfer_share",
    "unmet_critical_requirement_rate",
)
HARD_REUSE_LEVELS = ("sector-specific", "occupation-specific")
CROSS_REUSE_LEVELS = ("cross-sector", "cross-sectoral", "transversal")


def reuse_class(level) -> str | None:
    """ESCO reuse level(s) -> "hard", "cross" or None (unknown). Accepts a string or a list."""
    levels = [level] if isinstance(level, str) else list(level or [])
    if any(x in HARD_REUSE_LEVELS for x in levels):
        return "hard"
    if any(x in CROSS_REUSE_LEVELS for x in levels):
        return "cross"
    return None


@dataclass(frozen=True)
class CandidateSkill:
    uri: str
    evidence_verified: bool
    verbatim_quote: str = ""
    reuse_level: str | tuple[str, ...] | None = None  # ESCO reuse level(s) of this skill


@dataclass(frozen=True)
class JobRequirement:
    uri: str
    importance: str = "required"  # "required" (rho 1.0) | "preferred" (rho 0.5)


def _uri(value) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"skill uri must be a non-empty string, got {value!r}")
    return value


def _skill(x) -> CandidateSkill:
    if isinstance(x, CandidateSkill):
        _uri(x.uri)
        return x
    return CandidateSkill(
        _uri(x["uri"]),
        x.get("evidence_verified") is True,
        x.get("verbatim_quote") or "",
        x.get("reuse_level"),
    )


def _requirement(x) -> JobRequirement:
    r = x if isinstance(x, JobRequirement) else JobRequirement(x["uri"], x["importance"])
    _uri(r.uri)
    if r.importance not in RHO:
        raise ValueError(f"importance must be 'required' or 'preferred', got {r.importance!r}")
    return r


def make_weight_fn(
    taxonomy: TaxonomyProvider, subst: SubstitutabilityProvider, config: ATSWConfig | None = None
) -> Callable[..., ATSWProvenance]:
    cfg = config or ATSWConfig()

    def weight_fn(s_c, s_r, *, evidence_verified, verbatim_quote):
        return compute_atsw_weight(
            s_c,
            s_r,
            evidence_verified=evidence_verified,
            verbatim_quote=verbatim_quote,
            taxonomy=taxonomy,
            subst=subst,
            config=cfg,
        )

    return weight_fn


def _unique_requirements(job_requirements) -> list[JobRequirement]:
    """One entry per skill; a skill listed as both keeps the stronger importance."""
    best: dict[str, JobRequirement] = {}
    for raw in job_requirements:
        r = _requirement(raw)
        if r.uri not in best or RHO[r.importance] > RHO[best[r.uri].importance]:
            best[r.uri] = r
    return [best[u] for u in sorted(best)]


def score_candidate_job_max_alignment(
    candidate_skills: Iterable | None,
    job_requirements: Iterable,
    weight_fn: Callable[..., ATSWProvenance],
    *,
    config: ATSWConfig | None = None,
) -> dict:
    """Overall score, best-match provenance per requirement and the 5-D pair features."""
    cfg = config or ATSWConfig()
    requirements = _unique_requirements(job_requirements)
    skills = None if candidate_skills is None else [_skill(s) for s in candidate_skills]
    status = "ready"
    if skills is None:
        status = "candidate_skills_unavailable"
    elif not requirements:
        status = "no_requirements"
    if status != "ready":
        return {
            "status": status,
            "score": None,
            "requirements": [],
            "pair_features": None,
            "pair_feature_names": list(PAIR_FEATURE_NAMES),
            "pair_feature_available": None,
        }

    per_requirement = []
    for req in requirements:
        scored = []
        for skill in skills:
            prov = weight_fn(
                skill.uri,
                req.uri,
                evidence_verified=skill.evidence_verified,
                verbatim_quote=skill.verbatim_quote,
            )
            scored.append((prov, skill))
        # highest weight; ties prefer the exact match, then the smallest skill URI
        scored.sort(key=lambda t: (-t[0].w_atsw, t[0].s_c != req.uri, t[0].s_c))
        best, best_skill = scored[0] if scored else (None, None)
        credit = best.w_atsw if best else 0.0
        exact = any(p.s_c == req.uri and p.w_atsw == 1.0 for p, _ in scored)
        per_requirement.append(
            {
                "s_r": req.uri,
                "importance": req.importance,
                "rho": RHO[req.importance],
                "credit": credit,
                "exact": exact,
                "best_match": best.to_dict() if best and credit > 0 else None,
                "best_match_reuse_level": best_skill.reuse_level if best and credit > 0 else None,
                "gated_out": sorted({p.gated_out_reason for p, _ in scored if p.gated_out_reason}),
            }
        )

    total = sum(r["rho"] for r in per_requirement)
    score = sum(r["rho"] * r["credit"] for r in per_requirement) / total
    features, available = pair_feature_vector(per_requirement, cfg)
    return {
        "status": status,
        "score": score,
        "requirements": per_requirement,
        "pair_features": features,
        "pair_feature_names": list(PAIR_FEATURE_NAMES),
        "pair_feature_available": available,
    }


def pair_feature_vector(
    per_requirement: Sequence[dict], config: ATSWConfig
) -> tuple[list[float], list[bool]]:
    required = [r for r in per_requirement if r["importance"] == "required"]
    preferred = [r for r in per_requirement if r["importance"] == "preferred"]

    exact_cov = sum(r["exact"] for r in required) / len(required) if required else 0.0
    atsw_cov = sum(r["credit"] for r in required) / len(required) if required else 0.0
    pref_cov = sum(r["credit"] for r in preferred) / len(preferred) if preferred else 0.0

    hard = known = 0.0
    for r in per_requirement:
        if r["exact"] or r["credit"] <= 0:
            continue  # transfer credit only
        kind = reuse_class(r["best_match_reuse_level"])
        if kind is not None:
            known += r["rho"] * r["credit"]
            if kind == "hard":
                hard += r["rho"] * r["credit"]
    hard_share = hard / known if known else 0.0
    unmet = sum(r["credit"] < config.tau_min for r in required) / len(required) if required else 0.0

    values = [exact_cov, max(0.0, atsw_cov - exact_cov), pref_cov, hard_share, unmet]
    available = [bool(required), bool(required), bool(preferred), known > 0, bool(required)]
    return values, available


def extract_sparsified_skill_edges(
    skill_uris: Iterable[str],
    taxonomy: TaxonomyProvider,
    subst: SubstitutabilityProvider,
    config: ATSWConfig | None = None,
) -> list[tuple[str, str, float]]:
    """Directed substitute edges ``(s_c, s_r, w)`` with ``w >= tau_edge``.

    At most ``top_k_skill_edges`` substitutes are kept for each substituted skill ``s_r``.
    These are structural edges: they carry no document evidence and are never evidence that a
    particular candidate has a skill. Exact self-pairs are omitted.
    """
    cfg = config or ATSWConfig()
    skills = sorted(set(skill_uris))
    edges: list[tuple[str, str, float]] = []
    for s_r in skills:
        incoming = []
        for s_c in skills:
            if s_c == s_r:
                continue
            w = structural_weight(s_c, s_r, taxonomy, subst, cfg).weight
            if w >= cfg.tau_edge:
                incoming.append((s_c, s_r, w))
        incoming.sort(key=lambda e: (-e[2], e[0]))
        edges.extend(incoming[: cfg.top_k_skill_edges])
    return edges
