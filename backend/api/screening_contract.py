"""Stdlib-only contract for source-bound weighted-coverage screening results."""

import math
from numbers import Real

from api.matching_contract import validate_evidence

SCHEMA_VERSION = "screening.v1"
CONFIGURATIONS = ("B", "BU", "BT", "BTU")
THRESHOLD = 0.25
OMEGA = 0.5
CONFIG_ORIGINS = {
    "B": frozenset({"B"}),
    "BU": frozenset({"B", "U"}),
    "BT": frozenset({"B", "T_base"}),
    "BTU": frozenset({"B", "U", "T_base", "T_both"}),
}
CONFIG_STAGES = {
    "B": ("B",),
    "BU": ("B", "U"),
    "BT": ("B", "T_base"),
    "BTU": ("B", "U", "T_base", "T_both"),
}


def _fraction(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("screening_score_invalid")
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("screening_score_invalid")
    return value


def configuration_result(score, *, status="ready"):
    """Normalize finite fractions; unavailable/unscorable remain explicitly null."""
    if status not in {"ready", "unscorable", "unavailable"}:
        raise ValueError("screening_configuration_status_invalid")
    if status != "ready":
        if score is not None:
            raise ValueError("screening_unavailable_score_not_null")
        return {"status": status, "score": None, "advances": None}
    value = _fraction(score)
    return {"status": status, "score": value, "advances": value >= THRESHOLD}


def validate_screening_result(result, sources, *, allow_frozen=False):
    """Verify live scoring equations, max credits and all public source quotations.

    Frozen readers can explicitly allow historical mode without claiming to have
    reconstructed its contributions. Neither mode can expose an unverified quote.
    """
    try:
        return _validate_result(result, sources, allow_frozen)
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError("screening_result_shape_invalid") from exc


def _validate_result(result, sources, allow_frozen):
    if result["schema_version"] != SCHEMA_VERSION:
        raise ValueError("screening_schema_invalid")
    mode = result["execution_mode"]
    if mode not in {"live", "frozen"} or (mode == "frozen" and not allow_frozen):
        raise ValueError("screening_execution_mode_invalid")
    if (
        result["method"] != "weighted_requirement_coverage"
        or result["threshold"] != THRESHOLD
        or result["omega"] != OMEGA
    ):
        raise ValueError("screening_method_config_invalid")
    configurations = result["configurations"]
    if set(configurations) != set(CONFIGURATIONS):
        raise ValueError("screening_configurations_invalid")
    for name, config in configurations.items():
        normalized = configuration_result(config["score"], status=config["status"])
        if type(config["advances"]) is not type(normalized["advances"]):
            raise ValueError("screening_advance_flag_invalid")
        if config["advances"] != normalized["advances"]:
            raise ValueError("screening_advance_flag_invalid")
        if mode == "live" and config["status"] == "ready":
            if any(
                result["stages"][s]["status"] not in {"ready", "not_needed"}
                for s in CONFIG_STAGES[name]
            ):
                raise ValueError("screening_stage_unavailable")

    requirements = result["requirements"]
    weights = {}
    for requirement in requirements:
        uri, weight = requirement["uri"], requirement["weight"]
        if not isinstance(uri, str) or not uri or uri in weights or weight not in (0.5, 1.0):
            raise ValueError("screening_requirement_invalid")
        weights[uri] = float(weight)
        for mention in requirement.get("source_mentions") or []:
            if mention["source_kind"] != "job":
                raise ValueError("screening_requirement_source_invalid")
            validate_evidence(mention, sources)

    accepted = []
    evidence_ids = set()
    for evidence in result["evidence"]:
        origin, credit = evidence["origin"], _fraction(evidence["credit"])
        if origin not in {"B", "U", "T_base", "T_both"}:
            raise ValueError("screening_evidence_origin_invalid")
        eid = evidence["evidence_id"]
        if not isinstance(eid, str) or not eid or eid in evidence_ids:
            raise ValueError("screening_evidence_identity_invalid")
        evidence_ids.add(eid)
        source = evidence.get("source")
        if source is not None:
            validate_evidence(source, sources)
        if evidence["status"] == "accepted":
            expected_credit = 1.0 if origin in {"B", "U"} else OMEGA
            if credit != expected_credit or source is None or source["source_kind"] == "job":
                raise ValueError("screening_accepted_evidence_invalid")
            if not isinstance(evidence["uri"], str) or not evidence["uri"]:
                raise ValueError("screening_accepted_evidence_invalid")
            accepted.append(evidence)
        elif credit != 0:
            raise ValueError("screening_rejected_evidence_credited")

    if mode == "live":
        _validate_contributions(result, weights, accepted)
    for lower, upper in (("B", "BU"), ("B", "BT"), ("BU", "BTU"), ("BT", "BTU")):
        low, high = configurations[lower], configurations[upper]
        if low["status"] == high["status"] == "ready" and low["score"] > high["score"] + 1e-9:
            raise ValueError("screening_nesting_invalid")
    return True


def _validate_contributions(result, weights, accepted):
    configs, contributions = result["configurations"], result["contributions"]
    by_uri = {c["requirement_uri"]: c for c in contributions}
    if len(by_uri) != len(contributions) or set(by_uri) != set(weights):
        raise ValueError("screening_contributions_incomplete")
    denominator = sum(weights.values())
    for name in CONFIGURATIONS:
        config = configs[name]
        if config["status"] == "unscorable" and denominator:
            raise ValueError("screening_unscorable_with_requirements")
        if config["status"] == "ready" and not denominator:
            raise ValueError("screening_ready_without_requirements")
        numerator = 0.0
        for uri, weight in weights.items():
            contribution = by_uri[uri]
            if contribution["requirement_weight"] != weight:
                raise ValueError("screening_requirement_weight_mismatch")
            credit = contribution["credits"][name]
            if config["status"] != "ready":
                if credit is not None:
                    raise ValueError("screening_unavailable_credit_not_null")
                continue
            credit = _fraction(credit)
            supported = max(
                (
                    e["credit"]
                    for e in accepted
                    if e["uri"] == uri and e["origin"] in CONFIG_ORIGINS[name]
                ),
                default=0.0,
            )
            if not math.isclose(credit, supported, abs_tol=1e-9):
                raise ValueError("screening_credit_not_max_evidence")
            numerator += weight * credit
        if config["status"] == "ready" and not math.isclose(
            config["score"], numerator / denominator, rel_tol=1e-7, abs_tol=1e-9
        ):
            raise ValueError("screening_score_contribution_mismatch")
