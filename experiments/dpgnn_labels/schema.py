"""Directional label schema and the shared export contract (Agent 3 consumes this).

Two INDEPENDENT directions, each ``1`` (positive), ``0`` (negative) or ``None``/JSON ``null``
(unknown). Unknown is never a rejection and is never the same as an unjudged pair:

* ``employer_label``  employer -> candidate: the résumé supports a first interview for the posting
* ``candidate_label`` candidate -> job: the posting fits what the candidate EXPLICITLY says they want

A positive on one side with an UNKNOWN other side is a different state from a CONFIRMED one-sided
preference (positive on one side, negative on the other). ``classify_pair`` keeps them apart.
"""

from __future__ import annotations

SCHEMA_VERSION = "dpgnn_directional_labels.v1"
EMPLOYER = "employer_to_candidate"
CANDIDATE = "candidate_to_job"
DIRECTIONS = (EMPLOYER, CANDIDATE)
LABEL_FIELD = {EMPLOYER: "employer_label", CANDIDATE: "candidate_label"}
SPLITS = ("train", "validation", "test", "historical")
VALID_LABELS = (1, 0, None)

RUBRIC_VERSIONS = {EMPLOYER: "employer_to_candidate.v1", CANDIDATE: "candidate_to_job.v1"}
HISTORICAL_RUBRIC = "workbook2_literal_interview.v0"  # the old panel prompt, employer side only

# Reason codes (stable, content-free). Positive / negative / unknown per direction.
REASON_CODES = {
    EMPLOYER: {
        1: {"requirements_met_direct", "requirements_met_with_transfer"},
        0: {"role_family_mismatch", "core_requirement_missing", "seniority_mismatch",
            "hard_constraint_violation"},  # fmt: skip
        None: {"resume_insufficient", "posting_requirements_unassessable", "ambiguous_evidence"},
    },
    CANDIDATE: {
        1: {"stated_preferences_satisfied"},
        0: {"hard_preference_conflict", "primary_preference_conflict", "preferences_outweighed"},
        None: {"no_stated_preference", "hard_preference_unassessable",
               "posting_silent_on_stated_preferences", "ambiguous_evidence"},
    },
}  # fmt: skip

EVIDENCE_RELATIONS = {
    "meets",
    "transfer",
    "not_met",
    "satisfied",
    "conflict",
    "silent",
    "ambiguous",
}
LABEL_STATUSES = {
    "unanimous", "majority", "consensus_unknown", "unresolved", "insufficient_valid_votes",
    "human_adjudicated", "historical_panel", "not_judged",
}  # fmt: skip

PAIR_STATUS = {
    (1, 1): "mutual_positive",
    (1, 0): "confirmed_one_sided_employer",  # employer positive, candidate confirmed negative
    (0, 1): "confirmed_one_sided_candidate",  # candidate positive, employer confirmed negative
    (0, 0): "mutual_negative",
    (1, None): "employer_positive_candidate_unknown",
    (None, 1): "candidate_positive_employer_unknown",
    (0, None): "employer_negative_candidate_unknown",
    (None, 0): "candidate_negative_employer_unknown",
    (None, None): "both_unknown",
}  # key = (employer_label, candidate_label)


def classify_pair(employer_label, candidate_label) -> str:
    for v in (employer_label, candidate_label):
        if v not in VALID_LABELS or isinstance(v, bool):
            raise ValueError("label_value_invalid")
    return PAIR_STATUS[(employer_label, candidate_label)]


def is_confirmed_one_sided(employer_label, candidate_label) -> bool:
    """True only when BOTH sides are known and exactly one is positive."""
    return classify_pair(employer_label, candidate_label) in (
        "confirmed_one_sided_employer",
        "confirmed_one_sided_candidate",
    )


def is_fully_judged(employer_label, candidate_label) -> bool:
    return employer_label is not None and candidate_label is not None


def evidence_item(*, field, entity, entity_id, quote, start, end, text_sha256, role, relation, match_kind="exact"):
    """One validated span. ``role`` says what it is: requirement | support | preference | posting."""
    return {
        "role": role,
        "relation": relation,
        "source": {"entity": entity, "entity_id": str(entity_id), "field": field},
        "text_sha256": text_sha256,
        "quote": quote,
        "start": start,
        "end": end,
        "match_kind": match_kind,
    }


def validate_evidence_item(item, resolve_text) -> list[str]:
    """Problems for one evidence item. ``resolve_text(source_dict) -> str|None`` gives exact text."""
    from .sources import text_sha256
    from .spans import validate_span

    probs = []
    try:
        text = resolve_text(item["source"])
    except (KeyError, TypeError):
        return ["evidence_source_unresolvable"]
    if text is None:
        return ["evidence_source_unresolvable"]
    if item.get("relation") not in EVIDENCE_RELATIONS:
        probs.append("evidence_relation_invalid")
    if item.get("text_sha256") != text_sha256(text):
        probs.append("evidence_hash_mismatch")
    if not validate_span(text, item.get("quote"), item.get("start"), item.get("end")):
        probs.append("evidence_offsets_do_not_match_source")
    return probs


REQUIRED_ROW_FIELDS = (
    "job_id", "profile_id", "split", "candidate_label", "employer_label", "evidence",
    "rubric_version", "label_source",
)  # fmt: skip


def validate_label_row(row: dict, resolve_text=None) -> list[str]:
    """Contract check for one exported directional-label row. Returns problem codes."""
    probs = [f"missing:{k}" for k in REQUIRED_ROW_FIELDS if k not in row]
    if probs:
        return probs
    for k in ("job_id", "profile_id"):
        if not isinstance(row[k], str) or not row[k]:
            probs.append(f"{k}_not_nonempty_string")
    if row["split"] not in SPLITS:
        probs.append("split_invalid")
    for field in LABEL_FIELD.values():
        v = row[field]
        if v is not None and (isinstance(v, bool) or v not in (0, 1)):
            probs.append(f"{field}_invalid")
    ev = row["evidence"]
    if not isinstance(ev, dict) or set(ev) != set(DIRECTIONS):
        probs.append("evidence_not_keyed_by_both_directions")
        return probs
    for direction in DIRECTIONS:
        items = ev[direction]
        label = row[LABEL_FIELD[direction]]
        if not isinstance(items, list):
            probs.append(f"evidence_{direction}_not_list")
            continue
        if label is None and items:
            probs.append(f"evidence_{direction}_present_for_unknown_label")
        status = (row.get("label_status") or {}).get(direction)
        needs = label is not None and status not in ("historical_panel",)
        if needs and not items:
            probs.append(f"evidence_{direction}_missing_for_known_label")
        if resolve_text is not None:
            for item in items:
                probs += [f"{direction}:{p}" for p in validate_evidence_item(item, resolve_text)]
    if not isinstance(row["rubric_version"], str) or not row["rubric_version"]:
        probs.append("rubric_version_invalid")
    if not isinstance(row["label_source"], str) or not row["label_source"]:
        probs.append("label_source_invalid")
    return probs
