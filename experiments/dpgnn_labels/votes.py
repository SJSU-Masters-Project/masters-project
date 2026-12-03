"""Judge answers -> validated votes -> per-direction aggregation.

Each direction is judged and aggregated INDEPENDENTLY. A vote is *valid* only when its JSON is
well formed, every quote is found in the exact source text it must come from (and, for
employer-direction answers, outside the masked preference region), its reason code fits its
verdict, and the verdict equals the label derived from its own structured assessments.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from . import schema as S
from .sources import (
    candidate_view_preference,
    employer_view_cv,
    preference_occurrences,
    text_sha256,
)
from .spans import locate_quote, quote_problem

EMPLOYER_LIMITS = {"requirement": (2, 12), "evidence": (2, 20)}
CANDIDATE_LIMITS = {"preference": (2, 20), "posting": (2, 20)}
MAX_ITEMS = 8
DIMENSIONS = {"role", "work_mode", "location", "employment_type", "compensation",
              "company_type", "tech_stack", "other"}  # fmt: skip
PRIMARY_DIMENSIONS = {"role", "tech_stack"}


# --------------------------------------------------------------------------- JSON extraction
def extract_json(out: str):
    """Outermost JSON object of a CLI answer (tolerates code fences and chatter)."""
    out = re.sub(r"```(?:json)?", "", out)
    start = out.find("{")
    if start < 0:
        raise ValueError("no_json_object")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(out)):
        ch = out[i]
        if in_str:
            esc = (not esc) and ch == "\\"
            if ch == '"' and not esc:
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(out[start : i + 1])
    raise ValueError("unterminated_json")


# ----------------------------------------------------------------------------- pair context
@dataclass
class PairContext:
    """Exact texts for one pair. Built once; every quote is validated against these."""

    job_id: str
    profile_id: str
    job_long: str
    job_position: str
    cv: str
    employer_cv_view: str  # CV with the preference span masked (same length / offsets)
    preference_text: str  # "" when the candidate states no preference
    pref_span: object | None  # PreferenceSpan | None
    masked_spans: tuple = ()  # every occurrence of the preference string (all hidden from employer judges)

    @classmethod
    def build(cls, store, job_id: str, profile_id: str) -> PairContext:
        job, prof = store.job(job_id), store.profile(profile_id)
        view, span = employer_view_cv(prof)
        pref_text, _ = candidate_view_preference(prof)
        return cls(job_id, profile_id, job["Long Description"], job.get("Position", ""),
                   prof["CV"], view, pref_text, span,
                   tuple(preference_occurrences(prof["CV"], prof.get("Looking For"))))  # fmt: skip

    def resolve_text(self, source: dict) -> str | None:
        """Exact text for a SourceRef-shaped dict (used by the export validator)."""
        if source["entity"] == "job" and source["entity_id"] == self.job_id:
            return {"Long Description": self.job_long, "Position": self.job_position}.get(source["field"])
        if source["entity"] == "profile" and source["entity_id"] == self.profile_id:
            return self.cv if source["field"] == "CV" else None
        return None

    def job_span(self, quote):
        """(field, SpanMatch) in the posting: Long Description first, then Position."""
        for fld, text in (("Long Description", self.job_long), ("Position", self.job_position)):
            m = locate_quote(text, quote)
            if m:
                return fld, m
        return None, None


@dataclass
class Vote:
    job_id: str
    profile_id: str
    direction: str
    judge: str
    model_family: str = ""
    model_version: str = ""
    rubric_version: str = ""
    label: int | None = None  # meaningful only when valid (None == unknown)
    valid: bool = False
    problems: list = field(default_factory=list)
    reason_code: str | None = None
    reason: str = ""
    evidence: list = field(default_factory=list)
    presentation_index: int | None = None  # position in the shuffled batch (order-flip checks)
    transfer_used: bool = False


# --------------------------------------------------------------------- label derivation rules
def derive_employer_label(reqs: list[dict], seniority_gap: str | None = None):
    """Rules v1 (documented in the rubric). Returns (label|None, reason_code|None)."""
    core = [r for r in reqs if r["importance"] == "core"]
    if not core:
        return None, "posting_requirements_unassessable"
    if seniority_gap == "two_plus":
        return 0, "seniority_mismatch"
    main = [r for r in core if r.get("main")]
    if main and not all(r["met"] for r in main):
        return 0, "core_requirement_missing"
    share = sum(r["met"] for r in core) / len(core)
    if share >= 0.5:
        transfer = any(r["met"] and r["evidence_kind"] == "transfer" for r in core)
        return 1, "requirements_met_with_transfer" if transfer else "requirements_met_direct"
    return 0, "core_requirement_missing"


def derive_candidate_label(prefs: list[dict]):
    """Rules v1. Returns (label|None, reason_code|None). Hard conflicts win; unknown otherwise."""
    if not prefs:
        return None, "no_stated_preference"
    conflicts = [p for p in prefs if p["relation"] == "conflict"]
    if any(p["strength"] == "hard" for p in conflicts):
        return 0, "hard_preference_conflict"
    if any(p["dimension"] in PRIMARY_DIMENSIONS for p in conflicts):
        return 0, "primary_preference_conflict"
    open_hard = [p for p in prefs if p["strength"] == "hard" and p["relation"] in ("posting_silent", "ambiguous")]
    if open_hard:
        return None, "hard_preference_unassessable"
    sat = sum(p["relation"] == "satisfied" for p in prefs)
    if sat == 0:
        return None, "posting_silent_on_stated_preferences"
    if sat > len(conflicts):
        return 1, "stated_preferences_satisfied"
    return 0, "preferences_outweighed"


# ------------------------------------------------------------------------------- parse + check
def _verdict(v):
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("1", "0"):
            return int(s)
        if s in ("unknown", "unsure", "null", "none"):
            return "unknown"
    if v in (0, 1) and not isinstance(v, bool):
        return int(v)
    if v is None:
        return "unknown"
    return "bad"


def parse_employer_vote(entry: dict, ctx: PairContext, judge: str, **meta) -> Vote:
    vote = Vote(
        ctx.job_id,
        ctx.profile_id,
        S.EMPLOYER,
        judge,
        rubric_version=S.RUBRIC_VERSIONS[S.EMPLOYER],
        **meta,
    )
    probs = vote.problems
    v = _verdict(entry.get("verdict"))
    if v == "bad":
        probs.append("verdict_invalid")
    vote.reason = str(entry.get("reason", ""))[:400]
    vote.reason_code = entry.get("reason_code")
    reqs_in = entry.get("requirements")
    if not isinstance(reqs_in, list):
        probs.append("requirements_not_list")
        reqs_in = []
    clean, ev_items = [], []
    for r in reqs_in[:MAX_ITEMS]:
        if not isinstance(r, dict):
            probs.append("requirement_entry_invalid")
            continue
        importance = r.get("importance")
        kind = r.get("evidence_kind", "none")
        met = r.get("met")
        if importance not in ("core", "supporting") or kind not in ("direct", "transfer", "none") or not isinstance(met, bool):
            probs.append("requirement_fields_invalid")
            continue
        p = quote_problem(r.get("requirement"), min_words=EMPLOYER_LIMITS["requirement"][0],
                          max_words=EMPLOYER_LIMITS["requirement"][1])  # fmt: skip
        fld, m = (None, None)
        if p:
            probs.append(f"requirement_{p}")
        else:
            fld, m = ctx.job_span(r["requirement"])
            if m is None:
                probs.append("requirement_not_in_posting")
        ev = r.get("evidence")
        ev_m = None
        if ev not in (None, "", "null"):
            p = quote_problem(
                ev,
                min_words=EMPLOYER_LIMITS["evidence"][0],
                max_words=EMPLOYER_LIMITS["evidence"][1],
            )
            if p:
                probs.append(f"evidence_{p}")
            else:
                ev_m = locate_quote(ctx.cv, ev)
                if ev_m is None:
                    probs.append("evidence_not_in_resume")
                elif any(ev_m.start < b and ev_m.end > a for a, b in ctx.masked_spans):
                    probs.append("evidence_in_masked_preference_region")
                    ev_m = None
        if met and (ev_m is None or kind == "none"):
            probs.append("met_without_valid_evidence")
        if not met and kind != "none":
            probs.append("evidence_kind_without_met")
        if m is not None:
            ev_items.append(S.evidence_item(field=fld, entity="job", entity_id=ctx.job_id, quote=m.quote,
                                            start=m.start, end=m.end, text_sha256=text_sha256(
                                                ctx.job_long if fld == "Long Description" else ctx.job_position),
                                            role="requirement", relation="meets" if met else "not_met",
                                            match_kind=m.match_kind))  # fmt: skip
        if ev_m is not None and met:
            ev_items.append(S.evidence_item(field="CV", entity="profile", entity_id=ctx.profile_id, quote=ev_m.quote,
                                            start=ev_m.start, end=ev_m.end, text_sha256=text_sha256(ctx.cv),
                                            role="support", relation="transfer" if kind == "transfer" else "meets",
                                            match_kind=ev_m.match_kind))  # fmt: skip
        clean.append(
            {
                "importance": importance,
                "main": bool(r.get("main")),
                "met": met,
                "evidence_kind": kind,
            }
        )
    if v in (0, 1):
        label, code = derive_employer_label(clean, entry.get("seniority_gap"))
        if label != v:
            probs.append("verdict_inconsistent_with_assessments")
        if vote.reason_code not in S.REASON_CODES[S.EMPLOYER][v]:
            probs.append("reason_code_invalid_for_verdict")
        if v == 1 and not any(i["role"] == "support" for i in ev_items):
            probs.append("positive_without_supporting_evidence")
    elif v == "unknown":
        if vote.reason_code not in S.REASON_CODES[S.EMPLOYER][None]:
            probs.append("reason_code_invalid_for_verdict")
    vote.valid = not probs and v != "bad"
    vote.label = None if v in ("unknown", "bad") else v
    vote.transfer_used = any(r["met"] and r["evidence_kind"] == "transfer" for r in clean)
    vote.evidence = ev_items if vote.valid else []
    return vote


def parse_candidate_vote(entry: dict, ctx: PairContext, judge: str, **meta) -> Vote:
    vote = Vote(
        ctx.job_id,
        ctx.profile_id,
        S.CANDIDATE,
        judge,
        rubric_version=S.RUBRIC_VERSIONS[S.CANDIDATE],
        **meta,
    )
    probs = vote.problems
    v = _verdict(entry.get("verdict"))
    if v == "bad":
        probs.append("verdict_invalid")
    vote.reason = str(entry.get("reason", ""))[:400]
    vote.reason_code = entry.get("reason_code")
    prefs_in = entry.get("preferences")
    if not isinstance(prefs_in, list):
        probs.append("preferences_not_list")
        prefs_in = []
    if not ctx.preference_text and prefs_in:
        probs.append("preferences_cited_but_candidate_states_none")
        prefs_in = []
    clean, ev_items = [], []
    for p_in in prefs_in[:MAX_ITEMS]:
        if not isinstance(p_in, dict):
            probs.append("preference_entry_invalid")
            continue
        dim, strength, rel = p_in.get("dimension"), p_in.get("strength"), p_in.get("relation")
        if dim not in DIMENSIONS or strength not in ("hard", "soft") or rel not in (
            "satisfied", "conflict", "posting_silent", "ambiguous"):  # fmt: skip
            probs.append("preference_fields_invalid")
            continue
        pq = quote_problem(p_in.get("preference"), min_words=CANDIDATE_LIMITS["preference"][0],
                           max_words=CANDIDATE_LIMITS["preference"][1])  # fmt: skip
        pm = None
        if pq:
            probs.append(f"preference_{pq}")
        else:
            pm = locate_quote(ctx.preference_text, p_in["preference"])
            if pm is None:
                probs.append("preference_not_in_candidate_preference_text")
        post = p_in.get("posting_evidence")
        fld, qm = None, None
        if post not in (None, "", "null"):
            qp = quote_problem(
                post,
                min_words=CANDIDATE_LIMITS["posting"][0],
                max_words=CANDIDATE_LIMITS["posting"][1],
            )
            if qp:
                probs.append(f"posting_{qp}")
            else:
                fld, qm = ctx.job_span(post)
                if qm is None:
                    probs.append("posting_evidence_not_in_posting")
        if rel in ("satisfied", "conflict") and qm is None:
            probs.append("relation_without_valid_posting_evidence")
        if rel in ("posting_silent",) and post not in (None, "", "null"):
            probs.append("silent_relation_with_posting_quote")
        if pm is not None:
            start = ctx.pref_span.start + pm.start
            ev_items.append(S.evidence_item(field="CV", entity="profile", entity_id=ctx.profile_id,
                                            quote=ctx.cv[start : start + len(pm.quote)], start=start,
                                            end=start + len(pm.quote), text_sha256=text_sha256(ctx.cv),
                                            role="preference", relation=rel if rel in S.EVIDENCE_RELATIONS else "ambiguous",
                                            match_kind=pm.match_kind))  # fmt: skip
        if qm is not None:
            ev_items.append(S.evidence_item(field=fld, entity="job", entity_id=ctx.job_id, quote=qm.quote,
                                            start=qm.start, end=qm.end, text_sha256=text_sha256(
                                                ctx.job_long if fld == "Long Description" else ctx.job_position),
                                            role="posting", relation=rel if rel in S.EVIDENCE_RELATIONS else "ambiguous",
                                            match_kind=qm.match_kind))  # fmt: skip
        clean.append({"dimension": dim, "strength": strength, "relation": rel})
    if v in (0, 1, "unknown"):
        label, code = derive_candidate_label(clean)
        want = None if v == "unknown" else v
        if label != want:
            probs.append("verdict_inconsistent_with_assessments")
        allowed = S.REASON_CODES[S.CANDIDATE][want]
        if vote.reason_code not in allowed:
            probs.append("reason_code_invalid_for_verdict")
    vote.valid = not probs and v != "bad"
    vote.label = None if v in ("unknown", "bad") else v
    vote.evidence = ev_items if vote.valid else []
    return vote


def parse_vote(direction: str, entry: dict, ctx: PairContext, judge: str, **meta) -> Vote:
    fn = parse_employer_vote if direction == S.EMPLOYER else parse_candidate_vote
    return fn(entry, ctx, judge, **meta)


# ------------------------------------------------------------------------------- aggregation
def aggregate_direction(votes: list[Vote], *, human=None, min_valid: int = 2, auto_unknown: str | None = None) -> dict:
    """One direction. ``human``: adjudicated label (1/0/None) or the string 'unset'/absent."""
    valid = [v for v in votes if v.valid]
    c = Counter("unknown" if v.label is None else v.label for v in valid)
    counts = {
        "1": c.get(1, 0),
        "0": c.get(0, 0),
        "unknown": c.get("unknown", 0),
        "invalid": len(votes) - len(valid),
    }
    # ``human`` is absent (None), a label 1/0, or the string "unknown" (adjudicated as unknown).
    if human in (0, 1):
        return {"label": human, "status": "human_adjudicated", "counts": counts}
    if human == "unknown":
        return {"label": None, "status": "human_adjudicated", "counts": counts}
    if auto_unknown:  # e.g. "no_stated_preference": decided without a model; never a rejection
        return {
            "label": None,
            "status": "consensus_unknown",
            "counts": counts,
            "basis": auto_unknown,
        }
    if len(valid) < min_valid:
        return {"label": None, "status": "insufficient_valid_votes", "counts": counts}
    c1, c0, cu = counts["1"], counts["0"], counts["unknown"]
    top_label, top = (1, c1) if c1 >= c0 else (0, c0)
    other_binary = c0 if top_label == 1 else c1
    if cu >= 2 and cu > top:
        return {"label": None, "status": "consensus_unknown", "counts": counts}
    if top >= 2 and top > other_binary and top > cu:
        status = "unanimous" if other_binary == 0 and cu == 0 else "majority"
        return {"label": top_label, "status": status, "counts": counts}
    return {"label": None, "status": "unresolved", "counts": counts}


def pair_labels(votes_by_direction: dict, human: dict | None = None) -> dict:
    """Aggregate both directions independently and classify the pair."""
    human = human or {}
    out = {d: aggregate_direction(votes_by_direction.get(d, []), human=human.get(d)) for d in S.DIRECTIONS}
    e, c = out[S.EMPLOYER]["label"], out[S.CANDIDATE]["label"]
    out["pair_status"] = S.classify_pair(e, c)
    out["confirmed_one_sided"] = S.is_confirmed_one_sided(e, c)
    return out


def order_flip_rate(votes_a: list[Vote], votes_b: list[Vote]) -> dict:
    """Same judge, same pairs, two shuffled presentations: how often does the verdict change?"""
    b = {(v.job_id, v.profile_id, v.direction, v.judge): v for v in votes_b if v.valid}
    n = flips = 0
    for v in votes_a:
        k = (v.job_id, v.profile_id, v.direction, v.judge)
        if v.valid and k in b:
            n += 1
            flips += v.label != b[k].label
    return {"compared": n, "flips": flips, "flip_rate": (flips / n) if n else None}
