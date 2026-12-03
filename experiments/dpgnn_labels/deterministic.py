"""Deterministic cue detectors and literal hard-constraint flags (no model, no labels).

These are REGEX CUE PROXIES. They are used for (a) measuring how often a preference or posting
statement exists at all (coverage), (b) stratifying the pilot, and (c) flagging obvious
literal conflicts for audit. They are NOT labels and are never counted as judge votes; their
precision has not been measured (that needs human review of the pilot).
"""

from __future__ import annotations

import re

DIMENSIONS = (
    "work_mode",
    "location",
    "employment_type",
    "compensation",
    "company_type",
    "role_words",
    "tech_stack",
)
CONDITIONS = ("work_mode", "location", "employment_type", "compensation", "company_type")
BIT = {name: 1 << i for i, name in enumerate(DIMENSIONS)}

_P = {
    "work_mode": r"\b(remote(ly)?|work(ing)? from home|wfh|hybrid|on[- ]?site|in[- ]office|office[- ]based|office)\b",
    "location": r"\b(relocat\w*|abroad|visa|work permit|based in|located in|location|country|city)\b",
    "employment_type": r"\b(full[- ]?time|part[- ]?time|contract(or)?|freelanc\w*|b2b|intern(ship)?|fixed[- ]term|permanent)\b",
    "compensation": r"(\$\s?\d|\d\s?\$|\b\d+\s?k\b|\b(usd|eur|uah|salary|compensation|net|gross|per month|/month|hourly)\b)",
    "company_type": r"\b(product( company)?|start-?up|outsourc\w*|outstaff\w*|agency|enterprise|corporation|consultanc\w*|saas)\b",
    "tech_stack": r"\b(python|java(script)?|typescript|c\+\+|c#|\.net|php|ruby|golang|go|rust|scala|kotlin|swift|react|angular|vue|node(\.js)?|django|flask|spring|sql|postgres(ql)?|mysql|mongodb|redis|kafka|docker|kubernetes|aws|azure|gcp|linux|git|selenium|figma|unity|ios|android|flutter|devops|machine learning|data science|qa)\b",  # noqa: E501
    "role_words": r"\b(developer|engineer|manager|designer|analyst|tester|qa|devops|architect|lead|specialist|administrator|recruiter|writer|scientist)\b",
}
CUES = {k: re.compile(v, re.IGNORECASE) for k, v in _P.items()}
HARD_CUE = re.compile(
    r"\b(only|must|exclusively|required|strictly|not interested|no outsourc\w*|do not|don't|never)\b",
    re.IGNORECASE,
)
LOOKING_FOR_PHRASE = re.compile(r"\blooking for\b", re.IGNORECASE)
_NEG = re.compile(r"\b(no|not|non|without|never|cannot|can't|don't|doesn't)\b", re.IGNORECASE)
_CLAUSE_BREAK = re.compile(r"[.;,!?:\n]")


def dimension_mask(text: str) -> int:
    """Bitmask of the dimensions for which ``text`` contains an explicit cue word."""
    m = 0
    for name, rx in CUES.items():
        if rx.search(text or ""):
            m |= BIT[name]
    return m


def has_hard_cue(text: str) -> bool:
    return bool(HARD_CUE.search(text or ""))


def _negated(text: str, pos: int) -> bool:
    """A negation word earlier in the same clause (within 30 characters) negates the cue."""
    window = text[max(0, pos - 30) : pos]
    parts = _CLAUSE_BREAK.split(window)
    return bool(_NEG.search(parts[-1])) if parts else False


def work_modes(text: str) -> set[str]:
    """Explicit, un-negated work-mode words. Ambiguous (negated) mentions are dropped."""
    found = set()
    for m in CUES["work_mode"].finditer(text or ""):
        word = m.group(0).lower()
        if _negated(text or "", m.start()):
            continue
        if word.startswith("remote") or "home" in word or word == "wfh":
            found.add("remote")
        elif word == "hybrid":
            found.add("hybrid")
        else:
            found.add("office")
    return found


def work_mode_flag(preference_text: str, posting_text: str) -> str | None:
    """Literal work-mode comparison. Returns a flag only when BOTH sides are unambiguous."""
    pref, post = work_modes(preference_text), work_modes(posting_text)
    if len(pref) != 1 or len(post) != 1:
        return None
    (p,), (q,) = tuple(pref), tuple(post)
    if p == q:
        return "work_mode_match"
    if p == "remote" and q == "office":
        return "work_mode_conflict_hard" if has_hard_cue(preference_text) else "work_mode_conflict_soft"
    if p == "office" and q == "remote":
        return "work_mode_conflict_soft"
    return "work_mode_partial"


def parse_years(value) -> float | None:
    if value is None:
        return None
    m = re.search(r"\d+(?:[.,]\d+)?", str(value))
    return float(m.group(0).replace(",", ".")) if m else None


def experience_gap_flag(job_exp_years, profile_exp_years) -> str | None:
    """Rubric rule 3 literal check on the STRUCTURED fields: candidate years < required - 1."""
    need, have = parse_years(job_exp_years), parse_years(profile_exp_years)
    if need is None or have is None or need <= 0:
        return None
    return "experience_gap_ge2" if have < need - 1 else "experience_ok"
