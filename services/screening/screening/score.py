# Ported from the screening study's code (what-screening-cannot-read); logic, constants and prompts unchanged.
"""Job requirements and the screening score.

Requirements. A posting is divided by its section headings (a short line of its own ending in a colon, a line
wrapped in bold marks, or a markdown heading; see `heading_text`). Skills found in a section whose heading marks it as
optional ("will be a plus", "nice to have", ...) are optional requirements; skills in sections about what the
employer offers or about the company are not requirements; every other skill, including all skills in postings
without headings, is a required one. A skill that appears in several places keeps its highest weight.

Score. Weighted requirement coverage (a declared design choice of this study, not a vendor formula):

    score(c, j) = sum_r w_r * credit(r, c) / sum_r w_r,    credit(r, c) = max over evidence for r of its weight

Evidence that links to the requirement's ESCO concept (directly, or through term resolution restoring a link)
has weight 1; evidence without a direct concept match (an inferred skill) has the single shared weight omega
(0.5 in the main analysis).
Credit is the maximum over evidence, never a sum, so the score never decreases when evidence is added.
"""
import re

LINE = re.compile(r"^[^\r\n]*", re.M)
ATX = re.compile(r"#{1,6}[ \t]+")
# one to three characters other than letters, digits, '_', spaces, '*', '#', ':', a dash, '\u2022' or '\u00b7'
# (emoji and symbols), with the spaces after them
DECORATION = re.compile(r"[^\w\s*#:\-\u2022\u00b7\u2013\u2014]{1,3}[ \t]*")


def heading_text(line):
    """The heading's text when the line is a section heading, else None. A heading is a line of its own (CRLF or LF;
    runs of Unicode spaces read as one space and the zero-width space U+200B dropped), optionally after one to six '#'
    and a space, whose text (marks removed) has 2 to 60 characters and no other colon, in one of these forms: "Heading:"
    (asterisks anywhere in it are ignored, as in "**Heading:**", "**Heading**:", "**Heading: **" or "*Heading:*"), a
    line wrapped in bold marks "**Heading**", or any such text after markdown '#' marks. A heading that ends in a colon
    may start with any characters; up to three leading emoji or symbol characters are dropped from its text ("\u2705
    **We offer:**" gives "We offer"). A line without a colon may not start with them, so decorated bold list items are
    not headings. A list item starting with a dash or bullet is never a heading without a colon."""
    s = " ".join(line.replace("\u200b", "").split())
    atx = ATX.match(s)
    if atx:
        s = s[atx.end():]
    bare = s.replace("*", "").strip()
    colon = bare.endswith(":")
    if colon and DECORATION.match(bare):
        bare = DECORATION.sub("", bare, count=1)
    bold = s.startswith("**") and (s.endswith("**") or s.endswith("**:"))
    t = bare[:-1].strip() if colon else bare
    if not (colon or bold or atx) or not 2 <= len(t) <= 60 or ":" in t:
        return None
    return t


OPTIONAL = re.compile(r"\b(plus|nice|good to have|desirable|preferred|advantage|advantages|bonus|optional|"
                      r"preferences)\b", re.I)
EXCLUDED = re.compile(r"\b(we offer|offer|offers|benefits?|perks|about us|about the company|about company|"
                      r"what'?s in it|working conditions|why join)\b", re.I)


def sections(text):
    """[(start, kind)] in order, kind in {"required", "optional", "excluded"}; text before the first heading is
    required."""
    out = [(0, "required")]
    for m in LINE.finditer(text):
        head = heading_text(m.group())
        if head is None:
            continue
        kind = "optional" if OPTIONAL.search(head) else "excluded" if EXCLUDED.search(head) else "required"
        out.append((m.start(), kind))
    return out


def section_kind(secs, offset):
    kind = "required"
    for start, k in secs:
        if start > offset:
            break
        kind = k
    return kind


def requirements(text, linked_spans, optional_weight=0.5):
    """{uri: weight} from (span, uri) pairs of a posting; spans in excluded sections are dropped."""
    secs, out = sections(text), {}
    for span, uri in linked_spans:
        if uri is None:
            continue
        kind = section_kind(secs, span.start)
        if kind == "excluded":
            continue
        w = 1.0 if kind == "required" else optional_weight
        out[uri] = max(out.get(uri, 0.0), w)
    return out


def score(reqs, evidence):
    """reqs {uri: weight}; evidence {uri: credit weight in [0, 1]}. None when the job has no requirements."""
    total = sum(reqs.values())
    if not total:
        return None
    return sum(w * evidence.get(uri, 0.0) for uri, w in reqs.items()) / total


def add_evidence(evidence, uri, weight):
    """Evidence update under the max rule: a requirement keeps its highest-weight route."""
    if weight > evidence.get(uri, 0.0):
        evidence[uri] = weight
    return evidence
