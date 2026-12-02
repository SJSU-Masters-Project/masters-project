"""Base extraction, requirements, evidence sets and coverage scores, as in the screening study.

Ported from the study's `base.py` (documents, linked_rows, job_requirements, profile_evidence), `configurations.py`
(evidence_sets, check_nesting, context_of and its constants), `rescore.py` (scores from stored records) and the
query and re-ranking rules of `knowledge.py`. Logic and constants are unchanged.
"""
import re

import numpy as np
import pandas as pd

from screening.extract import extract, segments
from screening.link import THRESHOLD
from screening.score import add_evidence, requirements, score, section_kind, sections

OCCUPATION_THRESHOLD = 0.55  # ESCOX occupation default
PASSAGE_CANDIDATES = 3  # skills offered to term resolution from each retrieved passage (screening.mechanisms)
SPAN_COLUMNS = ["doc_id", "start", "end", "text", "kind", "nearest", "similarity"]


def documents(ids, texts, taggers, linker):
    """One row per span with its closest ESCO skill and similarity."""
    spans = extract(texts, taggers)
    unique = sorted({s.text for doc in spans for s in doc})
    best = dict(zip(unique, linker.nearest(unique)))
    rows = [(i, s.start, s.end, s.text, s.kind, *best[s.text]) for i, doc in zip(ids, spans) for s in doc]
    return pd.DataFrame(rows, columns=SPAN_COLUMNS)


def linked_rows(spans, threshold):
    return [(r, r.nearest if r.similarity > threshold else None) for r in spans.itertuples(index=False)]


def job_requirements(job_text, job_spans, threshold=THRESHOLD, optional_weight=0.5):
    """({job_id: {uri: weight}}, {job_id: share of non-excluded job spans that fail to link})."""
    reqs, fail = {}, {}
    for jid, g in job_spans.groupby("doc_id"):
        secs = sections(job_text[jid])
        kept = [(s, u) for s, u in linked_rows(g, threshold) if section_kind(secs, s.start) != "excluded"]
        reqs[jid] = requirements(job_text[jid], kept, optional_weight)
        fail[jid] = float(np.mean([u is None for _, u in kept])) if kept else None
    return reqs, fail


def profile_evidence(prof_spans, threshold=THRESHOLD):
    """{profile_id: {uri: 1.0}} for the base configuration."""
    return {pid: {u: 1.0 for _, u in linked_rows(g, threshold) if u} for pid, g in prof_spans.groupby("doc_id")}


def contains(big, small):
    return all(big.get(u, 0.0) >= w for u, w in small.items())


def evidence_sets(base, resolved, inferred_base, inferred_both, omega):
    e_b = dict(base)
    e_bu = dict(e_b)
    for u in resolved:
        add_evidence(e_bu, u, 1.0)
    e_bt = dict(e_b)
    for u in inferred_base:
        add_evidence(e_bt, u, omega)
    e_btu = dict(e_bu)
    for u in [*inferred_base, *inferred_both]:
        add_evidence(e_btu, u, omega)
    return {"B": e_b, "BU": e_bu, "BT": e_bt, "BTU": e_btu}


def check_nesting(sets):
    return (contains(sets["BU"], sets["B"]) and contains(sets["BTU"], sets["BU"])
            and contains(sets["BT"], sets["B"]) and contains(sets["BTU"], sets["BT"]))


def context_of(text, start):
    for seg in segments(text):
        if seg and seg[0][1] <= start < seg[-1][2]:
            return text[seg[0][1]:seg[-1][2]]
    return ""


def scores(pairs, reqs, base_ev, resolutions, inferences, omega=0.5):
    """Scores of every pair from stored term resolutions and inferences, without calling any model, and the
    count of pairs whose evidence sets fail nesting. `pairs` has job_id, profile_id and in_category."""
    res, inf = resolutions, inferences
    resolved = res[res.outcome == "esco_skill"].groupby("profile_id").uri.apply(set).to_dict() if len(res) else {}
    ok = inf[inf.status == "inferred"] if len(inf) else inf
    by_pair = {k: g for k, g in ok.groupby(["job_id", "profile_id"])} if len(ok) else {}
    rows, violations = [], 0
    for r in pairs.itertuples(index=False):
        sel = by_pair.get((r.job_id, r.profile_id))
        sets = evidence_sets(base_ev.get(r.profile_id, {}), resolved.get(r.profile_id, set()),
                             list(sel.loc[sel.run == "base", "uri"]) if sel is not None else [],
                             list(sel.loc[sel.run == "both", "uri"]) if sel is not None else [], omega)
        nested = check_nesting(sets)
        violations += not nested
        req = reqs.get(r.job_id, {})
        rows.append({"job_id": r.job_id, "profile_id": r.profile_id, "in_category": r.in_category, "nested": nested,
                     **{f"score_{k}": score(req, v) for k, v in sets.items()}})
    return pd.DataFrame(rows), violations


STOP = set("a an and are as at be by for from in into is it of on or the to with without via using use used "
           "work working".split())
MAX_WORDS = 6


def query_words(query):
    """The words a knowledge search uses: lower-cased word characters, stop words dropped, first MAX_WORDS kept."""
    return [w for w in dict.fromkeys(re.findall(r"\w+", query.lower())) if w not in STOP][:MAX_WORDS]


def rerank(hits, context, encoder, k=3):
    """Hits re-ranked by how close their title, short description and the first 300 characters of the lead are
    to the sentence the term appears in. `encoder(texts)` returns L2-normalised vectors. Without context the
    search order is kept."""
    if not hits or not context.strip():
        return hits[:k]
    texts = [f"{h['title']}. {h['description'] or ''}. {(h['abstract'] or '')[:300]}" for h in hits]
    vecs = encoder([context] + texts)
    sims = vecs[1:] @ vecs[0]
    order = sorted(range(len(hits)), key=lambda i: (-float(sims[i]), i))
    return [dict(hits[i], context_similarity=float(sims[i])) for i in order[:k]]
