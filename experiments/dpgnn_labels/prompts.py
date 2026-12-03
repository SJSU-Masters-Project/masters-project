"""Blind, direction-specific prompts.

A judge sees ONLY what its question needs:

* employer -> candidate: posting (title + text) and the résumé with the candidate's stated
  preference masked. Never a preference, a retrieval rank, a baseline score or any other verdict.
* candidate -> job: the posting and the candidate's own preference statement. Never the résumé
  body, the employer verdict, a retrieval rank or any other judge's answer.

Candidates are shown as C1, C2, ... in a seeded shuffled order; native ids stay out of the prompt
except the job id (as in the original panel). Nothing here calls a model: ``build_batch_prompt``
returns text plus the provenance needed to parse and audit the answer later.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

from . import schema as S
from .sources import employer_view_cv, text_sha256
from .votes import PairContext, parse_vote

RUBRIC_DIR = Path(__file__).resolve().parent / "rubrics"
RUBRIC_FILES = {S.EMPLOYER: "employer_to_candidate.v1.md", S.CANDIDATE: "candidate_to_job.v1.md"}
MAX_CHARS = 6000  # per document, a documented truncation (never silent: see ``truncations``)


def rubric_text(direction: str) -> str:
    return (RUBRIC_DIR / RUBRIC_FILES[direction]).read_text(encoding="utf-8")


def rubric_sha256(direction: str) -> str:
    return text_sha256(rubric_text(direction))


@dataclass
class BatchPrompt:
    direction: str
    job_id: str
    prompt: str
    candidate_map: dict  # "C1" -> profile_id (kept OUT of the prompt)
    order_seed: int
    rubric_version: str
    rubric_sha256: str
    prompt_sha256: str
    truncations: dict  # {"job": bool, "C1": bool, ...} documents cut at MAX_CHARS


def _clip(text: str, limit: int) -> tuple[str, bool]:
    return (text[:limit], len(text) > limit)


def build_batch_prompt(direction: str, store, job_id: str, profile_ids, *, seed: int, max_chars: int = MAX_CHARS) -> BatchPrompt:
    """One job + several candidates for one direction, candidates in a seeded shuffled order."""
    order = list(profile_ids)
    random.Random(f"{seed}:{direction}:{job_id}").shuffle(order)
    job = store.job(job_id)
    job_text, job_cut = _clip(job["Long Description"], max_chars)
    blocks, cmap, trunc = [], {}, {"job": job_cut}
    for i, pid in enumerate(order, start=1):
        prof = store.profile(pid)
        if direction == S.EMPLOYER:
            body, _ = employer_view_cv(prof)
        else:
            ctx = PairContext.build(store, job_id, pid)
            body = ctx.preference_text or "(the candidate states no preference)"
        body, cut = _clip(body, max_chars)
        cid = f"C{i}"
        cmap[cid], trunc[cid] = pid, cut
        heading = "Résumé" if direction == S.EMPLOYER else "Candidate's own statement of what they want"
        blocks.append(f"### Candidate {cid}\n#### {heading}\n{body}")
    template = rubric_text(direction)
    prompt = (
        template.replace("{job_id}", job_id)
        .replace("{job_title}", job.get("Position", ""))
        .replace("{job_text}", job_text)
        .replace("{candidates}", "\n\n".join(blocks))
    )
    return BatchPrompt(direction, job_id, prompt, cmap, seed, S.RUBRIC_VERSIONS[direction],
                       text_sha256(template), text_sha256(prompt), trunc)  # fmt: skip


def parse_batch_answer(bp: BatchPrompt, parsed: dict, store, judge: str, **meta) -> list:
    """Validate one judge answer for every candidate of a batch. Missing entries -> invalid votes."""
    from .votes import Vote

    by_cid = {}
    for e in parsed.get("candidates", []) if isinstance(parsed, dict) else []:
        if isinstance(e, dict) and e.get("candidate_id") in bp.candidate_map and e["candidate_id"] not in by_cid:
            by_cid[e["candidate_id"]] = e
    out = []
    for idx, (cid, pid) in enumerate(bp.candidate_map.items()):
        ctx = PairContext.build(store, bp.job_id, pid)
        if cid not in by_cid:
            v = Vote(
                bp.job_id,
                pid,
                bp.direction,
                judge,
                rubric_version=bp.rubric_version,
                problems=["missing_entry"],
                **meta,
            )
        else:
            v = parse_vote(bp.direction, by_cid[cid], ctx, judge, **meta)
        v.presentation_index = idx
        out.append(v)
    return out


FORBIDDEN_MARKERS = ("retrieval", "bm25", "minilm", "baseline", "other judge", "employer_label",
                     "candidate_label", "opposite direction")  # fmt: skip


def prompt_blindness_problems(bp: BatchPrompt, store) -> list[str]:
    """Static audit of a rendered prompt: no ids of candidates, no opposite-side text."""
    probs = []
    text = bp.prompt
    for cid, pid in bp.candidate_map.items():
        if pid in text:
            probs.append(f"native_profile_id_leaked:{cid}")
        prof = store.profile(pid)
        if bp.direction == S.EMPLOYER and prof.get("Looking For") and prof["Looking For"] in text:
            probs.append(f"preference_text_visible_to_employer_judge:{cid}")
        if bp.direction == S.CANDIDATE:
            body = prof["CV"]
            lf = prof.get("Looking For") or ""
            rest = body.replace(lf, "") if lf else body
            probe = rest.strip()[:60]
            if len(probe) >= 40 and probe in text:
                probs.append(f"resume_body_visible_to_candidate_judge:{cid}")
    template = rubric_text(bp.direction).lower()
    for marker in FORBIDDEN_MARKERS:  # the instructions themselves must not mention these
        if marker in template:
            probs.append(f"forbidden_marker_in_rubric:{marker}")
    return probs


def shuffle_stability_seeds(base: int, n: int = 2) -> list[int]:
    """Seeds for repeated presentations of the same batch (order-flip checks)."""
    return [base + 1000 * k for k in range(n)]


def prompt_digest(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()
