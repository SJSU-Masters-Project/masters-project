"""Extract per-pair ESCO (+ Stage-U OOV) skills for ATSW ablations and DPGNN pair features.

Produces ``atsw_pairs.jsonl`` in the exact schema expected by ``experiments.atsw.ablations``:
    {
      "job_id": str,
      "profile_id": str,
      "resume_length": int,
      "candidate_skills": [{"uri", "evidence_verified", "verbatim_quote", "reuse_level"}],
      "job_requirements": [{"uri", "importance": "required" | "preferred"}],
    }

Strictly excludes ``test`` and ``historical`` splits by default and verifies that every
emitted ``verbatim_quote`` is an exact substring of the candidate's raw CV text.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from experiments.atsw.contracts import ATSWConfig
from experiments.atsw.djinni_corpus_stats import PhraseMatcher, aliases, clean, load_skills
from experiments.atsw.screening_adapter import (
    CandidateSkill,
    JobRequirement,
    make_weight_fn,
    score_candidate_job_max_alignment,
)

PREFERRED_HEADER = re.compile(
    r"\b(?:nice\s+to\s+have|would\s+be\s+a\s+plus|will\s+be\s+a\s+plus|"
    r"as\s+a\s+plus|bonus\s+points?|preferred\s+qualifications?|optional\s+skills?)\s*[:\-]?",
    re.I,
)
NEXT_SECTION_HEADER = re.compile(
    r"(?:^|\n)\s*(?:requirements?|qualifications?|responsibilities|what\s+you(?:'ll|\s+will)\s+do|"
    r"we\s+offer|what\s+we\s+offer|benefits|about\s+(?:us|the\s+company|the\s+role)|our\s+offer)\s*:",
    re.I,
)
PREFERRED_LINE_CUE = re.compile(
    r"\b(?:nice\s+to\s+have|would\s+be\s+a\s+plus|will\s+be\s+a\s+plus|"
    r"is\s+a\s+plus|as\s+a\s+plus|bonus|optional|preferred|desirable)\b",
    re.I,
)


def _preferred_spans(norm_text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for match in PREFERRED_HEADER.finditer(norm_text):
        end_m = NEXT_SECTION_HEADER.search(norm_text, match.end())
        spans.append((match.start(), end_m.start() if end_m else len(norm_text)))
    offset = 0
    for line in norm_text.splitlines(keepends=True):
        if PREFERRED_LINE_CUE.search(line):
            spans.append((offset, offset + len(line)))
        offset += len(line)
    return spans


def _in_spans(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    return any(s <= start and end <= e for s, e in spans)


def _verbatim_quote(raw_text: str, start: int, end: int, surface: str, window: int = 40) -> str:
    """Return an exact verbatim substring of ``raw_text`` covering the matched surface."""
    if not raw_text:
        return ""
    if len(clean(raw_text)) == len(raw_text):
        lo = max(0, start - window)
        hi = min(len(raw_text), end + window)
        quote = raw_text[lo:hi].strip()
        if quote and quote in raw_text:
            return quote
    m = re.search(re.escape(surface), raw_text, flags=re.I)
    if m:
        lo = max(0, m.start() - window)
        hi = min(len(raw_text), m.end() + window)
        quote = raw_text[lo:hi].strip()
        if quote and quote in raw_text:
            return quote
    return ""


def extract_candidate_skills(
    cv_text: str,
    matcher: PhraseMatcher,
    reuse_by_uri: dict[str, list[str]],
) -> list[dict]:
    """Extract deduplicated, quote-verified skills from a candidate CV."""
    best: dict[str, tuple[int, dict]] = {}
    for start, end, uri, phrase in matcher.find(cv_text):
        quote = _verbatim_quote(cv_text, start, end, phrase)
        verified = bool(quote and quote in cv_text)
        span_len = end - start
        prev = best.get(uri)
        if prev is None or (verified and not prev[1]["evidence_verified"]) or span_len > prev[0]:
            reuse = reuse_by_uri.get(uri)
            if reuse is None and str(uri).startswith("oov:"):
                reuse = ["sector-specific"]
            best[uri] = (
                span_len,
                {
                    "uri": uri,
                    "evidence_verified": verified,
                    "verbatim_quote": quote if verified else "",
                    "reuse_level": list(reuse or []),
                },
            )
    return [best[u][1] for u in sorted(best)]


def extract_job_requirements(job_text: str, matcher: PhraseMatcher) -> list[dict]:
    """Extract deduplicated job requirements classified as required vs preferred."""
    norm = clean(job_text)
    pref_spans = _preferred_spans(norm)
    importance_by_uri: dict[str, str] = {}
    for start, end, uri, _ in matcher.find(job_text):
        imp = "preferred" if _in_spans(start, end, pref_spans) else "required"
        if importance_by_uri.get(uri) != "required":
            importance_by_uri[uri] = imp
    return [{"uri": uri, "importance": importance_by_uri[uri]} for uri in sorted(importance_by_uri)]


def extract_pairs_jsonl(
    *,
    pool_csv: Path,
    jobs_jsonl: Path,
    profiles_jsonl: Path,
    skills_jsonl: Path,
    out_jsonl: Path,
    include_oov_lexicon: bool = True,
    allowed_splits: tuple[str, ...] = ("train", "validation"),
) -> dict:
    """Build ``atsw_pairs.jsonl`` for all allowed-split pairs in ``pool_csv``."""
    skills = load_skills(skills_jsonl)
    reuse_by_uri = {str(r["uri"]): list(r.get("reuse_level") or []) for r in skills}
    surface, _ = aliases(skills, include_oov_lexicon=include_oov_lexicon)
    matcher = PhraseMatcher(surface)

    jobs_text: dict[str, str] = {}
    with Path(jobs_jsonl).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            jobs_text[str(r["id"])] = f"{r.get('Position', '')}\n{r.get('Long Description', '')}"

    profiles_text: dict[str, str] = {}
    with Path(profiles_jsonl).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            profiles_text[str(r["id"])] = str(r.get("CV", ""))

    cand_cache: dict[str, tuple[int, list[dict]]] = {}
    job_cache: dict[str, list[dict]] = {}

    rows_out: list[dict] = []
    skipped_splits = 0
    seen_pairs: set[tuple[str, str]] = set()
    with Path(pool_csv).open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            split = row.get("split")
            if split is not None and split not in allowed_splits:
                skipped_splits += 1
                continue
            jid, pid = str(row["job_id"]), str(row["profile_id"])
            if (jid, pid) in seen_pairs:
                continue
            seen_pairs.add((jid, pid))
            if pid not in cand_cache:
                cv = profiles_text.get(pid, "")
                cand_cache[pid] = (
                    len(cv.split()),
                    extract_candidate_skills(cv, matcher, reuse_by_uri),
                )
            if jid not in job_cache:
                job_cache[jid] = extract_job_requirements(jobs_text.get(jid, ""), matcher)
            res_len, c_skills = cand_cache[pid]
            rows_out.append(
                {
                    "job_id": jid,
                    "profile_id": pid,
                    "resume_length": res_len,
                    "candidate_skills": c_skills,
                    "job_requirements": job_cache[jid],
                }
            )

    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in rows_out:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")

    n_with_cand = sum(1 for r in rows_out if r["candidate_skills"])
    n_with_reqs = sum(1 for r in rows_out if r["job_requirements"])
    n_scorable = sum(1 for r in rows_out if r["candidate_skills"] and r["job_requirements"])
    avg_cand = sum(len(r["candidate_skills"]) for r in rows_out) / max(1, len(rows_out))
    avg_reqs = sum(len(r["job_requirements"]) for r in rows_out) / max(1, len(rows_out))
    return {
        "pairs_written": len(rows_out),
        "skipped_splits": skipped_splits,
        "pairs_with_candidate_skills": n_with_cand,
        "pairs_with_job_requirements": n_with_reqs,
        "scorable_pairs": n_scorable,
        "avg_candidate_skills": round(avg_cand, 2),
        "avg_job_requirements": round(avg_reqs, 2),
        "include_oov_lexicon": include_oov_lexicon,
        "out_jsonl": str(out_path),
    }


def build_dpgnn_pair_features(
    pairs_jsonl: Path,
    taxonomy,
    subst,
    *,
    config: ATSWConfig | None = None,
) -> dict[tuple[str, str], list[float]]:
    """Compute the 5-D ATSW structural pair-feature vector for every pair in ``pairs_jsonl``."""
    cfg = config or ATSWConfig()
    weight_fn = make_weight_fn(taxonomy, subst, cfg)
    out: dict[tuple[str, str], list[float]] = {}
    with Path(pairs_jsonl).open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            key = (str(r["job_id"]), str(r["profile_id"]))
            c_skills = [
                CandidateSkill(
                    str(s["uri"]),
                    s.get("evidence_verified") is True,
                    s.get("verbatim_quote") or "",
                    tuple(s["reuse_level"])
                    if isinstance(s.get("reuse_level"), list)
                    else s.get("reuse_level"),
                )
                for s in (r.get("candidate_skills") or [])
            ]
            j_reqs = [
                JobRequirement(str(req["uri"]), str(req["importance"]))
                for req in (r.get("job_requirements") or [])
            ]
            res = score_candidate_job_max_alignment(c_skills, j_reqs, weight_fn, config=cfg)
            out[key] = [float(x) for x in res["pair_features"]]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", type=Path, required=True, help="judging_pool.csv")
    ap.add_argument("--jobs-text", type=Path, required=True, help="jobs_text.jsonl")
    ap.add_argument("--profiles-text", type=Path, required=True, help="profiles_text.jsonl")
    ap.add_argument("--skills", type=Path, required=True, help="ESCO v1.2.1 skills.jsonl")
    ap.add_argument("--out", type=Path, required=True, help="output atsw_pairs.jsonl")
    ap.add_argument(
        "--no-oov-lexicon",
        action="store_true",
        help="Disable curated Stage-U OOV tech lexicon (use pure ESCO surfaces only)",
    )
    ap.add_argument("--splits", nargs="+", default=["train", "validation"])
    args = ap.parse_args(argv)
    summary = extract_pairs_jsonl(
        pool_csv=args.pool,
        jobs_jsonl=args.jobs_text,
        profiles_jsonl=args.profiles_text,
        skills_jsonl=args.skills,
        out_jsonl=args.out,
        include_oov_lexicon=not args.no_oov_lexicon,
        allowed_splits=tuple(args.splits),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
