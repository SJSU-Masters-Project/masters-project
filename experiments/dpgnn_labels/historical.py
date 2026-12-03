"""Import the 1,748 existing panel judgments as HISTORICAL employer-side labels.

* ``employer_label`` = the original 0/1 label, untouched; ``candidate_label`` = null (the old
  panel never asked the candidate-side question, so it is UNKNOWN, not 0).
* ``split`` = ``historical`` (excluded from the fresh benchmark); the original train/valid/test
  tag, original pair id, original ``sources`` and ``proxy_grade`` are kept in ``provenance``.
* The old panel judged whitespace-normalized text (``docs/*.jsonl``), not the exact Parquet
  strings, and it showed the whole résumé including any ``Looking For`` text inside its first
  4,000 characters. Both facts are recorded; evidence quotes are re-located in the EXACT
  Parquet text so offsets satisfy the contract. Evidence that cannot be re-located is dropped
  and counted, never invented.
* The old rubric was literal about evidence (``workbook2_literal_interview.v0``) and the labels
  are model-panel consensus: ``label_status = historical_panel``, zero completed human spot-checks.

The original files are read only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import schema as S
from .export import build_row
from .sources import locate_preference, text_sha256
from .spans import locate_quote
from .votes import extract_json

LABEL_SOURCE_PREFIX = "historical_employer_panel_v0"
JUDGED_WINDOW_CHARS = 4000  # the old runner truncated each document at --max-chars 4000


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_final_labels(pairs_dir) -> list[dict]:
    with (Path(pairs_dir) / "final_labels.csv").open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_judge_records(pairs_dir) -> dict:
    """judge -> {pair_id: {"raw_verdict", "valid", "problems", "reason_len", "entry"}} (latest ok batch)."""
    labdir = Path(pairs_dir) / "labels"
    out = {}
    for path in sorted(labdir.glob("*.jsonl")):
        latest = {}
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("status") == "ok":
                latest[r["batch_id"]] = r
        per_pair = {}
        for r in latest.values():
            entries = {}
            try:
                parsed = extract_json(r.get("raw", ""))
                for e in parsed.get("candidates", []):
                    if isinstance(e, dict) and "candidate_id" in e:
                        entries[e["candidate_id"]] = e
            except (ValueError, json.JSONDecodeError, AttributeError):
                pass
            cmap = r["candidate_map"]
            for pid, lab in r["labels"].items():
                cid = next((c for c, p in cmap.items() if p == pid), None)
                per_pair[pid] = {
                    "raw_verdict": lab.get("raw_verdict"), "valid": lab.get("valid"),
                    "problems": sorted({p.split(":")[0] for p in lab.get("problems", [])}),
                    "entry": entries.get(cid),
                }  # fmt: skip
        out[path.stem] = per_pair
    return out


def preference_visibility(cv_text: str, looking_for: str | None) -> str:
    """Was the candidate's stated preference inside the old judges' first-4,000-character window?"""
    if not looking_for or not looking_for.strip():
        return "no_preference_field"
    span = locate_preference(cv_text, looking_for)
    if span is None:
        return "not_located"
    norm = lambda s: len(re.sub(r"\s+", " ", s).strip())  # noqa: E731
    start_n, end_n = norm(cv_text[: span.start]), norm(cv_text[: span.end])
    if end_n <= JUDGED_WINDOW_CHARS:
        return "fully_visible"
    return "partly_visible" if start_n < JUDGED_WINDOW_CHARS else "outside_window"


def recover_employer_evidence(entry, job_id, profile_id, job_text, cv_text, judge) -> tuple[list, Counter]:
    """Re-locate one judge's requirement/evidence quotes in the EXACT Parquet strings."""
    items, stats = [], Counter()
    if not isinstance(entry, dict):
        return items, stats
    for r in (entry.get("requirements") or [])[:8]:
        if not isinstance(r, dict):
            continue
        met = bool(r.get("met"))
        rq = locate_quote(job_text, str(r.get("requirement", "")))
        if rq is None:
            stats["requirement_unlocated"] += 1
        else:
            stats["requirement_located"] += 1
            items.append({
                "role": "requirement", "relation": "meets" if met else "not_met",
                "source": {"entity": "job", "entity_id": job_id, "field": "Long Description"},
                "text_sha256": text_sha256(job_text), "quote": rq.quote, "start": rq.start, "end": rq.end,
                "match_kind": rq.match_kind, "judge": judge,
            })  # fmt: skip
        ev = r.get("evidence")
        if met and ev not in (None, "", "null"):
            em = locate_quote(cv_text, str(ev))
            if em is None:
                stats["evidence_unlocated"] += 1
            else:
                stats["evidence_located"] += 1
                items.append({
                    "role": "support", "relation": "meets",
                    "source": {"entity": "profile", "entity_id": profile_id, "field": "CV"},
                    "text_sha256": text_sha256(cv_text), "quote": em.quote, "start": em.start, "end": em.end,
                    "match_kind": em.match_kind, "judge": judge,
                })  # fmt: skip
    return items, stats


def import_historical(pairs_dir, store) -> tuple[list[dict], dict]:
    """Return (rows, report). ``store`` must already hold every referenced job and profile."""
    pairs_dir = Path(pairs_dir)
    final = read_final_labels(pairs_dir)
    judges = read_judge_records(pairs_dir)
    rows, report = [], defaultdict(Counter)
    for rec in final:
        job_id, profile_id, label = rec["job_id"], rec["cv_id"], int(rec["label"])
        job_text = store.job(job_id)["Long Description"]
        prof = store.profile(profile_id)
        cv_text = prof["CV"]
        evidence, seen = [], set()
        votes = {}
        for name, per_pair in judges.items():
            j = per_pair.get(rec["pair_id"])
            if j is None:
                continue
            votes[name] = {"raw_verdict": j["raw_verdict"], "valid": j["valid"], "problem_codes": j["problems"]}
            if j["valid"] and j["raw_verdict"] == label:
                items, st = recover_employer_evidence(j["entry"], job_id, profile_id, job_text, cv_text, name)
                report["evidence_recovery"].update(st)
                for it in items:
                    k = (it["role"], it["source"]["field"], it["start"], it["end"])
                    if k not in seen:
                        seen.add(k)
                        evidence.append(it)
        visibility = preference_visibility(cv_text, prof.get("Looking For"))
        report["preference_visibility_to_old_judges"][visibility] += 1
        report["evidence_status"]["recovered" if evidence else "unrecoverable"] += 1
        report["original"][f"{rec['split']}|{rec['label_source']}|{label}"] += 1
        rows.append(build_row(
            job_id, profile_id, "historical", label, None,
            label_source=f"{LABEL_SOURCE_PREFIX}:{rec['label_source']}",
            rubric_version=f"employer={S.HISTORICAL_RUBRIC};candidate=not_judged",
            rubric_versions={S.EMPLOYER: S.HISTORICAL_RUBRIC, S.CANDIDATE: None},
            label_status={S.EMPLOYER: "historical_panel", S.CANDIDATE: "not_judged"},
            evidence={S.EMPLOYER: evidence, S.CANDIDATE: []},
            provenance={
                "original_pair_id": rec["pair_id"], "original_split": rec["split"], "original_label": label,
                "original_label_source": rec["label_source"], "original_sources": rec["sources"],
                "proxy_grade": rec["proxy_grade"], "judge_votes": votes, "native_cv_id": profile_id,
                "judged_text": "whitespace-normalized Long Description / CV, truncated at 4000 chars",
                "preference_visibility_to_old_judges": visibility,
                "human_spot_checks_completed": 0,
            },
        ))  # fmt: skip
    report_out = {
        "rows": len(rows),
        "original_label_counts": dict(Counter(str(r["employer_label"]) for r in rows)),
        "candidate_label": "null for every row (never judged)",
        "evidence_status": dict(report["evidence_status"]),
        "evidence_recovery": dict(report["evidence_recovery"]),
        "preference_visibility_to_old_judges": dict(report["preference_visibility_to_old_judges"]),
        "original_split_source_label": dict(report["original"]),
        "input_hashes": {
            "final_labels.csv": _sha256_file(pairs_dir / "final_labels.csv"),
            **{p.name: _sha256_file(p) for p in sorted((pairs_dir / "labels").glob("*.jsonl"))},
            "prompt_used.md": _sha256_file(pairs_dir / "labels" / "prompt_used.md"),
        },
    }
    return rows, report_out


def verify_preserved(rows, pairs_dir) -> dict:
    """The import must carry the original labels and pairs exactly."""
    final = read_final_labels(pairs_dir)
    orig = {(r["job_id"], r["cv_id"]): int(r["label"]) for r in final}
    got = {(r["job_id"], r["profile_id"]): r["employer_label"] for r in rows}
    return {
        "same_pairs": set(orig) == set(got),
        "same_labels": orig == got,
        "count": len(got),
        "all_candidate_labels_null": all(r["candidate_label"] is None for r in rows),
        "all_split_historical": all(r["split"] == "historical" for r in rows),
    }
