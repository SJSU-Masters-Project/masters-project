"""Shared directional-label export (the exchange format Agent 3 consumes).

Required row fields: ``job_id, profile_id, split, candidate_label, employer_label`` (each ``1``,
``0`` or JSON ``null``), ``evidence`` keyed by direction, ``rubric_version``, ``label_source``.
Extra fields are provenance: ``label_status`` per direction, ``pair_status``, ``rubric_versions``,
``provenance``. A blank/null label means UNKNOWN for that direction (never a rejection).

Files: ``<name>.jsonl`` (full rows), ``<name>.csv`` (flat; blank label cell = unknown; evidence as
JSON strings) and ``<name>.manifest.json`` (counts, hashes, schema version). Quotes are short
excerpts of local source text: keep these files out of Git.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from . import schema as S
from .sources import SOURCE_LOCK

CSV_COLUMNS = [
    "job_id", "profile_id", "split", "candidate_label", "employer_label", "pair_status",
    "rubric_version", "label_source", "candidate_label_status", "employer_label_status",
    "evidence_employer_to_candidate", "evidence_candidate_to_job",
]  # fmt: skip


def build_row(
    job_id, profile_id, split, employer, candidate, *, label_source, rubric_version,
    rubric_versions, label_status, evidence=None, provenance=None,
):  # fmt: skip
    ev = {d: list((evidence or {}).get(d, [])) for d in S.DIRECTIONS}
    return {
        "job_id": str(job_id), "profile_id": str(profile_id), "split": split,
        "candidate_label": candidate, "employer_label": employer, "evidence": ev,
        "rubric_version": rubric_version, "label_source": label_source,
        "label_status": dict(label_status), "rubric_versions": dict(rubric_versions),
        "pair_status": S.classify_pair(employer, candidate), "provenance": provenance or {},
    }  # fmt: skip


def row_from_aggregation(job_id, profile_id, split, agg, votes_by_direction, *, label_source="panel_v1"):
    """Build a row from ``votes.pair_labels`` output plus the validated votes' evidence."""
    ev = {}
    for d in S.DIRECTIONS:
        label = agg[d]["label"]
        agreeing = [v for v in votes_by_direction.get(d, []) if v.valid and v.label == label]
        items, seen = [], set()
        for v in agreeing if label is not None else []:
            for e in v.evidence:
                k = (e["role"], e["source"]["field"], e["start"], e["end"])
                if k not in seen:
                    seen.add(k)
                    items.append(e)
        ev[d] = items
    return build_row(
        job_id, profile_id, split, agg[S.EMPLOYER]["label"], agg[S.CANDIDATE]["label"],
        label_source=label_source, rubric_version=";".join(f"{k}={v}" for k, v in S.RUBRIC_VERSIONS.items()),
        rubric_versions=S.RUBRIC_VERSIONS, label_status={d: agg[d]["status"] for d in S.DIRECTIONS},
        evidence=ev, provenance={"vote_counts": {d: agg[d]["counts"] for d in S.DIRECTIONS}},
    )  # fmt: skip


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_directional_labels(rows, outdir, name="directional_labels") -> dict:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    jl, cs, mf = out / f"{name}.jsonl", out / f"{name}.csv", out / f"{name}.manifest.json"
    keys = [(r["job_id"], r["profile_id"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate_pair_in_export")
    with jl.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    with cs.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({
                "job_id": r["job_id"], "profile_id": r["profile_id"], "split": r["split"],
                "candidate_label": "" if r["candidate_label"] is None else r["candidate_label"],
                "employer_label": "" if r["employer_label"] is None else r["employer_label"],
                "pair_status": r["pair_status"], "rubric_version": r["rubric_version"],
                "label_source": r["label_source"],
                "candidate_label_status": r["label_status"].get(S.CANDIDATE, ""),
                "employer_label_status": r["label_status"].get(S.EMPLOYER, ""),
                "evidence_employer_to_candidate": json.dumps(r["evidence"][S.EMPLOYER], ensure_ascii=False),
                "evidence_candidate_to_job": json.dumps(r["evidence"][S.CANDIDATE], ensure_ascii=False),
            })  # fmt: skip
    manifest = {
        "schema_version": S.SCHEMA_VERSION,
        "rows": len(rows),
        "unique_jobs": len({r["job_id"] for r in rows}),
        "unique_profiles": len({r["profile_id"] for r in rows}),
        "splits": dict(Counter(r["split"] for r in rows)),
        "employer_label_counts": dict(Counter("null" if r["employer_label"] is None else str(r["employer_label"]) for r in rows)),
        "candidate_label_counts": dict(Counter("null" if r["candidate_label"] is None else str(r["candidate_label"]) for r in rows)),
        "pair_status_counts": dict(Counter(r["pair_status"] for r in rows)),
        "label_sources": dict(Counter(r["label_source"] for r in rows)),
        "rubric_versions": dict(Counter(r["rubric_version"] for r in rows)),
        "evidence_items": {d: sum(len(r["evidence"][d]) for r in rows) for d in S.DIRECTIONS},
        "files": {jl.name: _sha256(jl), cs.name: _sha256(cs)},
        "source_lock": SOURCE_LOCK,
        "unknown_policy": "null/blank label = unknown for that direction; never a rejection",
    }  # fmt: skip
    mf.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def read_rows(path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def validate_export(path, store=None, *, check_hashes=True) -> dict:
    """Validate every row against the contract; resolve every evidence span when a store is given."""
    rows = read_rows(path)
    problems, seen = Counter(), set()

    def resolve(src):
        if store is None:
            return None
        try:
            rec = store.job(src["entity_id"]) if src["entity"] == "job" else store.profile(src["entity_id"])
            return rec[src["field"]]
        except KeyError:
            return None

    for r in rows:
        k = (r.get("job_id"), r.get("profile_id"))
        if k in seen:
            problems["duplicate_pair"] += 1
        seen.add(k)
        for p in S.validate_label_row(r, resolve if store is not None else None):
            problems[p] += 1
    manifest_path = Path(path).with_suffix("").with_suffix(".manifest.json")
    if check_hashes and manifest_path.exists():
        recorded = json.loads(manifest_path.read_text())["files"].get(Path(path).name)
        if recorded != _sha256(Path(path)):
            problems["manifest_hash_mismatch"] += 1
    return {"rows": len(rows), "problems": dict(problems), "ok": not problems}
