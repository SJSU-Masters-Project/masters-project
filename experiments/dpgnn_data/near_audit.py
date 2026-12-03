"""Bounded near-duplicate audit: normalized 160-character prefixes, no raw text output."""

import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

import pipeline

p = argparse.ArgumentParser()
p.add_argument("--jobs", type=Path, required=True)
p.add_argument("--profiles", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
conn = sqlite3.connect(a.output / "index.sqlite")
result = {}
expected = json.loads((a.output / "index_metadata.json").read_text())["source_sha256"]
for side, path in [("job", a.jobs), ("profile", a.profiles)]:
    if pipeline.digest(path) != expected[side]:
        raise ValueError(f"{side} source digest differs from indexed source")
    splits = {
        r[0]: r[1]
        for r in conn.execute("SELECT entity_id,split FROM docs WHERE side=?", (side,))
    }
    groups = defaultdict(Counter)
    short = 0
    for row in pipeline.iter_rows(path, side):
        text = pipeline.normalized(
            row.get("Long Description" if side == "job" else "CV") or ""
        )
        if len(text) < 160:
            short += 1
            continue
        key = hashlib.sha256(text[:160].encode()).digest()
        groups[key][splits[row["id"]]] += 1
    repeated = [counter for counter in groups.values() if sum(counter.values()) > 1]
    crossing = [
        counter
        for counter in repeated
        if len([s for s in counter if s != "historical"]) > 1
    ]
    result[side] = {
        "minimum_prefix_chars": 160,
        "short_not_checked": short,
        "repeated_prefix_groups": len(repeated),
        "fresh_cross_split_prefix_groups": len(crossing),
        "fresh_cross_split_documents": sum(
            sum(n for s, n in counter.items() if s != "historical")
            for counter in crossing
        ),
        "largest_prefix_group": max(
            (sum(counter.values()) for counter in repeated), default=0
        ),
    }
(a.output / "near_duplicate_audit.json").write_text(
    json.dumps(
        {
            "scope": "exact match on normalized first 160 characters for text >=160; this detects some reused templates but is not exhaustive fuzzy or semantic detection",
            "results": result,
        },
        indent=2,
    )
    + "\n"
)
print(json.dumps(result))
