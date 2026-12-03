"""Aggregate pilot role/category and stated-preference-field coverage without text."""

import argparse
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path

import pipeline

p = argparse.ArgumentParser()
p.add_argument("--profiles", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
expected = json.loads((a.output / "index_metadata.json").read_text())["source_sha256"][
    "profile"
]
if pipeline.digest(a.profiles) != expected:
    raise ValueError("profile source hash mismatch")
with (a.output / "development_pilot.csv").open(newline="", encoding="utf-8") as f:
    pairs = list(csv.DictReader(f))
ids = {r["profile_id"] for r in pairs}
presence = {}
for row in pipeline.iter_rows(a.profiles, "profile"):
    if row["id"] in ids:
        presence[row["id"]] = bool((row.get("Looking For") or "").strip())
if len(presence) != len(ids):
    raise ValueError("pilot profile ID join failed")
conn = sqlite3.connect(a.output / "index.sqlite")
counts = Counter()
sources = Counter()
for row in pairs:
    c = conn.execute(
        "SELECT category FROM docs WHERE side=? AND entity_id=?", ("job", row["job_id"])
    ).fetchone()
    if not c:
        raise ValueError("pilot job ID join failed")
    counts[c[0].strip() or "(missing)"] += 1
    for source in json.loads(row["sources"]):
        sources[source["method"]] += 1
m = {
    "pilot_pairs": len(pairs),
    "unique_profiles": len(ids),
    "pairs_with_nonblank_looking_for": sum(presence[r["profile_id"]] for r in pairs),
    "unique_profiles_with_nonblank_looking_for": sum(presence.values()),
    "meaning": "Only field presence; not evidence of a judgeable preference or a label.",
    "job_primary_keyword_counts": dict(
        sorted(counts.items(), key=lambda p: (-p[1], p[0]))
    ),
    "sampling_provenance_counts": dict(sources),
}
(a.output / "pilot_coverage.json").write_text(json.dumps(m, indent=2) + "\n")
print(
    json.dumps(
        {
            k: v
            for k, v in m.items()
            if k not in ("job_primary_keyword_counts", "sampling_provenance_counts")
        }
    )
)
conn.close()
