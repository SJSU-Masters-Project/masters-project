"""Validate public-ID joins, ranking contracts and partition isolation, no text printed."""

import argparse
import csv
import json
import math
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from pipeline import digest, pair_partition, partition_group, training_eligible

p = argparse.ArgumentParser()
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
root = a.output


def rows(name):
    with (root / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


manifest = rows("split_manifest.csv")
split = {(r["side"], r["entity_id"]): r["split"] for r in manifest}
assert len(split) == len(manifest)
groups = defaultdict(set)
for r in manifest:
    groups[r["side"], r["duplicate_group_id"]].add(r["split"])
    if r["split"] != "historical":
        assert r["split"] == partition_group(r["side"], r["duplicate_group_id"])
assert all(len(value) == 1 for value in groups.values())
conn = sqlite3.connect(root / "index.sqlite")
counts = {
    side: conn.execute("SELECT COUNT(*) FROM docs WHERE side=?", (side,)).fetchone()[0]
    for side in ("job", "profile")
}
assert counts == {"job": 141897, "profile": 210250}
assert conn.execute("SELECT count(*) FROM jobs_fts").fetchone()[0] == counts["job"]
assert (
    conn.execute("SELECT count(*) FROM profiles_fts").fetchone()[0] == counts["profile"]
)
assert len(split) == sum(counts.values())
for r in rows("retrieval_runs.csv"):
    side, target = (
        ("profile", "job")
        if r["direction"] == "candidate_to_job"
        else ("job", "profile")
    )
    assert (
        split[side, r["query_id"]] == r["split"]
        and (target, r["target_id"]) in split
        and math.isfinite(float(r["score"]))
    )
run = rows("retrieval_runs.csv")
ranks = defaultdict(list)
for r in run:
    ranks[r["direction"], r["query_id"], r["method"]].append(int(r["rank"]))
assert all(sorted(rs) == list(range(1, len(rs) + 1)) for rs in ranks.values())
pool = rows("judging_pool.csv")
sealed = rows("sealed_test_pool.csv")
pairs = set()
for r in pool + sealed:
    j, p = r["job_id"], r["profile_id"]
    key = (j, p)
    assert key not in pairs
    pairs.add(key)
    assert r["split"] == pair_partition(split["job", j], split["profile", p])
    assert r["split"] != "historical"
    if r["split"] == "train":
        assert training_eligible(split["job", j], split["profile", p])
    assert json.loads(r["sources"])
assert all(r["split"] == "test" for r in sealed)
assert all(r["split"] != "test" for r in pool)
pilot = rows("development_pilot.csv")
assert all(
    (r["job_id"], r["profile_id"]) in pairs and r["split"] == "train" for r in pilot
)
assert len({(r["job_id"], r["profile_id"]) for r in pilot}) == len(pilot)
for r in rows("shortlist_baselines.csv"):
    job, profile = (
        (r["target_id"], r["query_id"])
        if r["direction"] == "candidate_to_job"
        else (r["query_id"], r["target_id"])
    )
    assert (job, profile) in pairs
    assert math.isfinite(float(r["score"]))
for r in rows("historical_pairs.csv"):
    assert (
        r["split"] == "historical"
        and split["job", r["job_id"]] == "historical"
        and split["profile", r["profile_id"]] == "historical"
    )
near = json.loads((root / "near_duplicate_audit.json").read_text())
assert all(
    result["fresh_cross_split_prefix_groups"] == 0
    for result in near["results"].values()
)
metadata = {
    "status": "passed",
    "index_counts": counts,
    "manifest_rows": len(manifest),
    "duplicate_groups": len(groups),
    "query_count": len(ranks),
    "run_rows": len(run),
    "pool_counts": dict(Counter(r["split"] for r in pool + sealed)),
    "pilot_count": len(pilot),
    "historical_pairs": len(rows("historical_pairs.csv")),
    "fresh_cross_split_prefix_groups": 0,
    "split_sha256": digest(root / "split_manifest.csv"),
    "near_duplicate_scope": "first 160 normalized characters; not exhaustive",
}
(root / "verification.json").write_text(json.dumps(metadata, indent=2) + "\n")
print(json.dumps(metadata))
conn.close()
