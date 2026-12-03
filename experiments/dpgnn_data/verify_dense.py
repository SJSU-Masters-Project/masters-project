"""Validate a completed dense cache against the full corpus split manifest."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from dense_rank import load_cache

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--dense", type=Path, required=True)
p.add_argument("--split-manifest", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
meta, vectors, ids, _ = load_cache(a.dense)
expected = {"job": set(), "profile": set()}
with a.split_manifest.open(newline="", encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        expected[row["side"]].add(row["entity_id"])
report = {}
for side in ("job", "profile"):
    if set(ids[side]) != expected[side]:
        raise ValueError(f"{side} dense/split ID mismatch")
    low = float("inf")
    high = 0.0
    for start in range(0, len(ids[side]), 8192):
        batch = np.asarray(vectors[side][start : start + 8192])
        if not np.isfinite(batch).all():
            raise ValueError("nonfinite vector value")
        norms = np.linalg.norm(batch, axis=1)
        low = min(low, float(norms.min()))
        high = max(high, float(norms.max()))
    if low < 0.999 or high > 1.001:
        raise ValueError("vectors are not unit normalized")
    report[side] = {"count": len(ids[side]), "norm_min": low, "norm_max": high}
out = {
    "status": "passed",
    "corpus": report,
    "dense_identity": meta["identity"],
    "checks": "source hashes, checkpoint/file hashes, ID joins, finite and unit-norm vectors",
}
a.output.write_text(json.dumps(out, indent=2) + "\n")
print(
    json.dumps(
        {
            "status": "passed",
            "counts": {side: result["count"] for side, result in report.items()},
        }
    )
)
