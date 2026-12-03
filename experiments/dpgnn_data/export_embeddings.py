"""Export selected native-ID feature vectors for Agent 3's NPZ interface.

Reads only a completed, integrity-checked dense cache and a pair ID CSV. This exports
features, not labels or graph edges; downstream split guards still govern training.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from dense_rank import load_cache
from pipeline import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    meta, vectors, _, positions = load_cache(args.dense)
    with args.pairs.open(newline="", encoding="utf-8") as handle:
        pairs = list(csv.DictReader(handle))
    ids = {
        "job": sorted({row["job_id"] for row in pairs}),
        "profile": sorted({row["profile_id"] for row in pairs}),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for side in ("job", "profile"):
        if any(ident not in positions[side] for ident in ids[side]):
            raise ValueError(f"{side} ID not present in dense cache")
        path = args.output / f"{side}_minilm.npz"
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
        matrix = np.asarray(
            vectors[side][[positions[side][ident] for ident in ids[side]]],
            dtype=np.float32,
        )
        if matrix.shape != (len(ids[side]), 384) or not np.isfinite(matrix).all():
            raise ValueError("invalid exported feature matrix")
        np.savez(path, ids=np.asarray(ids[side]), embeddings=matrix)
        outputs[side] = {"count": len(ids[side]), "sha256": digest(path)}
    record = {
        "dense_identity": meta["identity"],
        "pairs_sha256": digest(args.pairs),
        "outputs": outputs,
        "warning": "Features do not grant permission to include held-out labels or edges in training.",
    }
    (args.output / "feature_export_metadata.json").write_text(
        json.dumps(record, indent=2) + "\n"
    )
    print(json.dumps({"outputs": outputs}))


if __name__ == "__main__":
    main()
