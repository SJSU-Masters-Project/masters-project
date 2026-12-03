"""Exact top-K from completed, pinned MiniLM embeddings in both directions."""

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from pipeline import digest, write_csv


def load_cache(path):
    meta = json.loads((path / "dense_metadata.json").read_text())
    if meta["status"] != "complete":
        raise ValueError("dense cache is not complete")
    vectors = {}
    ids = {}
    positions = {}
    for side in ("job", "profile"):
        vector_path = path / f"{side}_embeddings.npy"
        id_path = path / f"{side}_ids.csv"
        if (
            digest(vector_path) != meta["embedding_file_sha256"][side]
            or digest(id_path) != meta["id_file_sha256"][side]
        ):
            raise ValueError("dense cache integrity failure")
        with id_path.open(newline="", encoding="utf-8") as f:
            ids[side] = [r["entity_id"] for r in csv.DictReader(f)]
        vectors[side] = np.load(vector_path, mmap_mode="r", allow_pickle=False)
        if (
            len(ids[side]) != meta["counts"][side]
            or vectors[side].shape != (len(ids[side]), 384)
            or len(set(ids[side])) != len(ids[side])
        ):
            raise ValueError("dense cache ID/shape mismatch")
        positions[side] = {ident: i for i, ident in enumerate(ids[side])}
    return meta, vectors, ids, positions


def rank_dense(vectors, target_ids, query_vec, k):
    if k <= 0:
        raise ValueError("top-k must be positive")
    scores = vectors @ query_vec
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite embedding score")
    limit = min(k, len(scores))
    if not limit:
        return []
    cutoff = np.partition(scores, len(scores) - limit)[len(scores) - limit]
    eligible = np.flatnonzero(scores >= cutoff)
    ordered = sorted(eligible, key=lambda i: (-float(scores[i]), target_ids[i]))[:limit]
    return [(target_ids[i], float(scores[i])) for i in ordered]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dense", type=Path, required=True)
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--split-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--top-k", type=int, default=10)
    a = p.parse_args()
    meta, vectors, ids, positions = load_cache(a.dense)
    with a.queries.open(newline="", encoding="utf-8") as f:
        queries = list(csv.DictReader(f))
    with a.split_manifest.open(newline="", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    splits = {(row["side"], row["entity_id"]): row["split"] for row in manifest}
    if len(splits) != len(manifest):
        raise ValueError("duplicate split manifest ID")
    for side in ("job", "profile"):
        if set(ids[side]) != {ident for doc_side, ident in splits if doc_side == side}:
            raise ValueError("dense cache does not match the split manifest")
    runs = []
    times = []
    for q in queries:
        if q["direction"] not in {"candidate_to_job", "employer_to_candidate"}:
            raise ValueError("unknown retrieval direction")
        source, target = (
            ("profile", "job")
            if q["direction"] == "candidate_to_job"
            else ("job", "profile")
        )
        if splits.get((source, q["query_id"])) != q["split"]:
            raise ValueError("query split does not match the frozen manifest")
        start = time.monotonic()
        hits = rank_dense(
            vectors[target],
            ids[target],
            vectors[source][positions[source][q["query_id"]]],
            a.top_k,
        )
        times.append(time.monotonic() - start)
        for i, (target_id, score) in enumerate(hits, 1):
            runs.append(
                {
                    "direction": q["direction"],
                    "query_id": q["query_id"],
                    "target_id": target_id,
                    "method": "minilm_cosine_v1",
                    "rank": i,
                    "score": score,
                    "split": q["split"],
                }
            )
    a.output.mkdir(parents=True, exist_ok=True)
    path = a.output / "dense_retrieval_runs.csv"
    write_csv(
        path,
        ["direction", "query_id", "target_id", "method", "rank", "score", "split"],
        runs,
    )
    m = {
        "method": "minilm_cosine_v1",
        "exact_search": True,
        "top_k": a.top_k,
        "query_count": len(queries),
        "rows": len(runs),
        "counts_by_direction": dict(Counter(r["direction"] for r in runs)),
        "mean_query_seconds": round(sum(times) / len(times), 4) if times else None,
        "max_query_seconds": round(max(times), 4) if times else None,
        "runs_sha256": digest(path),
        "query_manifest_sha256": digest(a.queries),
        "split_sha256": digest(a.split_manifest),
        "dense_identity": meta["identity"],
        "index_counts": meta["counts"],
    }
    (a.output / "dense_retrieval_metadata.json").write_text(
        json.dumps(m, indent=2) + "\n"
    )
    print(
        json.dumps({"rows": len(runs), "mean_query_seconds": m["mean_query_seconds"]})
    )


if __name__ == "__main__":
    main()
