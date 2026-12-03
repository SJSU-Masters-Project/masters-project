"""Score a supplied ID-only pair shortlist in both directions with BM25.

The scores are retrieval scores, not relevance labels. Test pairs require an explicit
opt-in; historical pairs are always excluded. Original texts stay in pinned Parquets.
"""

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import pipeline


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--index-dir", type=Path, required=True)
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--profiles", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--dense-cache", type=Path)
    a = p.parse_args()
    meta = json.loads((a.index_dir / "index_metadata.json").read_text())
    for side, path in [("job", a.jobs), ("profile", a.profiles)]:
        if pipeline.digest(path) != meta["source_sha256"][side]:
            raise ValueError("pinned source digest mismatch")
    with a.pairs.open(newline="", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))
    if len({(r["job_id"], r["profile_id"]) for r in pairs}) != len(pairs):
        raise ValueError("duplicate pair")
    conn = sqlite3.connect(a.index_dir / "index.sqlite")
    docs = {
        (side, ident): (rowid, split)
        for side, ident, rowid, split in conn.execute(
            "SELECT side,entity_id,rowid,split FROM docs"
        )
    }
    dense = None
    if a.dense_cache:
        from dense_rank import load_cache

        dense = load_cache(a.dense_cache)
        if (
            dense[0]["identity"]["source_sha256"] != meta["source_sha256"]
            or dense[0]["identity"]["revision"]
            != "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        ):
            raise ValueError("dense checkpoint or source identity mismatch")
        for side in ("job", "profile"):
            if set(dense[2][side]) != {
                ident for doc_side, ident in docs if doc_side == side
            }:
                raise ValueError("dense index ID set mismatch")
    queries = defaultdict(set)
    for pair in pairs:
        job, profile = pair["job_id"], pair["profile_id"]
        if ("job", job) not in docs or ("profile", profile) not in docs:
            raise ValueError("pair endpoint not in full index")
        split = pipeline.pair_partition(
            docs["job", job][1], docs["profile", profile][1]
        )
        if pair["split"] != split:
            raise ValueError("pair split does not match endpoint splits")
        if split == "historical" or (split == "test" and not a.allow_test):
            raise ValueError("historical or sealed test pair not permitted")
        queries["profile", profile].add(job)
        queries["job", job].add(profile)
    text = {}
    for side, path in [("job", a.jobs), ("profile", a.profiles)]:
        for row in pipeline.iter_rows(path, side):
            key = (side, row["id"])
            if key in queries:
                text[key] = pipeline.source_text(side, row)
    if len(text) != len(queries):
        raise ValueError("missing source query text")
    output = []
    for (side, query_id), targets in sorted(queries.items()):
        target_side = "job" if side == "profile" else "profile"
        direction = "candidate_to_job" if side == "profile" else "employer_to_candidate"
        table = "jobs_fts" if target_side == "job" else "profiles_fts"
        tokens = pipeline.text_tokens(text[side, query_id])
        fts_query = " OR ".join('"' + t + '"' for t in tokens)
        scored = []
        for target_id in targets:
            match = (
                conn.execute(
                    f"SELECT -bm25({table}) FROM {table} WHERE {table} MATCH ? AND rowid=?",
                    (fts_query, docs[target_side, target_id][0]),
                ).fetchone()
                if fts_query
                else None
            )
            scored.append((target_id, match[0] if match else 0.0))
        scored.sort(key=lambda item: (-item[1], item[0]))
        for rank, (target_id, score) in enumerate(scored, 1):
            output.append(
                {
                    "direction": direction,
                    "query_id": query_id,
                    "target_id": target_id,
                    "method": "bm25_fts5_same_shortlist",
                    "rank": rank,
                    "score": score,
                    "split": docs[side, query_id][1],
                }
            )
        if dense is not None:
            import numpy as np

            _, vectors, _, positions = dense
            query_vec = vectors[side][positions[side][query_id]]
            dense_scores = [
                (
                    target_id,
                    float(
                        np.dot(
                            vectors[target_side][positions[target_side][target_id]],
                            query_vec,
                        )
                    ),
                )
                for target_id in targets
            ]
            if not all(np.isfinite(score) for _, score in dense_scores):
                raise ValueError("nonfinite dense score")
            dense_scores.sort(key=lambda item: (-item[1], item[0]))
            for rank, (target_id, score) in enumerate(dense_scores, 1):
                output.append(
                    {
                        "direction": direction,
                        "query_id": query_id,
                        "target_id": target_id,
                        "method": "minilm_cosine_v1_same_shortlist",
                        "rank": rank,
                        "score": score,
                        "split": docs[side, query_id][1],
                    }
                )
    if a.output.exists():
        raise FileExistsError("refusing to overwrite baseline output")
    pipeline.write_csv(
        a.output,
        ["direction", "query_id", "target_id", "method", "rank", "score", "split"],
        output,
    )
    report = {
        "methods": ["bm25_fts5_same_shortlist", "minilm_cosine_v1_same_shortlist"]
        if dense is not None
        else ["bm25_fts5_same_shortlist"],
        "pair_file_sha256": pipeline.digest(a.pairs),
        "split_sha256": pipeline.digest(a.index_dir / "split_manifest.csv"),
        "baseline_sha256": pipeline.digest(a.output),
        "pairs": len(pairs),
        "queries": len(queries),
        "rows": len(output),
        "negative_judgments_created": 0,
    }
    a.output.with_suffix(".metadata.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report))
    conn.close()


if __name__ == "__main__":
    main()
