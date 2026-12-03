"""Full-corpus local Djinni split, BM25 retrieval and judging-pool pipeline.

Sources remain in their pinned Parquets. SQLite FTS5 is a contentless inverted index;
it contains tokens and metadata, not source document bodies. All output stays outside Git.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import sqlite3
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

SEED = "dpgnn-split-20261202-v1"
STOP = frozenset(
    [
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "your",
        "you",
        "are",
        "our",
        "have",
        "has",
        "will",
        "can",
        "must",
        "job",
        "work",
        "working",
        "experience",
        "skills",
        "using",
        "about",
        "looking",
        "years",
        "team",
        "role",
        "their",
        "they",
        "not",
        "but",
        "all",
        "any",
        "into",
        "more",
        "other",
        "than",
        "ability",
        "strong",
        "good",
        "including",
        "required",
        "requirements",
        "responsibilities",
        "company",
        "candidate",
    ]
)
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
ORDER = {"train": 0, "validation": 1, "test": 2, "historical": 3}
FIELDS = {
    "job": ["id", "Position", "Long Description", "Primary Keyword"],
    "profile": ["id", "Position", "CV", "Looking For", "Primary Keyword"],
}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def duplicate_group(side, body):
    """Group exact duplicates and documents with the same normalized 160-char prefix.

    Short documents use their complete content. Grouping shared prefixes is conservative
    and may merge distinct templates; it is not exhaustive fuzzy-duplicate detection.
    """
    text = normalized(body)
    anchor = text if len(text) < 160 else text[:160]
    return hashlib.sha256((side + "\0" + anchor).encode()).hexdigest()


def partition_group(side, group):
    n = (
        int(hashlib.sha256(f"{SEED}\0{side}\0{group}".encode()).hexdigest()[:16], 16)
        % 10000
    )
    return "train" if n < 8000 else "validation" if n < 9000 else "test"


def pair_partition(job_split, profile_split):
    if job_split not in ORDER or profile_split not in ORDER:
        raise ValueError("unknown endpoint split")
    return max((job_split, profile_split), key=ORDER.__getitem__)


def training_eligible(job_split, profile_split):
    return job_split == profile_split == "train"


def source_text(side, row):
    fields = (
        ("Position", "Long Description")
        if side == "job"
        else ("Position", "Looking For", "CV")
    )
    return "\n".join(str(row.get(k) or "") for k in fields).strip()


def text_tokens(text, limit=18):
    """Bound query cost. Use longest distinct non-stop tokens in stable order.

    A bounded lexical query is not the same as scoring every query term. It uses no
    category restriction. One-character and numeric-only tokens are not searched.
    """
    words = list(
        dict.fromkeys(
            w
            for w in TOKEN.findall(normalized(text))
            if len(w) >= 3 and len(w) <= 40 and not w.isnumeric() and w not in STOP
        )
    )
    return sorted(words, key=lambda s: (-len(s), s))[:limit]


def history_from_inputs(label_dir, bundle, *, allow_missing=False):
    historic = {"job": set(), "profile": set()}
    sources = []

    def add(side, value):
        if value:
            historic[side].add(str(value))

    def missing(path):
        if not allow_missing:
            raise FileNotFoundError(f"required historical input missing: {path}")
        sources.append({"path": str(path), "status": "missing"})

    def csv_pairs(path):
        if not path.exists():
            missing(path)
            return
        before = {k: len(v) for k, v in historic.items()}
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if (
                not reader.fieldnames
                or "job_id" not in reader.fieldnames
                or not ({"profile_id", "cv_id"} & set(reader.fieldnames))
            ):
                raise ValueError(f"historical pair schema missing endpoint IDs: {path}")
            for row in reader:
                job_id, profile_id = (
                    row.get("job_id"),
                    row.get("profile_id") or row.get("cv_id"),
                )
                if not job_id or not profile_id:
                    raise ValueError(f"historical pair missing an endpoint ID: {path}")
                add("job", job_id)
                add("profile", profile_id)
        sources.append(
            {
                "path": str(path),
                "sha256": digest(path),
                "new_jobs": len(historic["job"]) - before["job"],
                "new_profiles": len(historic["profile"]) - before["profile"],
            }
        )

    for name in ("pairs.csv", "final_labels.csv"):
        csv_pairs(label_dir / name)
    for name, side in [
        ("jobs.jsonl", "job"),
        ("cvs.jsonl", "profile"),
        ("pool.jsonl", "profile"),
    ]:
        path = label_dir / "docs" / name
        if not path.exists():
            missing(path)
            continue
        before = len(historic[side])
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if not row.get("id"):
                    raise ValueError(f"historical document missing its ID: {path}")
                add(side, row["id"])
        sources.append(
            {
                "path": str(path),
                "sha256": digest(path),
                "side": side,
                "new_ids": len(historic[side]) - before,
            }
        )
    sample = bundle / "outputs/runs/sample-20261102T234851.002268Z"
    for name in ("sample.csv", "sensitivity.csv", "determinism.csv", "held_out.csv"):
        csv_pairs(sample / name)
    # All previously examined pair endpoints, not just the 540 selected main pairs.
    for name in (
        "base-main-20261102T112620.060083Z",
        "base-calibration-20261102T104643.848291Z",
        "base-development-20261102T104424.792376Z",
    ):
        path = bundle / "outputs/runs" / name / "pairs.parquet"
        if not path.exists():
            missing(path)
            continue
        before = {k: len(v) for k, v in historic.items()}
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=4096, columns=["job_id", "profile_id"]
        ):
            for job, profile in zip(
                batch.column(0).to_pylist(), batch.column(1).to_pylist()
            ):
                add("job", job)
                add("profile", profile)
        sources.append(
            {
                "path": str(path),
                "sha256": digest(path),
                "new_jobs": len(historic["job"]) - before["job"],
                "new_profiles": len(historic["profile"]) - before["profile"],
            }
        )
    return historic, sources


def iter_rows(path, side):
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=1024, columns=FIELDS[side]
    ):
        yield from batch.to_pylist()


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def init_db(path):
    conn = sqlite3.connect(path)
    conn.executescript("""PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA temp_store=FILE;
      CREATE TABLE docs (rowid INTEGER PRIMARY KEY, side TEXT NOT NULL, entity_id TEXT NOT NULL, duplicate_group_id TEXT NOT NULL, category TEXT, historical INTEGER NOT NULL, split TEXT, UNIQUE(side,entity_id));
      CREATE INDEX docs_group ON docs(side,duplicate_group_id);
      CREATE VIRTUAL TABLE jobs_fts USING fts5(text, content='', tokenize='unicode61 remove_diacritics 2');
      CREATE VIRTUAL TABLE profiles_fts USING fts5(text, content='', tokenize='unicode61 remove_diacritics 2');""")
    return conn


def build(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    if (root / "index.sqlite").exists():
        raise RuntimeError("index.sqlite already exists; choose a new output directory")
    lock = json.loads(args.lock.read_text())["djinni"]
    for side, source in [("job", args.jobs), ("profile", args.profiles)]:
        expected = lock["jobs" if side == "job" else "profiles"]["sha256"]
        if digest(source) != expected:
            raise ValueError(f"{side} source digest mismatch")
    historical, history_sources = history_from_inputs(
        args.labels_dir,
        args.bundle,
        allow_missing=getattr(args, "allow_missing_history", False),
    )
    conn = init_db(root / "index.sqlite")
    counts = {}
    started = time.monotonic()
    for side, path in [("job", args.jobs), ("profile", args.profiles)]:
        table = "jobs_fts" if side == "job" else "profiles_fts"
        count = Counter()
        for row in iter_rows(path, side):
            count["rows"] += 1
            entity = row["id"]
            body = row.get("Long Description" if side == "job" else "CV")
            if not entity:
                count["excluded_missing_id"] += 1
                continue
            if not body or not body.strip():
                count["excluded_blank_body"] += 1
                continue
            try:
                cur = conn.execute(
                    "INSERT INTO docs(side,entity_id,duplicate_group_id,category,historical) VALUES (?,?,?,?,?)",
                    (
                        side,
                        str(entity),
                        duplicate_group(side, body),
                        row.get("Primary Keyword") or "",
                        int(str(entity) in historical[side]),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(f"duplicate native {side} ID") from exc
            conn.execute(
                f"INSERT INTO {table}(rowid,text) VALUES (?,?)",
                (cur.lastrowid, source_text(side, row)),
            )
            count["indexed"] += 1
            if count["rows"] % 5000 == 0:
                conn.commit()
                if shutil.disk_usage(root).free < 256 * 1024 * 1024:
                    raise RuntimeError("disk free space below 256 MiB; build halted")
        conn.commit()
        counts[side] = dict(count)
    conn.execute(
        "UPDATE docs SET historical=1 WHERE (side,duplicate_group_id) IN (SELECT side,duplicate_group_id FROM docs WHERE historical=1)"
    )
    groups = conn.execute(
        "SELECT side,duplicate_group_id,MAX(historical) FROM docs GROUP BY side,duplicate_group_id"
    ).fetchall()
    conn.executemany(
        "UPDATE docs SET split=? WHERE side=? AND duplicate_group_id=?",
        [
            ("historical" if history else partition_group(side, group), side, group)
            for side, group, history in groups
        ],
    )
    conn.commit()
    manifest = root / "split_manifest.csv"
    write_csv(
        manifest,
        ["side", "entity_id", "split", "duplicate_group_id"],
        (
            dict(zip(["side", "entity_id", "split", "duplicate_group_id"], row))
            for row in conn.execute(
                "SELECT side,entity_id,split,duplicate_group_id FROM docs ORDER BY side,entity_id"
            )
        ),
    )
    grouping = conn.execute(
        "SELECT COUNT(*) FROM (SELECT side,duplicate_group_id FROM docs GROUP BY side,duplicate_group_id HAVING COUNT(DISTINCT split)>1)"
    ).fetchone()[0]
    if grouping:
        raise RuntimeError("duplicate group split leakage")
    splits = {
        f"{side}:{split}": n
        for side, split, n in conn.execute(
            "SELECT side,split,COUNT(*) FROM docs GROUP BY side,split"
        )
    }
    duplicates = {
        side: n
        for side, n in conn.execute(
            "SELECT side,COUNT(*)-COUNT(DISTINCT duplicate_group_id) FROM docs GROUP BY side"
        )
    }
    unknown_history = {
        side: len(
            historical[side]
            - {
                r[0]
                for r in conn.execute(
                    "SELECT entity_id FROM docs WHERE side=?", (side,)
                )
            }
        )
        for side in ("job", "profile")
    }
    if any(unknown_history.values()):
        raise RuntimeError(
            f"historical IDs missing from pinned eligible corpora: {unknown_history}"
        )
    # Keep the historical label pairs separate and retain source pair IDs as provenance.
    historical_pairs = []
    with (args.labels_dir / "final_labels.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            historical_pairs.append(
                {
                    "job_id": row["job_id"],
                    "profile_id": row["cv_id"],
                    "split": "historical",
                    "sources": json.dumps(
                        [
                            {
                                "method": "historical_employer_label",
                                "pair_id": row["pair_id"],
                                "original_split": row["split"],
                            }
                        ],
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                }
            )
    write_csv(
        root / "historical_pairs.csv",
        ["job_id", "profile_id", "split", "sources"],
        historical_pairs,
    )
    metadata = {
        "schema_version": "dpgnn-retrieval.v1",
        "runtime": {
            "python": sys.version.split()[0],
            "sqlite": sqlite3.sqlite_version,
            "pyarrow": pa.__version__,
        },
        "seed": SEED,
        "counts": counts,
        "partitions": splits,
        "duplicate_group_extra_documents": duplicates,
        "group_cross_split_count": grouping,
        "historical_missing_from_index": unknown_history,
        "historical_sources": history_sources,
        "source_sha256": {"job": digest(args.jobs), "profile": digest(args.profiles)},
        "split_sha256": digest(manifest),
        "index_bytes": (root / "index.sqlite").stat().st_size,
        "build_seconds": round(time.monotonic() - started, 2),
        "group_policy": "NFKC/casefold/whitespace; full text under 160 chars, otherwise first 160; same-side shared prefixes grouped conservatively",
        "near_duplicate_scope": "Exact normalized duplicates and matching 160-character prefixes; no exhaustive semantic or fuzzy cross-split scan",
        "index_policy": "SQLite FTS5 contentless unicode61 BM25; job Position+Long Description, profile Position+Looking For+CV; all nonblank bodies with native IDs",
    }
    (root / "index_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    conn.close()
    print(
        json.dumps(
            {
                "counts": counts,
                "partitions": splits,
                "duplicate_group_extra_documents": duplicates,
                "index_bytes": metadata["index_bytes"],
                "seconds": metadata["build_seconds"],
            }
        )
    )


def search(conn, side, text, limit):
    table = "jobs_fts" if side == "job" else "profiles_fts"
    tokens = text_tokens(text)
    if not tokens:
        return []
    query = " OR ".join('"' + term + '"' for term in tokens)
    sql = f"SELECT d.entity_id, -bm25({table}) AS score FROM {table} JOIN docs d ON d.rowid={table}.rowid WHERE {table} MATCH ? ORDER BY bm25({table}),d.entity_id LIMIT ?"
    return conn.execute(sql, (query, limit)).fetchall()


def run_retrieval(args):
    root = args.output
    conn = sqlite3.connect(root / "index.sqlite")
    started = time.monotonic()
    selected = []
    for side, direction in [
        ("profile", "candidate_to_job"),
        ("job", "employer_to_candidate"),
    ]:
        for split in ("train", "validation", "test"):
            ids = [
                r[0]
                for r in conn.execute(
                    "SELECT entity_id FROM docs WHERE side=? AND split=?", (side, split)
                )
            ]
            ids.sort(
                key=lambda x: hashlib.sha256(
                    f"{SEED}\0query\0{side}\0{split}\0{x}".encode()
                ).digest()
            )
            selected.extend(
                (side, direction, split, i) for i in ids[: args.queries_per_split]
            )
    wanted = {s: {x[3] for x in selected if x[0] == s} for s in ("job", "profile")}
    queries = {}
    for side, path in [("job", args.jobs), ("profile", args.profiles)]:
        if (
            digest(path)
            != json.loads(args.lock.read_text())["djinni"][
                "jobs" if side == "job" else "profiles"
            ]["sha256"]
        ):
            raise ValueError("source digest mismatch")
        for row in iter_rows(path, side):
            if row["id"] in wanted[side]:
                queries[(side, row["id"])] = source_text(side, row)
    if len(queries) != len(selected):
        raise RuntimeError("query source join failure")
    ranks = []
    empty = []
    times = []
    for side, direction, split, ident in selected:
        start = time.monotonic()
        found = search(
            conn,
            "job" if side == "profile" else "profile",
            queries[(side, ident)],
            args.top_k,
        )
        times.append(time.monotonic() - start)
        if not found:
            empty.append(
                {
                    "direction": direction,
                    "query_id": ident,
                    "split": split,
                    "reason": "no_tokens_or_hits",
                }
            )
        for rank, (target, score) in enumerate(found, 1):
            ranks.append(
                {
                    "direction": direction,
                    "query_id": ident,
                    "target_id": target,
                    "method": "bm25_fts5",
                    "rank": rank,
                    "score": score,
                    "split": split,
                }
            )
    dense = None
    if args.dense_runs or args.dense_cache:
        if not args.dense_runs or not args.dense_cache:
            raise ValueError("dense runs and completed cache must be supplied together")
        from dense_rank import load_cache

        dense = load_cache(args.dense_cache)
        expected_sources = json.loads(args.lock.read_text())["djinni"]
        expected_hashes = {
            "job": expected_sources["jobs"]["sha256"],
            "profile": expected_sources["profiles"]["sha256"],
        }
        if dense[0]["identity"]["source_sha256"] != expected_hashes:
            raise ValueError("dense cache belongs to different pinned sources")
        if (
            dense[0]["identity"]["revision"]
            != "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        ):
            raise ValueError("dense cache checkpoint revision is not pinned MiniLM")
        for side in ("job", "profile"):
            indexed = {
                row[0]
                for row in conn.execute(
                    "SELECT entity_id FROM docs WHERE side=?", (side,)
                )
            }
            if set(dense[2][side]) != indexed:
                raise ValueError("dense and lexical index IDs do not match")
        dense_metadata = json.loads(
            (args.dense_runs.parent / "dense_retrieval_metadata.json").read_text()
        )
        if (
            dense_metadata["runs_sha256"] != digest(args.dense_runs)
            or dense_metadata["dense_identity"] != dense[0]["identity"]
            or dense_metadata.get("split_sha256") != digest(root / "split_manifest.csv")
        ):
            raise ValueError("dense retrieval metadata or runs hash mismatch")
        expected_queries = {
            (direction, ident): split for _, direction, split, ident in selected
        }
        seen = set()
        seen_targets = set()
        with args.dense_runs.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (r["direction"], r["query_id"])
                target_side = (
                    "job" if r["direction"] == "candidate_to_job" else "profile"
                )
                if (
                    key not in expected_queries
                    or r["split"] != expected_queries[key]
                    or r["method"] != "minilm_cosine_v1"
                ):
                    raise ValueError("dense run does not match the query manifest")
                if r["target_id"] not in dense[3][target_side]:
                    raise ValueError("dense target is outside the indexed corpus")
                r["rank"] = int(r["rank"])
                r["score"] = float(r["score"])
                if (
                    not 1 <= r["rank"] <= args.top_k
                    or not math.isfinite(r["score"])
                    or (key, r["rank"]) in seen
                    or (key, r["target_id"]) in seen_targets
                ):
                    raise ValueError("invalid or duplicate dense rank")
                seen.add((key, r["rank"]))
                seen_targets.add((key, r["target_id"]))
                ranks.append(r)
        if len(seen) != len(selected) * args.top_k:
            raise ValueError(
                "dense runs must include the complete top-k for every query"
            )
    write_csv(
        root / "query_manifest.csv",
        ["direction", "query_id", "split"],
        [{"direction": d, "query_id": i, "split": s} for _, d, s, i in selected],
    )
    write_csv(
        root / "retrieval_runs.csv",
        ["direction", "query_id", "target_id", "method", "rank", "score", "split"],
        ranks,
    )
    write_csv(
        root / "retrieval_failures.csv",
        ["direction", "query_id", "split", "reason"],
        empty,
    )
    pool = defaultdict(list)
    splits = {
        (r[0], r[1]): r[2]
        for r in conn.execute("SELECT side,entity_id,split FROM docs")
    }
    for r in ranks:
        job, profile = (
            (r["target_id"], r["query_id"])
            if r["direction"] == "candidate_to_job"
            else (r["query_id"], r["target_id"])
        )
        partition = pair_partition(splits["job", job], splits["profile", profile])
        if partition != "historical":
            pool[(job, profile)].append(
                {"method": r["method"], "direction": r["direction"], "rank": r["rank"]}
            )
    # Hard samples share the literal primary keyword; broader samples are drawn from
    # the same split so training pairs cannot acquire a held-out endpoint.
    rng = random.Random(SEED)
    candidates = {}
    for side in ("job", "profile"):
        for split in ("train", "validation", "test"):
            rows = conn.execute(
                "SELECT entity_id,category FROM docs WHERE side=? AND split=? ORDER BY entity_id",
                (side, split),
            ).fetchall()
            categories = defaultdict(list)
            for ident, category in rows:
                if category and category.strip():
                    categories[category.casefold().strip()].append(ident)
            candidates[side, split] = (rows, categories)
    for side, direction, split, ident in selected:
        target_side = "job" if side == "profile" else "profile"
        rows, categories = candidates[target_side, split]
        category = conn.execute(
            "SELECT category FROM docs WHERE side=? AND entity_id=?", (side, ident)
        ).fetchone()[0]
        hard = categories.get(category.casefold().strip(), []) if category else []
        for method, choices in [
            ("same_category_hard_sample", hard),
            ("random_sample", rows),
        ]:
            if not choices:
                continue
            picks = rng.sample(choices, min(2, len(choices)))
            for choice in picks:
                target = choice if isinstance(choice, str) else choice[0]
                job, profile = (target, ident) if side == "profile" else (ident, target)
                pool[(job, profile)].append(
                    {"method": method, "direction": direction, "seed": SEED}
                )
    # Score every pooled target on the identical query-specific shortlist. FTS5
    # non-matches receive 0 (no indexed query term), not a judgment label.
    rowids = {
        (side, ident): rowid
        for side, ident, rowid in conn.execute("SELECT side,entity_id,rowid FROM docs")
    }
    shortlist_runs = []
    for side, direction, split, ident in selected:
        target_side = "job" if side == "profile" else "profile"
        target_ids = sorted(
            {
                job if side == "profile" else profile
                for job, profile in pool
                if (profile if side == "profile" else job) == ident
            }
        )
        table = "jobs_fts" if target_side == "job" else "profiles_fts"
        terms = text_tokens(queries[(side, ident)])
        query = " OR ".join('"' + term + '"' for term in terms)
        scored = []
        for target in target_ids:
            found = (
                conn.execute(
                    f"SELECT -bm25({table}) FROM {table} WHERE {table} MATCH ? AND rowid=?",
                    (query, rowids[target_side, target]),
                ).fetchone()
                if query
                else None
            )
            scored.append((target, found[0] if found else 0.0))
        scored.sort(key=lambda item: (-item[1], item[0]))
        for rank, (target, score) in enumerate(scored, 1):
            shortlist_runs.append(
                {
                    "direction": direction,
                    "query_id": ident,
                    "target_id": target,
                    "method": "bm25_fts5_same_shortlist",
                    "rank": rank,
                    "score": score,
                    "split": split,
                }
            )
    if dense is not None:
        import numpy as np

        _, vectors, _, positions = dense
        for side, direction, split, ident in selected:
            target_side = "job" if side == "profile" else "profile"
            target_ids = sorted(
                {
                    job if side == "profile" else profile
                    for job, profile in pool
                    if (profile if side == "profile" else job) == ident
                }
            )
            query_vec = vectors[side][positions[side][ident]]
            scores = [
                (
                    target,
                    float(
                        np.dot(
                            vectors[target_side][positions[target_side][target]],
                            query_vec,
                        )
                    ),
                )
                for target in target_ids
            ]
            if not all(math.isfinite(score) for _, score in scores):
                raise ValueError("nonfinite dense shortlist score")
            scores.sort(key=lambda item: (-item[1], item[0]))
            for rank, (target, score) in enumerate(scores, 1):
                shortlist_runs.append(
                    {
                        "direction": direction,
                        "query_id": ident,
                        "target_id": target,
                        "method": "minilm_cosine_v1_same_shortlist",
                        "rank": rank,
                        "score": score,
                        "split": split,
                    }
                )
    write_csv(
        root / "shortlist_baselines.csv",
        ["direction", "query_id", "target_id", "method", "rank", "score", "split"],
        shortlist_runs,
    )
    records = []
    for (job, profile), sources in sorted(pool.items()):
        part = pair_partition(splits["job", job], splits["profile", profile])
        records.append(
            {
                "job_id": job,
                "profile_id": profile,
                "split": part,
                "sources": json.dumps(sources, sort_keys=True, separators=(",", ":")),
            }
        )
    fields = ["job_id", "profile_id", "split", "sources"]
    write_csv(
        root / "judging_pool.csv", fields, (r for r in records if r["split"] != "test")
    )
    fd = os.open(
        root / "sealed_test_pool.csv", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600
    )
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(r for r in records if r["split"] == "test")
    dev = [r for r in records if r["split"] == "train"]
    dev.sort(
        key=lambda r: hashlib.sha256(
            (SEED + "\0pilot\0" + r["job_id"] + "\0" + r["profile_id"]).encode()
        ).digest()
    )
    write_csv(root / "development_pilot.csv", fields, dev[: args.pilot_size])
    (root / "retrieval_metadata.json").write_text(
        json.dumps(
            {
                "seed": SEED,
                "runtime": {
                    "python": sys.version.split()[0],
                    "sqlite": sqlite3.sqlite_version,
                    "pyarrow": pa.__version__,
                },
                "methods": ["bm25_fts5", "minilm_cosine_v1"]
                if dense is not None
                else ["bm25_fts5"],
                "query_policy": "18 longest distinct normalized tokens excluding fixed stopwords; OR, no category restriction",
                "top_k": args.top_k,
                "queries_per_split_per_direction": args.queries_per_split,
                "queries": len(selected),
                "failures": len(empty),
                "retrieval_rows": len(ranks),
                "pairs_by_partition": dict(Counter(r["split"] for r in records)),
                "pilot_rows": min(len(dev), args.pilot_size),
                "query_seconds_total": round(sum(times), 3),
                "query_seconds_mean": round(sum(times) / len(times), 3)
                if times
                else None,
                "query_seconds_max": round(max(times), 3) if times else None,
                "wall_seconds": round(time.monotonic() - started, 2),
                "split_sha256": digest(root / "split_manifest.csv"),
                "runs_sha256": digest(root / "retrieval_runs.csv"),
                "pool_sha256": digest(root / "judging_pool.csv"),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "queries": len(selected),
                "retrieval_rows": len(ranks),
                "failures": len(empty),
                "pool_by_partition": dict(Counter(r["split"] for r in records)),
                "pilot_rows": min(len(dev), args.pilot_size),
                "seconds": round(time.monotonic() - started, 2),
            }
        )
    )
    conn.close()


def query_one(args):
    conn = sqlite3.connect(args.output / "index.sqlite")
    query_side = "profile" if args.direction == "candidate_to_job" else "job"
    target_side = "job" if query_side == "profile" else "profile"
    path = args.profiles if query_side == "profile" else args.jobs
    expected = json.loads(args.lock.read_text())["djinni"][
        "profiles" if query_side == "profile" else "jobs"
    ]["sha256"]
    if digest(path) != expected:
        raise ValueError("source digest mismatch")
    found = next(
        (r for r in iter_rows(path, query_side) if r["id"] == args.query_id), None
    )
    split = conn.execute(
        "SELECT split FROM docs WHERE side=? AND entity_id=?",
        (query_side, args.query_id),
    ).fetchone()
    if found is None or split is None:
        raise ValueError("query ID is not an eligible corpus document")
    hits = search(conn, target_side, source_text(query_side, found), args.top_k)
    print(
        json.dumps(
            [
                {
                    "direction": args.direction,
                    "query_id": args.query_id,
                    "target_id": target,
                    "method": "bm25_fts5",
                    "rank": i,
                    "score": score,
                    "split": split[0],
                }
                for i, (target, score) in enumerate(hits, 1)
            ]
        )
    )
    conn.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["build", "retrieve", "query"])
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--profiles", type=Path, required=True)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--labels-dir", type=Path, required=True)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--queries-per-split", type=int, default=8)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--pilot-size", type=int, default=160)
    p.add_argument("--direction", choices=["candidate_to_job", "employer_to_candidate"])
    p.add_argument("--query-id")
    p.add_argument("--dense-runs", type=Path)
    p.add_argument("--dense-cache", type=Path)
    p.add_argument(
        "--allow-missing-history",
        action="store_true",
        help="Synthetic fixtures only; records missing historical inputs in metadata",
    )
    a = p.parse_args()
    if a.command == "query" and (not a.direction or not a.query_id):
        p.error("query requires --direction and --query-id")
    {"build": build, "retrieve": run_retrieval, "query": query_one}[a.command](a)


if __name__ == "__main__":
    main()
