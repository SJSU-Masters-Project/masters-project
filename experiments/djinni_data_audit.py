"""Audit the pinned Djinni document release and the existing pair judgments.

Reads local files only. Reports aggregate counts and schema without exporting
document text or individual identifiers.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def nonblank_count(column):
    present = pc.fill_null(pc.not_equal(pc.utf8_trim_whitespace(column), ""), False)
    return pc.sum(present).as_py() or 0


def inspect_documents(path, source, text_column, extra_columns=()):
    digest = file_digest(path)
    if digest != source["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {source['repo']} at {source['revision']}")
    parquet = pq.ParquetFile(path)
    fields = [text_column, *extra_columns]
    ids = set()
    present = Counter()
    missing_ids = 0
    for batch in parquet.iter_batches(batch_size=4096, columns=["id", *fields]):
        batch_ids = batch.column(0).to_pylist()
        missing_ids += sum(not value for value in batch_ids)
        ids.update(value for value in batch_ids if value)
        for index, field in enumerate(fields, start=1):
            present[field] += nonblank_count(batch.column(index))
    rows = parquet.metadata.num_rows
    return ids, {
        "repo": source["repo"],
        "revision": source["revision"],
        "sha256": digest,
        "rows": rows,
        "unique_nonempty_ids": len(ids),
        "missing_ids": missing_ids,
        "duplicate_rows_by_id": rows - missing_ids - len(ids),
        "nonblank_text_fields": dict(present),
        "columns": parquet.schema_arrow.names,
    }


def inspect_labels(path, job_ids, profile_ids):
    counts = defaultdict(Counter)
    jobs = defaultdict(set)
    profiles = defaultdict(set)
    pairs = set()
    duplicate_pairs = 0
    dangling = 0
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split = row["split"]
            label = row["label"]
            if label not in {"0", "1"}:
                raise ValueError(f"Expected a binary qualification label, got {label!r}")
            job_id, profile_id = row["job_id"], row["cv_id"]
            counts[split]["judgments"] += 1
            counts[split]["positive_judgments"] += int(label)
            jobs[split].add(job_id)
            profiles[split].add(profile_id)
            pair = (job_id, profile_id)
            duplicate_pairs += pair in pairs
            pairs.add(pair)
            dangling += job_id not in job_ids or profile_id not in profile_ids
    return {
        "sha256": file_digest(path),
        "schema": reader.fieldnames,
        "label_meaning": "Existing Workbook 2 qualification judgments",
        "unique_pairs": len(pairs),
        "duplicate_pairs": duplicate_pairs,
        "pairs_outside_pinned_sources": dangling,
        "unique_jobs": len(set().union(*jobs.values())),
        "unique_profiles": len(set().union(*profiles.values())),
        "splits": {
            split: {
                **counts[split],
                "unique_jobs": len(jobs[split]),
                "unique_profiles": len(profiles[split]),
            }
            for split in sorted(counts)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources-lock", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    args = parser.parse_args()

    sources = json.loads(args.sources_lock.read_text(encoding="utf-8"))["djinni"]
    job_ids, jobs = inspect_documents(args.jobs, sources["jobs"], "Long Description")
    profile_ids, profiles = inspect_documents(
        args.profiles, sources["profiles"], "CV", ("Looking For",)
    )
    labels = inspect_labels(args.labels, job_ids, profile_ids)
    print(
        json.dumps(
            {
                "jobs": jobs,
                "profiles": profiles,
                "all_possible_pairs_before_filtering": len(job_ids) * len(profile_ids),
                "existing_pair_judgments": labels,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
