"""Registered Djinni source loader; select development IDs without reading verdicts."""

import csv
import hashlib
import json
import os
from pathlib import Path

_HASHES = {
    "jobs.jsonl": "262604289ad308e07b42140d9bdd6e712939a8158bc2925119ae66103c0a6144",
    "pool.jsonl": "318a873357ec503cdc4bcbd1778d9be8b046af93c9e51099626e46edf71b0340",
}


def load_djinni_inputs(docs_dir: Path, count: int):
    for name, expected in _HASHES.items():
        with (docs_dir / name).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, name
    labels = docs_dir.parent / "final_labels.csv"
    with labels.open(newline="", encoding="utf-8") as stream:
        # Only identity/split metadata are used; no relevance labels are consumed.
        rows = [(row["job_id"], row["split"]) for row in csv.DictReader(stream)]
    forbidden = {jid for jid, split in rows if split == "test"}
    allowed = {jid for jid, split in rows if split in {"train", "valid"}} - forbidden
    override = os.environ.get("DJINNI_ALLOWED_JOB_IDS")
    if override:
        allowed &= set(json.loads(Path(override).read_text()))
    assert allowed, "No verified development job IDs"
    jobs = []
    with (docs_dir / "jobs.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in allowed:
                jobs.append(row)
                if len(jobs) == count:
                    break
    with (docs_dir / "pool.jsonl").open(encoding="utf-8") as stream:
        candidate = json.loads(next(stream))
    assert len(jobs) == count
    assert not forbidden.intersection(row["id"] for row in jobs)
    return jobs, candidate
