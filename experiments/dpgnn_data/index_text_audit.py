"""Aggregate text/token eligibility checks with no document text in output."""

import argparse
import json
from pathlib import Path

import pipeline

p = argparse.ArgumentParser()
p.add_argument("--jobs", type=Path, required=True)
p.add_argument("--profiles", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
expected = json.loads((a.output / "index_metadata.json").read_text())["source_sha256"]
result = {}
for side, path in [("job", a.jobs), ("profile", a.profiles)]:
    if pipeline.digest(path) != expected[side]:
        raise ValueError("source digest mismatch")
    count = 0
    no_alnum = 0
    for row in pipeline.iter_rows(path, side):
        text = pipeline.source_text(side, row)
        count += 1
        if not any(ch.isalnum() for ch in text):
            no_alnum += 1
    result[side] = {
        "documents_checked": count,
        "no_unicode_alphanumeric_characters": no_alnum,
    }
(a.output / "index_text_audit.json").write_text(
    json.dumps(
        {
            "note": "Unicode alphanumeric presence is a conservative sanity check, not a byte-for-byte reproduction of SQLite unicode61 tokenization.",
            "results": result,
        },
        indent=2,
    )
    + "\n"
)
print(json.dumps(result))
