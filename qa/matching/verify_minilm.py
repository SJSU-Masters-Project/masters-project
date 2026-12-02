"""Independent MiniLM re-computation. Run with the *worker* interpreter, never imports the app.

Reads stored candidate/job sources straight from MongoDB, rebuilds the text per the frozen
contract (resume text first, then canonical profile projection, joined by a blank line),
encodes with the pinned checkpoint using the documented config and prints
``{"scores": {job_id: cosine}}`` as JSON. Used to prove the worker's scores come from actual
inference on the *current* sources, not from replayed or cached numbers.

usage: verify_minilm.py <mongo_uri> <db> <candidate_user_id> <job_id>[,<job_id>...] [snapshot_dir]
"""

import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402
import pymongo  # noqa: E402
from bson import ObjectId  # noqa: E402

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_CHARS, MAX_SEQ = 4000, 256


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=lambda v: str(v),
    )


def candidate_text(db, user_id):
    profile = db.profiles.find_one({"user_id": ObjectId(user_id)})
    career = profile.get("career") or {}
    parts = []
    if career.get("resumeId"):
        resume = db.resumes.find_one({"_id": ObjectId(str(career["resumeId"]))})
        parts.append(resume["text"])
    projection = {
        "headline": career.get("headline") or "",
        "skills": career.get("skills") or [],
        **{
            k: profile.get(k)
            for k in ("sections", "education", "academic", "certifications", "achievements")
        },
    }
    if any(projection.values()):
        parts.append(canonical(projection))
    return "\n\n".join(parts)


def main():
    uri, dbname, user_id, job_ids = sys.argv[1:5]
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    path = (
        sys.argv[5]
        if len(sys.argv) > 5
        else snapshot_download(
            "sentence-transformers/all-MiniLM-L6-v2", revision=REVISION, local_files_only=True
        )
    )
    model = SentenceTransformer(path, device="cpu", local_files_only=True)
    model.max_seq_length = MAX_SEQ
    db = pymongo.MongoClient(uri)[dbname]
    cand = candidate_text(db, user_id)[:MAX_CHARS]
    ids = job_ids.split(",")
    jobs = [db.jobs.find_one({"_id": ObjectId(j)})["description"][:MAX_CHARS] for j in ids]

    def enc(xs):
        return model.encode(
            xs, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )

    scores = (enc(jobs) @ enc([cand])[0]).tolist()
    assert all(np.isfinite(scores))
    out = {"scores": dict(zip(ids, scores, strict=True)), "snapshot": os.path.basename(path)}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
