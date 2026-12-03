"""Build resumable full-corpus frozen MiniLM vectors without writing source text.

Requires Python with numpy, pyarrow, torch and sentence-transformers, the local pinned
checkpoint, and >= 1 GiB free. No network calls. IDs are the native Parquet order.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from pipeline import digest, iter_rows, source_text
from sentence_transformers import SentenceTransformer

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
POLICY = "Position+Long Description (job); Position+Looking For+CV (profile), newline separated; model tokenizer truncation"


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


def fingerprint_model(path):
    # Lock all model files, including tokenizer/config and weights, not the cache path.
    hashes = {
        str(p.relative_to(path)): digest(p)
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }
    return hashlib.sha256(
        json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=Path, required=True)
    p.add_argument("--profiles", type=Path, required=True)
    p.add_argument("--lock", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.model.name != REVISION:
        raise ValueError(
            "model snapshot must have the pinned revision as its directory name"
        )
    lock = json.loads(a.lock.read_text())["djinni"]
    source_hashes = {}
    for side, path in [("job", a.jobs), ("profile", a.profiles)]:
        sha = digest(path)
        if sha != lock["jobs" if side == "job" else "profiles"]["sha256"]:
            raise ValueError("source hash mismatch")
        source_hashes[side] = sha
    identity = {
        "checkpoint": "sentence-transformers/all-MiniLM-L6-v2",
        "revision": REVISION,
        "model_files_sha256": fingerprint_model(a.model),
        "source_sha256": source_hashes,
        "text_policy": POLICY,
        "normalization": "unit_l2",
        "dimension": 384,
        "dtype": "float32",
        "max_seq_length": json.loads(
            (a.model / "sentence_bert_config.json").read_text()
        )["max_seq_length"],
    }
    manifest = a.output / "dense_metadata.json"
    if manifest.exists():
        meta = json.loads(manifest.read_text())
        if meta["identity"] != identity:
            raise ValueError("cache identity does not match current inputs")
    else:
        meta = {
            "identity": identity,
            "status": "building",
            "completed": {"job": 0, "profile": 0},
            "counts": {
                side: pq.ParquetFile(path).metadata.num_rows
                for side, path in [("job", a.jobs), ("profile", a.profiles)]
            },
        }
        atomic(manifest, meta)
    if meta["status"] == "complete":
        print(json.dumps({"status": "already complete", "counts": meta["counts"]}))
        return
    torch.set_num_threads(a.threads)
    model = SentenceTransformer(str(a.model), device="cpu", local_files_only=True)
    started = time.monotonic()
    if model.max_seq_length != identity["max_seq_length"]:
        raise ValueError("model token window differs from metadata")
    for side, path in [("job", a.jobs), ("profile", a.profiles)]:
        total = meta["counts"][side]
        done = meta["completed"][side]
        vector_file = a.output / f"{side}_embeddings.npy"
        ids_file = a.output / f"{side}_ids.csv"
        if not vector_file.exists() and done:
            raise ValueError("resumable vector file missing")
        mode = "r+" if vector_file.exists() else "w+"
        vectors = np.lib.format.open_memmap(
            vector_file, mode=mode, dtype=np.float32, shape=(total, 384)
        )
        if vectors.shape != (total, 384) or vectors.dtype != np.float32:
            raise ValueError("vector array shape or dtype mismatch")
        if not ids_file.exists():
            temp_ids = ids_file.with_suffix(".tmp")
            with temp_ids.open("w", encoding="utf-8", newline="") as handle:
                w = csv.writer(handle, lineterminator="\n")
                w.writerow(["entity_id"])
                for row in iter_rows(path, side):
                    w.writerow([row["id"]])
            os.replace(temp_ids, ids_file)
        with ids_file.open(encoding="utf-8", newline="") as handle:
            id_reader = csv.DictReader(handle)
            if id_reader.fieldnames != ["entity_id"]:
                raise ValueError("unexpected dense ID schema")
            count = 0
            for row in iter_rows(path, side):
                saved = next(id_reader, None)
                if not saved or saved["entity_id"] != row["id"]:
                    raise ValueError("dense IDs do not match pinned source row order")
                count += 1
            if count != total or next(id_reader, None) is not None:
                raise ValueError("dense ID count mismatch")
        known = meta.setdefault("id_file_sha256", {}).get(side)
        actual = digest(ids_file)
        if known and known != actual:
            raise ValueError("dense ID file changed")
        meta["id_file_sha256"][side] = actual
        atomic(manifest, meta)
        pending = []
        offset = 0

        def encode_batch(vectors=vectors, side=side):
            nonlocal pending, done
            if not pending:
                return
            out = model.encode(
                pending,
                batch_size=a.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            vectors[done : done + len(pending)] = out
            done += len(pending)
            vectors.flush()
            pending = []
            meta["completed"][side] = done
            meta["status"] = "building"
            atomic(manifest, meta)

        for row in iter_rows(path, side):
            if offset < done:
                offset += 1
                continue
            if (
                not row["id"]
                or not (
                    row.get("CV" if side == "profile" else "Long Description") or ""
                ).strip()
            ):
                raise ValueError(
                    "source contains excluded record; dense ID alignment cannot be assumed"
                )
            pending.append(source_text(side, row))
            offset += 1
            if len(pending) >= a.batch_size:
                encode_batch()
                if done % 1024 == 0:
                    print(
                        json.dumps(
                            {
                                "side": side,
                                "complete": done,
                                "total": total,
                                "seconds": round(time.monotonic() - started, 1),
                            }
                        ),
                        flush=True,
                    )
                if shutil.disk_usage(a.output).free < 256 * 1024 * 1024:
                    raise RuntimeError("disk below 256 MiB free; checkpoint saved")
        encode_batch()
        if done != total:
            raise RuntimeError("embedding row count mismatch")
    meta["status"] = "complete"
    meta["embedding_file_sha256"] = {
        side: digest(a.output / f"{side}_embeddings.npy") for side in ("job", "profile")
    }
    meta["id_file_sha256"] = {
        side: digest(a.output / f"{side}_ids.csv") for side in ("job", "profile")
    }
    meta["this_invocation_seconds"] = round(time.monotonic() - started, 2)
    atomic(manifest, meta)
    print(
        json.dumps(
            {
                "status": "complete",
                "counts": meta["counts"],
                "seconds": meta["this_invocation_seconds"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
