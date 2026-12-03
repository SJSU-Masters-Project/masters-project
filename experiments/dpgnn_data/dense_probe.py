"""Time a small offline MiniLM batch; prints only aggregate throughput."""

import argparse
import json
import time
from pathlib import Path

import torch
from pipeline import iter_rows, source_text
from sentence_transformers import SentenceTransformer

p = argparse.ArgumentParser()
p.add_argument("--profiles", type=Path, required=True)
p.add_argument("--model", type=Path, required=True)
p.add_argument("--count", type=int, default=64)
a = p.parse_args()
torch.set_num_threads(4)
model = SentenceTransformer(str(a.model), device="cpu", local_files_only=True)
texts = []
for row in iter_rows(a.profiles, "profile"):
    texts.append(source_text("profile", row))
    if len(texts) >= a.count:
        break
start = time.monotonic()
vectors = model.encode(
    texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False
)
duration = time.monotonic() - start
print(
    json.dumps(
        {
            "documents": len(texts),
            "seconds": round(duration, 2),
            "documents_per_second": round(len(texts) / duration, 2),
            "dimension": vectors.shape[1],
            "device": "cpu",
            "corpus_time_estimate_hours": round(
                352147 * duration / len(texts) / 3600, 2
            ),
            "float32_corpus_bytes": 352147 * vectors.shape[1] * 4,
            "sample": "first 64 profiles; actual speed depends on length distribution and batching",
        }
    )
)
