"""BA audit A1.3 (full-pool Stage-1 retrieval) and A7 (serving latency).

Usage: python fullpool_latency.py <colab_results_dir> <bundle_data_dir> <out_dir>
A1.3 ranks every bundle profile for every evaluable labeled job (unjudged = non-relevant).
A7 times the exact saved architectures (config.json) with random weights: latency does not depend on weights.
"""
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoConfig, AutoModelForSequenceClassification

RES, DATA, OUT = (Path(a) for a in sys.argv[1:4])
jl = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
labels = jl(DATA / "workbook2_all_labels.jsonl")
jobs = {r["id"]: r for r in jl(DATA / "jobs_docs.jsonl")}
profs = {r["id"]: r for r in jl(DATA / "profs_docs.jsonl")}


def fmt_job(d):
    return f"Role: {d['Position']} | Keyword: {d['Primary Keyword']} | Exp: {d['Exp Years']} | Eng: {d['English Level']}\n{d['Long Description'][:2800]}"


def fmt_cv(d):
    return f"Role: {d['Position']} | Keyword: {d['Primary Keyword']} | Exp: {d['Experience Years']} | Eng: {d['English Level']}\n{(d['CV'] or '')[:3200]}"


# ---------------------------------------------------------------- A1.3 full pool
pos, lab, split_of = defaultdict(set), defaultdict(dict), {}
for r in labels:
    lab[r["job_id"]][r["profile_id"]] = r["employer_label"]
    split_of[r["job_id"]] = "test" if r["split"] == "test" else "dev"
    if r["employer_label"]:
        pos[r["job_id"]].add(r["profile_id"])
ev = [j for j in lab if 0 < len(pos[j]) < len(lab[j])]
pids = sorted(profs)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=dev)
P = st.encode([fmt_cv(profs[p]) for p in pids], normalize_embeddings=True, batch_size=64)
J = st.encode([fmt_job(jobs[j]) for j in ev], normalize_embeddings=True, batch_size=64)
tok = lambda s: re.findall(r"[a-z0-9+#.]+", (s or "").lower())
docs = [tok(fmt_cv(profs[p])) for p in pids]
df = Counter(w for d in docs for w in set(d))
N, avg = len(docs), np.mean([len(d) for d in docs])
tfs = [Counter(d) for d in docs]


def bm25(q):
    s = np.zeros(N)
    for w in set(tok(q)):
        if w not in df:
            continue
        idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
        for i, tf in enumerate(tfs):
            f = tf.get(w)
            if f:
                s[i] += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(docs[i]) / avg))
    return s


rng = np.random.default_rng(295)
res = {}
for name in ("MiniLM", "BM25", "Random"):
    acc = defaultdict(lambda: defaultdict(list))
    for qi, j in enumerate(ev):
        s = P @ J[qi] if name == "MiniLM" else bm25(fmt_job(jobs[j])) if name == "BM25" else rng.random(N)
        order = [pids[i] for i in np.argsort(-s, kind="stable")]
        rel = np.array([1.0 if p in pos[j] else 0.0 for p in order])
        R, sp = len(pos[j]), split_of[j]
        for k in (10, 50, 100, 200):
            acc[sp][f"recall@{k}"].append(rel[:k].sum() / R)
        ideal = sum(1 / math.log2(i + 2) for i in range(min(R, 10)))
        acc[sp]["ndcg@10_unjudged_as_nonrel"].append(sum(rel[i] / math.log2(i + 2) for i in range(10)) / ideal)
        acc[sp]["judged_share_of_top10"].append(sum(1 for p in order[:10] if p in lab[j]) / 10)
        acc[sp]["median_rank_of_positives"].append(float(np.median([order.index(p) + 1 for p in pos[j]])))
    res[name] = {sp: {k: float(np.mean(v)) for k, v in d.items()} for sp, d in acc.items()}
res["pool_size"] = N
res["evaluable_jobs"] = {"dev": sum(split_of[j] == "dev" for j in ev), "test": sum(split_of[j] == "test" for j in ev)}

# ---------------------------------------------------------------- A7 latency
lat = {"device": dev, "torch": torch.__version__, "dtype": "fp16", "batch": 16}


def timeit(fn, reps=12, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        if dev == "mps":
            torch.mps.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95)), "max_ms": float(max(ts))}


for name, cdir in (("ModernBERT-base_CE", "modernbert_distilled"), ("BGE-reranker-v2-m3_CE", "bge_m3_distilled")):
    cfg = AutoConfig.from_pretrained(RES / cdir)
    cfg.num_labels = 1
    model = AutoModelForSequenceClassification.from_config(cfg).to(dev).eval().half()
    lat[name] = {"params_M": sum(p.numel() for p in model.parameters()) / 1e6}
    for L in (512, 1536):
        for K in (20, 50, 100):
            ids = torch.randint(5, 1000, (K, L), device=dev)
            am = torch.ones_like(ids)

            @torch.inference_mode()
            def run():
                for b in range(0, K, 16):
                    model(input_ids=ids[b:b + 16], attention_mask=am[b:b + 16])

            lat[name][f"L{L}_K{K}"] = timeit(run, reps=6 if L == 1536 else 10)
            print(name, L, K, lat[name][f"L{L}_K{K}"], flush=True)
    del model
    if dev == "mps":
        torch.mps.empty_cache()

q = fmt_job(jobs[ev[0]])
lat["MiniLM_biencoder_query_plus_fullpool_dot"] = timeit(lambda: (P @ st.encode([q], normalize_embeddings=True)[0]).argsort())
lat["BM25_fullpool_pure_python"] = timeit(lambda: bm25(q), reps=5, warm=1)
json.dump({"A1_3_fullpool": res, "A7_latency": lat}, open(OUT / "fullpool_latency_results.json", "w"), indent=1)
print(json.dumps(res, indent=1))
