"""BA audit A3.2 — training-free graph baseline: personalized PageRank over the ESCO skill graph.

score(job, cv) = cosine( PPR(job required skills), PPR(cv linked skills) ) on the undirected ESCO
broader/narrower graph (alpha = 0.15, 20 power iterations). Fusion with ModernBERT_10k uses the
same 5-fold job-grouped Dev folds as audit_core.py; Test is descriptive only (fit on full Dev).

Usage: python graph_baseline.py <colab_results_dir> <bundle_data_dir> <out_dir>
"""
import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RES, DATA, OUT = (Path(a) for a in sys.argv[1:4])
jl = lambda p: [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
skills = jl(DATA / "esco_v1.2.1" / "skills.jsonl")
idx = {s["uri"]: i for i, s in enumerate(skills)}
rows, cols = [], []
for s in skills:
    for key in ("broader", "broader_skills"):
        v = s.get(key) or []
        for u in v if isinstance(v, list) else ast.literal_eval(v):
            if u in idx:
                rows += [idx[s["uri"]], idx[u]]
                cols += [idx[u], idx[s["uri"]]]
n = len(skills)
A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
A.data[:] = 1.0
deg = np.asarray(A.sum(1)).ravel()
deg[deg == 0] = 1.0
Pm = sp.diags(1.0 / deg) @ A


def ppr(uris, alpha=0.15, iters=20):
    e = np.zeros(n)
    for u in uris:
        if u in idx:
            e[idx[u]] += 1.0
    if e.sum() == 0:
        return e
    e /= e.sum()
    x = e.copy()
    for _ in range(iters):
        x = alpha * e + (1 - alpha) * (Pm.T @ x)
    return x


labels = jl(DATA / "workbook2_all_labels.jsonl")
pairs = {(r["job_id"], r["profile_id"]): r for r in jl(DATA / "workbook2_jobbert_sim60_all_pairs.jsonl")}
cache = {}


def vec(key, uris):
    if key not in cache:
        cache[key] = ppr(uris)
    return cache[key]


def gscore(j, p):
    r = pairs.get((j, p), {})
    a = vec(("j", j), [x["uri"] for x in r.get("job_requirements", [])])
    b = vec(("p", p), [x["uri"] for x in r.get("candidate_skills", [])])
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0


nn = np.load(RES / "exp2_neural_10k_oof_and_test.npz")
S = {}
for split, keep in (("dev", lambda r: r["split"] != "test"), ("test", lambda r: r["split"] == "test")):
    rs = [r for r in labels if keep(r)]
    S[split] = {"jid": np.array([r["job_id"] for r in rs]), "pid": np.array([r["profile_id"] for r in rs]),
                "y": np.array([int(r["employer_label"]) for r in rs]),
                "g": np.array([gscore(r["job_id"], r["profile_id"]) for r in rs]), "mb": nn[f"{split}_mb_dist10k"]}


def groups(ids):
    g = defaultdict(list)
    for i, j in enumerate(ids):
        g[j].append(i)
    return g


def zjob(x, jid):
    out = np.zeros_like(x, dtype=float)
    for ix in groups(jid).values():
        v = x[ix]
        out[ix] = (v - v.mean()) / (v.std() if v.std() > 1e-8 else 1.0)
    return out


def ndcg10(split, s):
    d = S[split]
    vals = {}
    for j, ix in groups(d["jid"]).items():
        if not 0 < d["y"][ix].sum() < len(ix):
            continue
        order = sorted(ix, key=lambda i: (-s[i], d["pid"][i]))
        r = d["y"][order][:10]
        ideal = np.sort(d["y"][ix])[::-1][:10]
        disc = 1 / np.log2(np.arange(2, 12))
        vals[j] = float((r * disc[: len(r)]).sum() / (ideal * disc[: len(ideal)]).sum())
    return vals


u = sorted(set(S["dev"]["jid"]))
np.random.default_rng(295).shuffle(u)
fmap = {j: i % 5 for i, j in enumerate(u)}
fold = np.array([fmap[j] for j in S["dev"]["jid"]])
X = {k: np.column_stack([S[k]["mb"], zjob(S[k]["mb"], S[k]["jid"]), S[k]["g"], zjob(S[k]["g"], S[k]["jid"])]) for k in S}
oof = np.zeros(len(fold))
for f in range(5):
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)).fit(X["dev"][fold != f], S["dev"]["y"][fold != f])
    oof[fold == f] = m.predict_proba(X["dev"][fold == f])[:, 1]
m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)).fit(X["dev"], S["dev"]["y"])
test_f = m.predict_proba(X["test"])[:, 1]


def paired(a, b, B=10000):
    k = sorted(a)
    d = np.array([a[q] - b[q] for q in k])
    sg = np.random.default_rng(295).integers(0, 2, size=(B, len(d))) * 2 - 1
    return {"mean_diff": float(d.mean()), "p": float((np.sum(np.abs((sg * d).mean(1)) >= abs(d.mean()) - 1e-12) + 1) / (B + 1)),
            "help": int((d > 1e-9).sum()), "hurt": int((d < -1e-9).sum())}


res = {"graph": {"nodes": n, "undirected_edges": len(rows) // 2}}
for split, fused in (("dev", oof), ("test", test_f)):
    g, mb, fu = ndcg10(split, S[split]["g"]), ndcg10(split, S[split]["mb"]), ndcg10(split, fused)
    res[split] = {"PPR_ESCO_standalone": float(np.mean(list(g.values()))), "MB10k": float(np.mean(list(mb.values()))),
                  "MB10k+PPR_LogReg": float(np.mean(list(fu.values()))), "fused_vs_MB10k": paired(fu, mb),
                  "zero_vector_pairs": int((S[split]["g"] == 0).sum())}
json.dump(res, open(OUT / "graph_baseline_results.json", "w"), indent=1)
print(json.dumps(res, indent=1))
