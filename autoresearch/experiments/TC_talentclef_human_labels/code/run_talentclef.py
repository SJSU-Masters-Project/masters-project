"""TC: TalentCLEF 2026 Task A dev/en human-label check (see ../protocol.md).

    python -I run_talentclef.py <repo_root> <taskA_dev_en_dir> <esco_dir> <subst_dir> <tagger_dir> <cache_dir> <out_dir>

Nothing is fitted on TalentCLEF. Skill links (JobBERT taggers -> MiniLM ESCO linker, sim > 0.6) are cached in
<cache_dir>, which must live outside the repository because it holds quotes from the TalentCLEF texts.
"""
import itertools
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr

REPO, DATA, ESCO, SUBST, TAGGERS, CACHE, OUT = (Path(a) for a in sys.argv[1:8])
sys.path.insert(0, str(REPO))
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
SEED = 295

queries = {p.name: p.read_text(encoding="utf-8") for p in sorted((DATA / "queries").iterdir())}
corpus = {p.name: p.read_text(encoding="utf-8") for p in sorted((DATA / "corpus").iterdir())}
qids, dids = sorted(queries), sorted(corpus)
rel = {q: set() for q in qids}
for line in open(DATA / "qrels.tsv", encoding="utf-8"):
    q, _, d, r = line.split()
    if int(r) > 0:
        rel[q].add(d)
print(len(qids), "queries", len(dids), "resumes", sum(map(len, rel.values())), "qrels", flush=True)

# ------------------------------------------------------------------ skill links (cached)
links_path = CACHE / "links.json"
if not links_path.exists():
    import torch
    from services.screening_worker.config import ScreeningConfig
    from services.screening_worker.models import DualJobBERTExtractor, MiniLMEscoLinker, load_esco_assets

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    cfg = ScreeningConfig(esco_dir=str(ESCO), tagger_dir=str(TAGGERS), device=dev, local_files_only=True)
    skills_rows, _g, _o, _graph, _prov = load_esco_assets(ESCO)
    t0 = time.time()
    linker = MiniLMEscoLinker(cfg, skills_rows=skills_rows, occ_rows=None)
    extractor = DualJobBERTExtractor(cfg)
    links = {}
    for kind, ids, texts in (("q", qids, queries), ("d", dids, corpus)):
        spans = extractor.extract([texts[i] for i in ids])
        for i, sps in zip(ids, spans, strict=True):
            out = {}
            for s, (u, sim) in zip(sps, linker.link([s.text for s in sps]) if sps else [], strict=True):
                if u is not None and (u not in out or sim > out[u][0]):
                    out[u] = (float(sim), s.text)
            links[f"{kind}:{i}"] = {u: list(v) for u, v in out.items()}
    links_path.write_text(json.dumps(links))
    print(f"linked {len(links)} docs in {time.time() - t0:.0f}s", flush=True)
links = json.loads(links_path.read_text())
qlinks = {q: links[f"q:{q}"] for q in qids}
dlinks = {d: links[f"d:{d}"] for d in dids}

# ------------------------------------------------------------------ systems
S = {}

# S1 BM25 (audit A1.3 code: tokens [a-z0-9+#.]+, k1 1.2, b 0.75)
tok = lambda s: re.findall(r"[a-z0-9+#.]+", (s or "").lower())
docs = [tok(corpus[d]) for d in dids]
df = Counter(w for d in docs for w in set(d))
N, avg = len(docs), np.mean([len(d) for d in docs])
tfs = [Counter(d) for d in docs]


def bm25(qtext):
    s = np.zeros(N)
    for w in set(tok(qtext)):
        if w not in df:
            continue
        idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
        for i, tf in enumerate(tfs):
            f = tf.get(w)
            if f:
                s[i] += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * len(docs[i]) / avg))
    return s


S["BM25"] = {q: bm25(queries[q]) for q in qids}

# S2 MiniLM cosine (default 256-token truncation)
import torch  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                         device="mps" if torch.backends.mps.is_available() else "cpu")
D = st.encode([corpus[d] for d in dids], normalize_embeddings=True, batch_size=32)
Q = st.encode([queries[q] for q in qids], normalize_embeddings=True, batch_size=32)
S["MiniLM"] = {q: D @ Q[i] for i, q in enumerate(qids)}

# S3 ESCO exact coverage
S["ESCO_exact"] = {q: np.array([len(set(qlinks[q]) & set(dlinks[d])) / max(1, len(qlinks[q])) for d in dids])
                   for q in qids}

# S4 ATSW v1 (Workbook-2 configuration)
from experiments.atsw.ablations import load_hybrid_taxonomy  # noqa: E402
from experiments.atsw.contracts import ATSWConfig  # noqa: E402
from experiments.atsw.screening_adapter import make_weight_fn, score_candidate_job_max_alignment  # noqa: E402
from experiments.atsw.substitutability import SubstitutabilityIndex  # noqa: E402

tax = load_hybrid_taxonomy(str(ESCO), str(SUBST / "djinni_skill_counts.json"), "0.5")
sub = SubstitutabilityIndex.load(SUBST)
acfg = ATSWConfig(tau_sub=0.15)
wfn = make_weight_fn(tax, sub, acfg)
t0 = time.time()
atsw = {}
for q in qids:
    reqs = [{"uri": u, "importance": "required"} for u in sorted(qlinks[q])]
    row = []
    for d in dids:
        cs = [{"uri": u, "evidence_verified": True, "verbatim_quote": v[1]} for u, v in sorted(dlinks[d].items())]
        r = score_candidate_job_max_alignment(cs, reqs, wfn, config=acfg)
        row.append(float(r["score"] or 0.0))
    atsw[q] = np.array(row)
S["ATSW_v1"] = atsw
print(f"ATSW scored in {time.time() - t0:.0f}s", flush=True)

# S5 PPR graph cosine (audit graph baseline)
esco_rows = [json.loads(x) for x in open(ESCO / "skills.jsonl", encoding="utf-8") if x.strip()]
idx = {s["uri"]: i for i, s in enumerate(esco_rows)}
rows, cols = [], []
for s in esco_rows:
    for key in ("broader", "broader_skills"):
        for u in s.get(key) or []:
            if u in idx:
                rows += [idx[s["uri"]], idx[u]]
                cols += [idx[u], idx[s["uri"]]]
n = len(esco_rows)
A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
A.data[:] = 1.0
deg = np.asarray(A.sum(1)).ravel()
deg[deg == 0] = 1.0
Pm = (sp.diags(1.0 / deg) @ A).T.tocsr()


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
        x = alpha * e + (1 - alpha) * (Pm @ x)
    return x


def unit(v):
    nv = np.linalg.norm(v)
    return v / nv if nv else v


PD = np.stack([unit(ppr(dlinks[d])) for d in dids])
S["PPR_graph"] = {q: PD @ unit(ppr(qlinks[q])) for q in qids}


# S6/S7 reciprocal rank fusion, k = 60
def ranks(s):
    order = np.lexsort((np.array(dids), -s))
    r = np.empty(len(s))
    r[order] = np.arange(1, len(s) + 1)
    return r


def rrf(a, b, k=60):
    return {q: 1 / (k + ranks(S[a][q])) + 1 / (k + ranks(S[b][q])) for q in qids}


S["RRF_MiniLM_ATSW"] = rrf("MiniLM", "ATSW_v1")
S["RRF_BM25_MiniLM"] = rrf("BM25", "MiniLM")


# ------------------------------------------------------------------ metrics
def per_query(s_by_q):
    out = {"MAP": [], "nDCG@10": [], "P@10": [], "R@100": []}
    for q in qids:
        order = np.lexsort((np.array(dids), -s_by_q[q]))
        hits = np.array([dids[i] in rel[q] for i in order], dtype=float)
        R = len(rel[q])
        prec = np.cumsum(hits) / np.arange(1, N + 1)
        out["MAP"].append(float((prec * hits).sum() / R))
        disc = 1 / np.log2(np.arange(2, 12))
        out["nDCG@10"].append(float((hits[:10] * disc).sum() / disc[: min(10, R)].sum()))
        out["P@10"].append(float(hits[:10].mean()))
        out["R@100"].append(float(hits[:100].sum() / R))
    return {k: np.array(v) for k, v in out.items()}


rng = np.random.default_rng(SEED)
floor_ap, floor_nd = [], []
for q in qids:
    R = len(rel[q])
    lab = np.zeros(N)
    lab[:R] = 1
    aps, nds = [], []
    for _ in range(10000):
        h = rng.permutation(lab)
        prec = np.cumsum(h) / np.arange(1, N + 1)
        aps.append((prec * h).sum() / R)
        disc = 1 / np.log2(np.arange(2, 12))
        nds.append((h[:10] * disc).sum() / disc[: min(10, R)].sum())
    floor_ap.append(np.mean(aps))
    floor_nd.append(np.mean(nds))
floor = {"MAP": float(np.mean(floor_ap)), "nDCG@10": float(np.mean(floor_nd))}


def boot(v, B=10000):
    r = np.random.default_rng(SEED)
    m = v[r.integers(0, len(v), (B, len(v)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def signflip(a, b):
    d = a - b
    obs = abs(d.mean())
    pats = np.array(list(itertools.product([1, -1], repeat=len(d))))
    return float(np.mean(np.abs((pats * d).mean(1)) >= obs - 1e-12))


PQ = {k: per_query(v) for k, v in S.items()}
summary = {}
for k, m in PQ.items():
    summary[k] = {mk: {"mean": float(v.mean()), "ci95": boot(v)} for mk, v in m.items()}
    summary[k]["MAP_floor_normalized"] = float((m["MAP"].mean() - floor["MAP"]) / (1 - floor["MAP"]))
    summary[k]["per_query_MAP"] = dict(zip(qids, map(float, m["MAP"]), strict=True))

pairs = [("BM25", "MiniLM"), ("ATSW_v1", "BM25"), ("ATSW_v1", "MiniLM"), ("ATSW_v1", "ESCO_exact"),
         ("PPR_graph", "ATSW_v1"), ("RRF_MiniLM_ATSW", "MiniLM"), ("RRF_MiniLM_ATSW", "RRF_BM25_MiniLM"),
         ("RRF_BM25_MiniLM", "MiniLM")]
tests = {}
for a, b in pairs:
    d = PQ[a]["MAP"] - PQ[b]["MAP"]
    tests[f"{a}_vs_{b}"] = {"delta_MAP": float(d.mean()), "help": int((d > 1e-9).sum()), "hurt": int((d < -1e-9).sum()),
                            "p_signflip_exact": signflip(PQ[a]["MAP"], PQ[b]["MAP"])}

# exploratory: shortcut correlations (within query, mean over queries)
length = np.array([len(corpus[d].split()) for d in dids], dtype=float)
nlinks = np.array([len(dlinks[d]) for d in dids], dtype=float)


def wq_spearman(vals_by_q, x):
    return float(np.mean([spearmanr(vals_by_q[q], x).statistic for q in qids]))


gold = {q: np.array([1.0 if d in rel[q] else 0.0 for d in dids]) for q in qids}
shortcuts = {"gold": {"length": wq_spearman(gold, length), "n_links": wq_spearman(gold, nlinks)}}
for k in ("BM25", "MiniLM", "ESCO_exact", "ATSW_v1", "PPR_graph"):
    shortcuts[k] = {"length": wq_spearman(S[k], length), "n_links": wq_spearman(S[k], nlinks)}

coverage = {
    "job_links_mean": float(np.mean([len(qlinks[q]) for q in qids])),
    "job_links_min": int(min(len(qlinks[q]) for q in qids)),
    "resume_links_mean": float(nlinks.mean()),
    "resumes_zero_links": int((nlinks == 0).sum()),
    "subst_index_coverage_of_job_links": float(np.mean([u in sub.lookup for q in qids for u in qlinks[q]])),
}

res = {"data": {"queries": len(qids), "resumes": N, "qrels": int(sum(map(len, rel.values()))),
                "relevant_per_query": {q: len(rel[q]) for q in qids}},
       "random_floor": floor, "systems": summary, "paired_tests_MAP": tests,
       "exploratory_shortcut_spearman": shortcuts, "exploratory_linker_coverage": coverage}
(OUT / "talentclef_dev_en_results.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: round(v["MAP"]["mean"], 4) for k, v in summary.items()}, indent=1))
print("floor", floor)
print(json.dumps(tests, indent=1))
print(json.dumps(shortcuts, indent=1))
print(json.dumps(coverage, indent=1))
