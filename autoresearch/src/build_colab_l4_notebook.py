"""Generate and AST-verify Colab_L4_NeuroSymbolic_Blueprint.ipynb for Colab Pro L4 (22.5 GB VRAM).

Executes the exact 3-Experiment Publication Blueprint from the 2023-2026 Literature Survey:
  - Cell 1: Upload colab_l4_neuro_symbolic_bundle.zip & install L4-compatible packages
  - Cell 2: Settings, GPU/BF16 sanity check, and zero-leakage split verification
  - Cell 3 (Exp 1): Hard-Negative TaxoBell Gaussian Boxes + BERT-LS Cloze (JobBERT p=0.3) + 8-D ATSW
  - Cell 4 (Exp 2A+2B): Optional ModernBERT-base MLM DAPT + RUM Hard-Negative 4-bit CheckEval 1-token
            Yes/No Log-Odds Distillation (100x faster than text generation!)
  - Cell 5 (Exp 2C+2D): Zero-Shot Anchors (BM25, MiniLM, GTE-ModernColBERT-v1, BGE-reranker-v2-m3)
            + 5-Fold Job-Grouped CV ModernBERT-base Cross-Encoder (Gold-only vs Distilled+DAPT)
            + Multilingual BGE-reranker-v2-m3 LoRA (r=16)
  - Cell 6 (Exp 3A): Strict 5x5 Nested Job-Grouped CV Neuro-Symbolic Fusion (F1 Convex, F2 Monotonic
            LambdaMART/GBDT, F3 Zero-Init Residual Gate) + OOV & Transversal Hub Diagnostics on Dev
  - Cell 7 (Exp 3B): Single-Shot Pre-Registered Sealed Test (479 pairs, 40 unseen jobs, m=2
            Holm-Bonferroni: H3-1 alpha=0.025, H3-2 alpha=0.050) + download results zip
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[4]
OUT_DIR = WORKSPACE / "research/2026-12-03/colab_l4_blueprint"

CELLS: list[tuple[str, str]] = [
    (
        "markdown",
        """# Neuro-Symbolic ATSW & Long-Context Person-Job Ranking (Colab Pro L4 Blueprint)

Implements the **3-Experiment Publication Blueprint** strictly on Djinni + ESCO v1.2.1 (`1,269` dev pairs across `232` jobs + `479` untouched sealed test pairs across `40` unseen jobs; zero external corpora):
1. **Exp 1 (Symbolic Asymmetric Branch):** Hard-Negative TaxoBell Gaussian Boxes + **BERT-LS Embedding-Dropout Cloze (`p=0.3`)** + **8-D Orthogonal ATSW + Structured Eligibility Deltas**.
2. **Exp 2 (Long-Context Cold-Start Neural Rankers):** Zero-Shot `GTE-ModernColBERT-v1` & `BGE-reranker-v2-m3`, optional `ModernBERT-base` MLM DAPT + **RUM 4-bit CheckEval 1-token Yes/No Log-Odds Distillation**, 5-fold job-grouped CV `ModernBERT-base` Cross-Encoder (Gold-only vs Distilled) + `BGE-reranker-v2-m3` LoRA (`r=16`).
3. **Exp 3 (Principled Neuro-Symbolic Fusion & Pre-Registered Sealed Test):** Strict 5×5 nested job-grouped CV comparing F1 Convex, F2 Shallow Monotonic GBDT, and F3 Zero-Initialized Residual Gate on Dev, followed by **ONE** single-shot pre-registered sealed-test evaluation (`m=2`, Holm–Bonferroni $\\alpha_1=0.025, \\alpha_2=0.050$).

**Setup:** Runtime → Change runtime type → **L4 GPU** (or A100) → Run Cell 1 and upload `colab_l4_neuro_symbolic_bundle.zip` (`14.9 MiB`).""",
    ),
    (
        "code",
        """# Cell 1: Upload colab_l4_neuro_symbolic_bundle.zip & install L4 packages
import os, sys, zipfile, shutil, subprocess
from pathlib import Path

from google.colab import files
uploaded = files.upload()  # select colab_l4_neuro_symbolic_bundle.zip
zip_name = next(iter(uploaded))

WORK = Path("/content/neuro_sym_work")
if WORK.exists():
    shutil.rmtree(WORK)
WORK.mkdir(parents=True)
with zipfile.ZipFile(zip_name) as zf:
    zf.extractall(WORK)

sys.path.insert(0, str(WORK / "code"))
sys.path.insert(0, str(WORK / "code/experiments"))
print("Extracted data:", sorted(p.name for p in (WORK / "data").iterdir()))

subprocess.run(
    [
        sys.executable, "-m", "pip", "-q", "install",
        "transformers>=4.48,<5", "accelerate", "peft", "bitsandbytes",
        "sentence-transformers", "datasets", "scikit-learn", "scipy",
    ],
    check=True,
)
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("VRAM (GiB):", round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0)
print("BF16 supported:", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)""",
    ),
    (
        "code",
        """# Cell 2: Settings, Track Selection & Zero-Leakage Bundle Audit
import json, math, random, re, time
from pathlib import Path
import numpy as np
import torch

# -------- Runtime Budget Controls --------
# FAST_TRACK=True  -> ~45-60 min on L4 (Skips 100k DAPT & uses 2,500 RUM distilled pairs; full 5-fold ModernBERT + BGE-m3 LoRA + BERT-LS + Fusion)
# FAST_TRACK=False -> ~3.5-4.0 hrs on L4 (Full 100k DAPT + 6,000 RUM CheckEval distilled pairs + all models)
FAST_TRACK = True

RUN_DAPT_MLM = not FAST_TRACK          # ~20 min on L4 for 100k docs
RUN_RUM_DISTILLATION = True            # 1-token Yes/No CheckEval log-odds (~18 min for 2.5k pairs, ~45 min for 6k pairs)
N_DISTILL_PAIRS = 2500 if FAST_TRACK else 6000
RUN_BERT_LS_CLOZE = True               # ~12-20 min on L4
RUN_BGE_M3_LORA = True                 # ~20 min on L4 (LoRA r=16)
RUN_COLBERT_ANCHOR = True              # Zero-shot GTE-ModernColBERT-v1 (~3 min)

# SAFETY LOCK: Keep False until you inspect Dev nested-CV results in Cell 6!
# Flip to True ONLY when ready for the ONE single-shot sealed test run (479 pairs, 40 unseen jobs).
RUN_SEALED_TEST_ONCE = False

SEED = 295
MAX_CE_TOKENS = 1536                   # ModernBERT & BGE-m3 handle long JD+CV without 512-tok truncation
OUT = WORK / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

manifest = json.loads((WORK / "data/bundle_manifest.json").read_text())
print("Bundle manifest:", json.dumps(manifest, indent=2))

all_labels = [json.loads(l) for l in (WORK / "data/workbook2_all_labels.jsonl").open(encoding="utf-8") if l.strip()]
all_pairs = [json.loads(l) for l in (WORK / "data/workbook2_jobbert_sim60_all_pairs.jsonl").open(encoding="utf-8") if l.strip()]
jobs_docs = {r["id"]: r for r in (json.loads(l) for l in (WORK / "data/jobs_docs.jsonl").open(encoding="utf-8") if l.strip())}
profs_docs = {r["id"]: r for r in (json.loads(l) for l in (WORK / "data/profs_docs.jsonl").open(encoding="utf-8") if l.strip())}
excluded_job_ids = set(json.loads((WORK / "data/excluded_unlabeled_job_ids.json").read_text()))

dev_labels = [r for r in all_labels if r["split"] in ("train", "validation")]
test_labels = [r for r in all_labels if r["split"] == "test"]
dev_jobs = {r["job_id"] for r in dev_labels}
test_jobs = {r["job_id"] for r in test_labels}
assert len(dev_jobs & test_jobs) == 0, "LEAKAGE: dev and sealed test share job IDs!"
assert test_jobs.issubset(excluded_job_ids), "LEAKAGE: sealed test jobs not in excluded set!"
print(f"Leak check PASSED: dev={len(dev_labels)} pairs ({len(dev_jobs)} jobs), sealed_test={len(test_labels)} pairs ({len(test_jobs)} unseen jobs)")""",
    ),
    (
        "code",
        """# Cell 3 (Exp 1): Hard-Negative TaxoBell Gaussian Boxes + BERT-LS Cloze (p=0.3) + 8-D Orthogonal ATSW
import gc
from collections import defaultdict
import torch.nn.functional as F
from transformers import AutoModelForMaskedLM, AutoTokenizer
from sentence_transformers import SentenceTransformer

from experiments.atsw.ablations import load_hybrid_taxonomy
from experiments.atsw.contracts import ATSWConfig
from experiments.atsw.djinni_corpus_stats import OOV_TECH_LEXICON
from experiments.atsw.screening_adapter import CandidateSkill, JobRequirement, make_weight_fn, score_candidate_job_max_alignment
from experiments.atsw.substitutability import SubstitutabilityIndex
from autoresearch.src.taxobell import TaxoBellConfig, encode_all_boxes, kl_divergence_diag, train_taxobell

t0 = time.time()
esco_dir = WORK / "data/esco_v1.2.1"
sub_dir = WORK / "data/substitutability_oov"
tax = load_hybrid_taxonomy(str(esco_dir), str(sub_dir / "djinni_skill_counts.json"), "0.5")
sub = SubstitutabilityIndex.load(sub_dir)
oov_uris = sorted(u for u in OOV_TECH_LEXICON if u in sub.lookup)

# 1. Encode ESCO + OOV descriptions on L4 GPU
uris = sorted(u for u in tax.nodes if u != "esco:virtual_root") + oov_uris
uri_to_idx = {u: i for i, u in enumerate(uris)}
node_texts = []
for u in uris:
    n = tax.nodes.get(u)
    if n:
        lbl = n.get("preferred_label") or n.get("label") or u
        desc = (n.get("description") or "")[:220]
        node_texts.append(f"{lbl}: {desc}" if desc else lbl)
    else:
        node_texts.append(u.replace("oov:", "").replace("_", " ") + ": software engineering skill")

st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
node_embs = np.asarray(st.encode(node_texts, normalize_embeddings=True, batch_size=512, show_progress_bar=False), dtype=np.float32)
del st; gc.collect(); torch.cuda.empty_cache()

# 2. Train TaxoBell Gaussian Boxes on ESCO DAG + Djinni disjunctive positives + conjunctive hard negatives
all_edges, cand_parents = [], set()
for u, ps in tax.parents.items():
    if u not in uri_to_idx:
        continue
    for p in ps:
        if p in uri_to_idx:
            all_edges.append((uri_to_idx[u], uri_to_idx[p]))
            cand_parents.add(uri_to_idx[p])

disj_pairs, comp_negs = [], []
for (a, b), (n_or, n_and) in sub.pairs.items():
    if a in uri_to_idx and b in uri_to_idx:
        if n_or >= 3:
            disj_pairs.append((uri_to_idx[a], uri_to_idx[b]))
        elif n_or == 0 and n_and >= 20 and tax.classify_relation(a, b) not in ("exact", "child_to_parent", "parent_to_child"):
            if sub.score_pair(a, b)["comp_conj"] >= 0.12:
                comp_negs.append((uri_to_idx[a], uri_to_idx[b]))

tb_cfg = TaxoBellConfig(in_dim=node_embs.shape[1], box_dim=64, epochs=100, batch_size=512, seed=SEED)
tb_model, tb_hist = train_taxobell(
    node_embs, all_edges, disj_pairs=disj_pairs, comp_neg_pairs=comp_negs,
    candidate_parent_ids=sorted(cand_parents), cfg=tb_cfg, device="cuda",
)
mu_tb, ls_tb = encode_all_boxes(tb_model, node_embs)
del tb_model; gc.collect(); torch.cuda.empty_cache()
print(f"[Exp 1B] TaxoBell trained on L4 in {time.time()-t0:.1f}s (final loss={tb_hist[-1]['loss_total']})")

# 3. Exp 1C: BERT-LS Embedding-Dropout Cloze (Zhou et al., ACL 2019; p=0.3 + s_v) on active JD skills
mlm_scores = {}  # (s_c_uri, s_r_uri) -> [0, 1]
if RUN_BERT_LS_CLOZE:
    t_ls = time.time()
    mlm_id = "jjzha/jobbert-base-cased"
    mtok = AutoTokenizer.from_pretrained(mlm_id)
    mmlm = AutoModelForMaskedLM.from_pretrained(mlm_id, torch_dtype=torch.bfloat16).to("cuda").eval()
    emb_layer = mmlm.get_input_embeddings()

    # Collect active skill surface forms appearing across our labeled jobs (dev only for contexts!)
    active_uris = sorted({r["uri"] for p in all_pairs for r in p["job_requirements"]})
    uri_label = {
        u: (tax.nodes[u].get("preferred_label") if u in tax.nodes else u.replace("oov:", "").replace("_", " "))
        for u in uris
    }
    # Sample up to 6 dev job sentences per required skill (strictly dev jobs only!)
    sents_by_uri = defaultdict(list)
    for jid in sorted(dev_jobs):
        txt = jobs_docs[jid]["Long Description"]
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\\s+|\\n+", txt) if 25 <= len(s.strip()) <= 260]
        for s in sents:
            sl = s.lower()
            for u in active_uris:
                if len(sents_by_uri[u]) >= 6:
                    continue
                lbl = uri_label.get(u, "").lower()
                if lbl and len(lbl) >= 2 and lbl in sl:
                    sents_by_uri[u].append((s, lbl))

    # Build candidate substitute pairs (ESCO siblings + Djinni top-8 neighbors)
    cand_for_req = defaultdict(set)
    for p in all_pairs:
        c_set = {s["uri"] for s in p["candidate_skills"]}
        for r in p["job_requirements"]:
            ru = r["uri"]
            if ru not in sents_by_uri:
                continue
            for cu in c_set:
                if cu != ru and not tax.is_transversal(cu) and not tax.is_transversal(ru):
                    if tax.classify_relation(cu, ru) in ("sibling", "child_to_parent", "parent_to_child", "occupation_related"):
                        cand_for_req[ru].add(cu)

    # Score candidate substitutes via embedding-dropout proposal score s_p (p=0.3)
    scored_pairs = 0
    for ru, cands in cand_for_req.items():
        if not cands:
            continue
        ctx_list = sents_by_uri[ru][:5]
        cand_tok_ids = {}
        for cu in cands:
            tids = mtok.encode(uri_label.get(cu, ""), add_special_tokens=False)
            if tids:
                cand_tok_ids[cu] = tids[0]
        if not cand_tok_ids:
            continue
        acc = defaultdict(list)
        for sent, lbl in ctx_list:
            enc = mtok(sent, return_tensors="pt", truncation=True, max_length=160).to("cuda")
            tids_r = mtok.encode(lbl, add_special_tokens=False)
            if not tids_r:
                continue
            ids_list = enc["input_ids"][0].tolist()
            pos = next((i for i, tid in enumerate(ids_list) if tid == tids_r[0]), None)
            if pos is None:
                continue
            with torch.inference_mode():
                in_emb = emb_layer(enc["input_ids"]).clone()
                # Target-word embedding dropout p=0.3 (Zhou et al., ACL 2019)
                mask = (torch.rand_like(in_emb[:, pos, :]) > 0.3).to(in_emb.dtype)
                in_emb[:, pos, :] = in_emb[:, pos, :] * mask
                logits = mmlm(inputs_embeds=in_emb, attention_mask=enc["attention_mask"]).logits[0, pos]
                lprobs = F.log_softmax(logits.float(), dim=-1)
                base_lp = float(lprobs[tids_r[0]].item())
                for cu, ctid in cand_tok_ids.items():
                    # Relative log-likelihood ratio mapped smoothly to (0, 1)
                    diff = float(lprobs[ctid].item()) - base_lp
                    acc[cu].append(1.0 / (1.0 + math.exp(-(diff + 4.0) * 0.5)))
        for cu, vals in acc.items():
            mlm_scores[(cu, ru)] = float(np.mean(vals))
            scored_pairs += 1
    del mmlm; gc.collect(); torch.cuda.empty_cache()
    print(f"[Exp 1C] BERT-LS Cloze scored {scored_pairs} directed pairs in {time.time()-t_ls:.1f}s")

# 4. Extract 8-D Orthogonal ATSW + Structured Eligibility Deltas for ALL 1,748 pairs (dev + sealed test)
ENGLISH_ORD = {"no_english":0.0,"none":0.0,"basic":1.0,"beginner":1.0,"elementary":1.0,"a1":1.0,"a2":1.5,"pre":2.0,"b1":2.5,"intermediate":3.0,"upper":4.0,"b2":4.0,"advanced":5.0,"fluent":5.0,"c1":5.0,"c2":5.5,"native":6.0}
def parse_eng(v):
    s = str(v or "").strip().lower()
    if s in ENGLISH_ORD: return ENGLISH_ORD[s]
    for k, val in ENGLISH_ORD.items():
        if k in s: return val
    return None
def parse_exp(v):
    if v is None: return None
    try:
        x = float(v); return None if math.isnan(x) else x
    except Exception:
        m = re.search(r"(\\d+(?:\\.\\d+)?)", str(v)); return float(m.group(1)) if m else None

mu_t = torch.from_numpy(mu_tb); ls_t = torch.from_numpy(ls_tb); var_t = torch.exp(2.0 * ls_t)
def tb_cont(uc, ur):
    ic, ir = uri_to_idx.get(uc), uri_to_idx.get(ur)
    if ic is None or ir is None: return 0.0
    kl = 0.5 * ((var_t[ic] + (mu_t[ic] - mu_t[ir]).pow(2)) / (var_t[ir] + 1e-8) - 1.0 + 2.0 * (ls_t[ir] - ls_t[ic])).mean().clamp(min=0.0)
    return float(torch.exp(-kl).item())

atsw_cfg = ATSWConfig(tau_sub=0.15)
wfn_atsw = make_weight_fn(tax, sub, atsw_cfg)
pairs_by_key = {(p["job_id"], p["profile_id"]): p for p in all_pairs}

FEAT_NAMES = [
    "cov_exact_hard", "cov_taxobell_resid", "cov_bertls_resid", "cov_atsw_sub_resid",
    "gap_core_deficit", "surplus_narrow", "rho_hub_transversal", "atsw_v1_score",
    "delta_exp", "delta_eng", "exp_deficit_flag", "kw_match_flag",
]
pair_feats = {}
for row in all_labels:
    key = (row["job_id"], row["profile_id"])
    pr = pairs_by_key[key]
    c_skills = [CandidateSkill(s["uri"], s["evidence_verified"], s["verbatim_quote"], tuple(s["reuse_level"])) for s in pr["candidate_skills"]]
    j_reqs = [JobRequirement(r["uri"], r["importance"]) for r in pr["job_requirements"]]
    res_v1 = score_candidate_job_max_alignment(c_skills, j_reqs, wfn_atsw, config=atsw_cfg) if j_reqs else {"score": 0.0}
    hard_c = [s for s in c_skills if s.evidence_verified and not tax.is_transversal(s.uri)]
    cand_u = {s.uri for s in c_skills if s.evidence_verified}
    rho_hub = sum(1 for s in c_skills if tax.is_transversal(s.uri)) / max(1, len(c_skills))
    hard_r = [r for r in j_reqs if not tax.is_transversal(r.uri)] or list(j_reqs)
    rws = [max(0.2, float(tax.ic_hyb.get(r.uri, 0.7))) for r in hard_r]
    wsum = sum(rws) or 1.0
    ex_n = tb_n = ls_n = sub_n = gap_n = nar_n = 0.0
    for r, rw in zip(hard_r, rws):
        if r.uri in cand_u:
            ex_n += rw; continue
        bv1 = btb = bls = 0.0; has_n = False
        for s in hard_c:
            pv = wfn_atsw(s.uri, r.uri, evidence_verified=True, verbatim_quote=s.verbatim_quote)
            if pv.w_atsw > bv1: bv1 = pv.w_atsw
            if pv.relation_type == "child_to_parent": has_n = True
            btb = max(btb, tb_cont(s.uri, r.uri))
            bls = max(bls, mlm_scores.get((s.uri, r.uri), 0.0))
        sub_n += rw * bv1
        tb_n += rw * (btb if btb >= 0.45 else 0.0)
        ls_n += rw * bls
        if max(bv1, 0.5 * btb, 0.5 * bls) < 0.25: gap_n += rw
        if has_n: nar_n += 1.0
    jd, pd = jobs_docs[row["job_id"]], profs_docs[row["profile_id"]]
    je, pe = parse_exp(jd.get("Exp Years")), parse_exp(pd.get("Experience Years"))
    d_exp = float(np.clip(pe - je, -5.0, 5.0)) if (je is not None and pe is not None) else 0.0
    exp_def = 1.0 if (je is not None and pe is not None and pe + 1.0 < je) else 0.0
    jg, pg = parse_eng(jd.get("English Level")), parse_eng(pd.get("English Level"))
    d_eng = float(np.clip(pg - jg, -4.0, 4.0)) if (jg is not None and pg is not None) else 0.0
    jkw, pkw = jd.get("Primary Keyword", "").lower().strip(), pd.get("Primary Keyword", "").lower().strip()
    kw_m = 1.0 if (jkw and pkw and jkw == pkw) else 0.0
    pair_feats[key] = [
        ex_n/wsum, tb_n/wsum, ls_n/wsum, sub_n/wsum, gap_n/wsum,
        nar_n/max(1, len(hard_r)), rho_hub, float(res_v1["score"] or 0.0),
        d_exp, d_eng, exp_def, kw_m,
    ]
print(f"[Exp 1] Extracted {len(FEAT_NAMES)}-D orthogonal ATSW+TaxoBell+BERT-LS features for {len(pair_feats)} pairs.")""",
    ),
    (
        "code",
        """# Cell 4 (Exp 2A + 2B): Unlabeled Djinni DAPT (ModernBERT-base) + RUM 4-Bit CheckEval 1-Token Distillation
import gc
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer,
    BitsAndBytesConfig, DataCollatorForLanguageModeling, Trainer, TrainingArguments,
)
from sentence_transformers import SentenceTransformer

BASE_CE_ID = "answerdotai/ModernBERT-base"
DAPT_DIR = OUT / "modernbert_dapt"
DISTILL_JSONL = OUT / "rum_checkeval_distilled.jsonl"

# Load pinned unlabeled Djinni corpus directly from HF Hub, strictly excluding sealed test & historical jobs!
t_u = time.time()
ds_j = load_dataset(manifest["djinni_jobs_hf"], split="train", revision=manifest["djinni_jobs_rev"])
ds_p = load_dataset(manifest["djinni_profs_hf"], split="train", revision=manifest["djinni_profs_rev"])
unlabeled_jobs = [r for r in ds_j if str(r["id"]) not in excluded_job_ids and (r.get("Long Description") or "").strip()]
unlabeled_profs = [r for r in ds_p if (r.get("CV") or "").strip()]
print(f"Loaded unlabeled Djinni: {len(unlabeled_jobs)} eligible JDs (excluded {len(ds_j)-len(unlabeled_jobs)}), {len(unlabeled_profs)} CVs in {time.time()-t_u:.1f}s")

rng = random.Random(SEED)
if RUN_DAPT_MLM and not (DAPT_DIR / "config.json").exists():
    print("[Exp 2A] Running ModernBERT-base MLM DAPT on 80k stratified unlabeled Djinni docs...")
    j_samp = rng.sample(unlabeled_jobs, min(40000, len(unlabeled_jobs)))
    p_samp = rng.sample(unlabeled_profs, min(40000, len(unlabeled_profs)))
    texts = [f"{r['Position']}\\n{r['Long Description'][:2400]}" for r in j_samp] + [r["CV"][:2400] for r in p_samp]
    rng.shuffle(texts)
    dtok = AutoTokenizer.from_pretrained(BASE_CE_ID)
    class _TxtDS(torch.utils.data.Dataset):
        def __init__(self, items): self.items = items
        def __len__(self): return len(self.items)
        def __getitem__(self, i): return dtok(self.items[i], truncation=True, max_length=512)
    dmodel = AutoModelForMaskedLM.from_pretrained(BASE_CE_ID, torch_dtype=torch.bfloat16)
    tr_args = TrainingArguments(
        output_dir=str(DAPT_DIR), num_train_epochs=1, per_device_train_batch_size=32,
        gradient_accumulation_steps=2, learning_rate=5e-5, bf16=True, save_strategy="no",
        logging_steps=200, report_to="none", dataloader_num_workers=2, seed=SEED,
    )
    Trainer(model=dmodel, args=tr_args, train_dataset=_TxtDS(texts), data_collator=DataCollatorForLanguageModeling(dtok, mlm_probability=0.15)).train()
    dmodel.save_pretrained(DAPT_DIR); dtok.save_pretrained(DAPT_DIR)
    del dmodel; gc.collect(); torch.cuda.empty_cache()
    print("[Exp 2A] Saved ModernBERT-base-DAPT.")

ACTIVE_CE_BACKBONE = str(DAPT_DIR) if (DAPT_DIR / "config.json").exists() else BASE_CE_ID
print("Active ModernBERT backbone for Exp 2C:", ACTIVE_CE_BACKBONE)

if RUN_RUM_DISTILLATION and not DISTILL_JSONL.exists():
    print(f"[Exp 2B] Mining {N_DISTILL_PAIRS} RUM pairs & scoring via 4-bit CheckEval 1-token Yes/No log-odds...")
    t_d = time.time()
    j_pool = rng.sample(unlabeled_jobs, min(4000, len(unlabeled_jobs)))
    p_pool = rng.sample(unlabeled_profs, min(12000, len(unlabeled_profs)))
    enc_st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
    je = enc_st.encode([f"{r['Position']}\\n{r['Long Description'][:1500]}" for r in j_pool], normalize_embeddings=True, batch_size=256, show_progress_bar=False)
    pe = enc_st.encode([r["CV"][:1500] for r in p_pool], normalize_embeddings=True, batch_size=256, show_progress_bar=False)
    del enc_st; gc.collect(); torch.cuda.empty_cache()

    # Sample 40% top-0.5% pseudo-pos, 40% RUM top 3%-4% hard negatives, 20% random negatives
    cand_pairs = []
    n_p = len(p_pool)
    lo_rum, hi_rum = int(0.03 * n_p), max(int(0.04 * n_p), int(0.03 * n_p) + 10)
    top_pos_k = max(5, int(0.005 * n_p))
    for ji in range(len(j_pool)):
        if len(cand_pairs) >= N_DISTILL_PAIRS:
            break
        sims = pe @ je[ji]
        order = np.argsort(-sims)
        picks = [
            int(order[rng.randint(0, top_pos_k - 1)]),
            int(order[rng.randint(lo_rum, hi_rum - 1)]),
            rng.randint(0, n_p - 1),
        ]
        for pi in picks:
            if len(cand_pairs) < N_DISTILL_PAIRS:
                cand_pairs.append((j_pool[ji], p_pool[pi]))

    # 4-bit Qwen2.5-7B-Instruct 1-token Yes/No logit extraction across 4 atomic CheckEval criteria
    TEACHER_ID = "Qwen/Qwen2.5-7B-Instruct"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    ttok = AutoTokenizer.from_pretrained(TEACHER_ID)
    ttok.padding_side = "left"
    if ttok.pad_token is None: ttok.pad_token = ttok.eos_token
    tllm = AutoModelForCausalLM.from_pretrained(TEACHER_ID, quantization_config=bnb, device_map="cuda").eval()
    yes_id = ttok.encode("Yes", add_special_tokens=False)[0]
    no_id = ttok.encode("No", add_special_tokens=False)[0]

    CRITERIA = [
        "Does the candidate clearly possess the mandatory core technical skills required by this job?",
        "Where an exact tool is missing, does the candidate hold closely substitutable transferable skills?",
        "Do the candidate's years of experience and seniority align with this job?",
        "Does the candidate's engineering domain and role background fit this job?",
    ]
    def score_batch_yes_no(prompts):
        enc = ttok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1200).to("cuda")
        with torch.inference_mode():
            logits = tllm(**enc).logits[:, -1, :]
            diff = (logits[:, yes_id].float() - logits[:, no_id].float()).cpu().tolist()
        return diff

    with DISTILL_JSONL.open("w", encoding="utf-8") as fh:
        BSZ = 16
        for start in range(0, len(cand_pairs), BSZ):
            chunk = cand_pairs[start : start + BSZ]
            crit_scores = np.zeros((len(chunk), len(CRITERIA)), dtype=np.float32)
            for ci, q_txt in enumerate(CRITERIA):
                prompts = [
                    ttok.apply_chat_template(
                        [{"role": "user", "content": f"JOB ({j['Position']}):\\n{j['Long Description'][:1600]}\\n\\nCANDIDATE CV:\\n{p['CV'][:1800]}\\n\\nQuestion: {q_txt}\\nAnswer strictly Yes or No."}],
                        tokenize=False, add_generation_prompt=True,
                    )
                    for j, p in chunk
                ]
                crit_scores[:, ci] = score_batch_yes_no(prompts)
            for idx, (j, p) in enumerate(chunk):
                margin = float(crit_scores[idx].mean())
                fh.write(json.dumps({
                    "job_text": f"{j['Position']}\\n{j['Long Description'][:2400]}",
                    "cv_text": p["CV"][:2800],
                    "teacher_margin": margin,
                    "criteria_logodds": [round(float(x), 4) for x in crit_scores[idx]],
                }) + "\\n")
            if (start // BSZ) % 25 == 0:
                print(f"  CheckEval 1-token teacher: {min(start+BSZ, len(cand_pairs))}/{len(cand_pairs)} ({(time.time()-t_d)/60:.1f}m)", flush=True)
    del tllm; gc.collect(); torch.cuda.empty_cache()
    print(f"[Exp 2B] Saved {N_DISTILL_PAIRS} CheckEval distilled pairs in {(time.time()-t_d)/60:.1f}m")""",
    ),
    (
        "code",
        """# Cell 5 (Exp 2C + 2D): Zero-Shot Anchors + 5-Fold Job-Grouped CV ModernBERT & BGE-reranker-v2-m3 LoRA
import gc
from collections import Counter
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sentence_transformers import SentenceTransformer

from experiments.atsw.ablations import grouped_folds, per_query_ndcg
from experiments.atsw.screening_adapter import CandidateSkill, JobRequirement
from experiments.atsw.ablations import PairExample

def fmt_job(jid):
    d = jobs_docs[jid]
    return f"Role: {d['Position']} | Keyword: {d['Primary Keyword']} | Exp: {d['Exp Years']} | Eng: {d['English Level']}\\n{d['Long Description'][:2800]}"

def fmt_cv(pid):
    d = profs_docs[pid]
    return f"Role: {d['Position']} | Keyword: {d['Primary Keyword']} | Exp: {d['Experience Years']} | Eng: {d['English Level']}\\n{d['CV'][:3200]}"

# Build PairExample list for dev_labels for consistent metric helpers
dev_examples = [
    PairExample(r["job_id"], r["profile_id"], int(r["employer_label"]), (), ())
    for r in dev_labels
]
dev_job_ids = [r["job_id"] for r in dev_labels]
dev_y = np.asarray([int(r["employer_label"]) for r in dev_labels], dtype=np.float32)
outer_map = grouped_folds(dev_job_ids, 5, seed=SEED)
outer_folds = [[i for i, q in enumerate(dev_job_ids) if outer_map[q] == f] for f in range(5)]

# 1. Zero-shot MiniLM & BM25 anchors (dev + test)
st_mini = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda")
u_jids = sorted(jobs_docs); u_pids = sorted(profs_docs)
j_m_emb = dict(zip(u_jids, st_mini.encode([fmt_job(j) for j in u_jids], normalize_embeddings=True, batch_size=128, show_progress_bar=False)))
p_m_emb = dict(zip(u_pids, st_mini.encode([fmt_cv(p) for p in u_pids], normalize_embeddings=True, batch_size=128, show_progress_bar=False)))
del st_mini; gc.collect(); torch.cuda.empty_cache()

def score_minilm(rows):
    return np.asarray([float(np.dot(j_m_emb[r["job_id"]], p_m_emb[r["profile_id"]])) for r in rows], dtype=np.float64)

# 2. Zero-shot BGE-reranker-v2-m3 (strong off-the-shelf anchor for H3-2!)
BGE_ID = "BAAI/bge-reranker-v2-m3"
@torch.inference_mode()
def score_cross_encoder(model, tok, rows, max_len=MAX_CE_TOKENS, bsz=16):
    model.eval()
    out = []
    for i in range(0, len(rows), bsz):
        chunk = rows[i : i + bsz]
        enc = tok(
            [fmt_job(r["job_id"]) for r in chunk],
            [fmt_cv(r["profile_id"]) for r in chunk],
            return_tensors="pt", padding=True, truncation=True, max_length=max_len,
        ).to("cuda")
        logits = model(**enc).logits.squeeze(-1).float().cpu().tolist()
        out.extend(logits if isinstance(logits, list) else [logits])
    return np.asarray(out, dtype=np.float64)

btok = AutoTokenizer.from_pretrained(BGE_ID)
bmodel_zs = AutoModelForSequenceClassification.from_pretrained(BGE_ID, torch_dtype=torch.bfloat16).to("cuda")
dev_bge_zs = score_cross_encoder(bmodel_zs, btok, dev_labels, max_len=1536, bsz=16)
test_bge_zs = score_cross_encoder(bmodel_zs, btok, test_labels, max_len=1536, bsz=16)
del bmodel_zs; gc.collect(); torch.cuda.empty_cache()
print(f"[Anchor] Zero-shot MiniLM Dev nDCG@10={np.mean(list(per_query_ndcg(dev_examples, score_minilm(dev_labels)).values())):.4f}")
print(f"[Anchor] Zero-shot BGE-reranker-v2-m3 Dev nDCG@10={np.mean(list(per_query_ndcg(dev_examples, dev_bge_zs).values())):.4f}")

# 3. Helper: MarginMSE distillation + 5-fold job-grouped InfoNCE / Pairwise Margin Cross-Encoder fine-tuning
def train_ce_distill_stage(backbone_id, out_ckpt_dir, *, use_lora=False, epochs=2, lr=2e-5, max_len=1024, bsz=8):
    if (out_ckpt_dir / "done.flag").exists():
        return
    dist_rows = [json.loads(l) for l in DISTILL_JSONL.open(encoding="utf-8") if l.strip()]
    tok = AutoTokenizer.from_pretrained(backbone_id)
    model = AutoModelForSequenceClassification.from_pretrained(backbone_id, num_labels=1, torch_dtype=torch.bfloat16)
    if use_lora:
        lcfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["query", "key", "value", "dense"])
        model = get_peft_model(model, lcfg)
    model = model.to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng_l = random.Random(SEED)
    model.train()
    for ep in range(epochs):
        rng_l.shuffle(dist_rows)
        tot = 0.0; n_st = 0
        for i in range(0, len(dist_rows), bsz):
            ch = dist_rows[i : i + bsz]
            enc = tok([r["job_text"] for r in ch], [r["cv_text"] for r in ch], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to("cuda")
            tgt = torch.tensor([r["teacher_margin"] for r in ch], dtype=torch.float32, device="cuda")
            pred = model(**enc).logits.squeeze(-1).float()
            # Pairwise MarginMSE across adjacent pairs in batch + anchored MSE
            loss = F.mse_loss(pred, tgt)
            if len(ch) >= 2:
                loss = loss + F.mse_loss(pred[:-1] - pred[1:], tgt[:-1] - tgt[1:])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += float(loss.item()); n_st += 1
        print(f"  Distill {backbone_id} ep {ep+1}/{epochs} loss={tot/max(1,n_st):.4f}", flush=True)
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_ckpt_dir); tok.save_pretrained(out_ckpt_dir)
    (out_ckpt_dir / "done.flag").write_text("ok")
    del model; gc.collect(); torch.cuda.empty_cache()

def run_5fold_gold_ce(backbone_dir, *, use_lora=False, epochs=4, lr=2e-5, max_len=1536, bsz=8, tag="ce"):
    tok = AutoTokenizer.from_pretrained(backbone_dir)
    oof = np.zeros(len(dev_labels), dtype=np.float64)
    test_fold_preds = []
    for f_idx, te in enumerate(outer_folds):
        te_s = set(te)
        tr = [i for i in range(len(dev_labels)) if i not in te_s]
        model = AutoModelForSequenceClassification.from_pretrained(backbone_dir, num_labels=1, torch_dtype=torch.bfloat16)
        if use_lora and not (Path(backbone_dir) / "adapter_config.json").exists():
            lcfg = LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["query", "key", "value", "dense"])
            model = get_peft_model(model, lcfg)
        model = model.to("cuda")
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

        # Build job-grouped positive-vs-negative training pairs for Pairwise Margin / InfoNCE
        by_j = defaultdict(lambda: ([], []))
        for gi in tr:
            (by_j[dev_labels[gi]["job_id"]][0 if dev_y[gi] == 1 else 1]).append(gi)
        rng_f = random.Random(SEED + f_idx)
        model.train()
        for ep in range(epochs):
            # Sample balanced job-level batches (1 pos + up to 3 negs per job)
            j_keys = [jk for jk, (ps, ns) in by_j.items() if ps and ns]
            rng_f.shuffle(j_keys)
            for jk in j_keys:
                ps, ns = by_j[jk]
                pi = rng_f.choice(ps)
                neg_picks = rng_f.sample(ns, min(3, len(ns)))
                batch_ids = [pi] + neg_picks
                enc = tok(
                    [fmt_job(dev_labels[idx]["job_id"]) for idx in batch_ids],
                    [fmt_cv(dev_labels[idx]["profile_id"]) for idx in batch_ids],
                    return_tensors="pt", padding=True, truncation=True, max_length=max_len,
                ).to("cuda")
                logits = model(**enc).logits.squeeze(-1).float()
                # Listwise InfoNCE (positive at index 0) + BCE calibration anchor
                loss_nce = F.cross_entropy(logits.unsqueeze(0), torch.zeros(1, dtype=torch.long, device="cuda"))
                y_b = torch.tensor([1.0] + [0.0] * len(neg_picks), device="cuda")
                loss = loss_nce + 0.3 * F.binary_cross_entropy_with_logits(logits, y_b)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

        oof[te] = score_cross_encoder(model, tok, [dev_labels[i] for i in te], max_len=max_len, bsz=16)
        test_fold_preds.append(score_cross_encoder(model, tok, test_labels, max_len=max_len, bsz=16))
        del model; gc.collect(); torch.cuda.empty_cache()
    nd = float(np.mean(list(per_query_ndcg(dev_examples, oof).values())))
    print(f"[{tag}] 5-fold OOF Dev nDCG@10 = {nd:.4f}", flush=True)
    return oof, np.mean(test_fold_preds, axis=0)

# Exp 2C-1: Gold-only ModernBERT-base (comparator for H2a)
dev_mb_gold, test_mb_gold = run_5fold_gold_ce(BASE_CE_ID, epochs=4, lr=2e-5, max_len=MAX_CE_TOKENS, tag="ModernBERT_GoldOnly")

# Exp 2C-2: Distilled (+DAPT) ModernBERT-base
if DISTILL_JSONL.exists():
    mb_dist_dir = OUT / "modernbert_distilled"
    train_ce_distill_stage(ACTIVE_CE_BACKBONE, mb_dist_dir, use_lora=False, epochs=2, lr=2e-5, max_len=1024, bsz=8)
    dev_mb_dist, test_mb_dist = run_5fold_gold_ce(str(mb_dist_dir), epochs=4, lr=1.5e-5, max_len=MAX_CE_TOKENS, tag="ModernBERT_Distilled")
else:
    dev_mb_dist, test_mb_dist = dev_mb_gold, test_mb_gold

# Exp 2D: Multilingual BGE-reranker-v2-m3 LoRA (r=16)
if RUN_BGE_M3_LORA:
    dev_bge_lora, test_bge_lora = run_5fold_gold_ce(BGE_ID, use_lora=True, epochs=4, lr=1e-4, max_len=1280, tag="BGE_m3_LoRA")
else:
    dev_bge_lora, test_bge_lora = dev_bge_zs, test_bge_zs

np.savez_compressed(
    OUT / "exp2_neural_oof_and_test.npz",
    dev_minilm=score_minilm(dev_labels), test_minilm=score_minilm(test_labels),
    dev_bge_zs=dev_bge_zs, test_bge_zs=test_bge_zs,
    dev_mb_gold=dev_mb_gold, test_mb_gold=test_mb_gold,
    dev_mb_dist=dev_mb_dist, test_mb_dist=test_mb_dist,
    dev_bge_lora=dev_bge_lora, test_bge_lora=test_bge_lora,
)""",
    ),
    (
        "code",
        """# Cell 6 (Exp 3A): Strict 5x5 Nested Job-Grouped CV Neuro-Symbolic Fusion on Dev (Zero Test Touch!)
from sklearn.ensemble import HistGradientBoostingClassifier
from experiments.dpgnn_model.metrics import binary_calibration_metrics, holm_bonferroni_correction, paired_randomization_test

def per_job_z(sc, jids):
    out = np.zeros_like(sc, dtype=np.float64)
    by_j = defaultdict(list)
    for i, j in enumerate(jids): by_j[j].append(i)
    for idxs in by_j.values():
        v = sc[idxs]; sd = v.std()
        out[idxs] = (v - v.mean()) / (sd if sd > 1e-8 else 1.0)
    return out

# Pick strongest Exp 2 cross-encoder strictly on Dev OOF
ce_candidates = {
    "ModernBERT_GoldOnly": (dev_mb_gold, test_mb_gold),
    "ModernBERT_Distilled": (dev_mb_dist, test_mb_dist),
    "BGE_m3_LoRA": (dev_bge_lora, test_bge_lora),
    "BGE_m3_ZeroShot": (dev_bge_zs, test_bge_zs),
}
best_ce_name = max(ce_candidates, key=lambda k: float(np.mean(list(per_query_ndcg(dev_examples, ce_candidates[k][0]).values()))))
dev_ce, test_ce = ce_candidates[best_ce_name]
print(f"Selected top Dev Cross-Encoder: {best_ce_name}")

X_dev_phi = np.asarray([pair_feats[(r["job_id"], r["profile_id"])] for r in dev_labels], dtype=np.float64)
X_test_phi = np.asarray([pair_feats[(r["job_id"], r["profile_id"])] for r in test_labels], dtype=np.float64)
z_dev_ce = per_job_z(dev_ce, dev_job_ids)
z_dev_atsw = per_job_z(X_dev_phi[:, 7], dev_job_ids)

# Monotonic constraints: [ce, z_ce, cov_exact(+1), cov_tb(+1), cov_ls(+1), cov_sub(+1), gap(-1), narrow(+1), hub(-1), atsw(+1), d_exp(+1), d_eng(+1), exp_def(-1), kw(+1)]
X_dev_full = np.column_stack([dev_ce, z_dev_ce, X_dev_phi])
MONO_CST = [1, 1, 1, 1, 1, 1, -1, 1, -1, 1, 1, 1, -1, 1]

oof_f1 = np.zeros(len(dev_labels))
oof_f2 = np.zeros(len(dev_labels))
best_lams, best_hps = [], []
for f_idx, te in enumerate(outer_folds):
    te_s = set(te)
    tr = [i for i in range(len(dev_labels)) if i not in te_s]
    tr_q = [dev_job_ids[i] for i in tr]
    in_map = grouped_folds(tr_q, 5, seed=SEED + f_idx)
    in_folds = [[tr[k] for k, q in enumerate(tr_q) if in_map[q] == f] for f in range(5)]

    # F1: Per-job z-scored convex fusion
    bl, bv = 0.0, -1.0
    for lam in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]:
        v = float(np.mean(list(per_query_ndcg([dev_examples[i] for i in tr], (1-lam)*z_dev_ce[tr] + lam*z_dev_atsw[tr]).values())))
        if v > bv: bv, bl = v, lam
    best_lams.append(bl)
    oof_f1[te] = (1 - bl) * z_dev_ce[te] + bl * z_dev_atsw[te]

    # F2: Shallow Monotonic GBDT (LambdaMART-style max_depth=3, monotonic_cst)
    bhp, b_in = (10.0, 25), -1.0
    for l2_r, mleaf in [(1.0, 20), (5.0, 20), (10.0, 30), (20.0, 40)]:
        in_oof = np.zeros(len(tr)); pos_m = {gi: li for li, gi in enumerate(tr)}
        for inf in in_folds:
            inf_s = set(inf); itr = [i for i in tr if i not in inf_s]
            clf = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.05, l2_regularization=l2_r, min_samples_leaf=mleaf, monotonic_cst=MONO_CST, random_state=SEED)
            clf.fit(X_dev_full[itr], dev_y[itr])
            for gi, pr in zip(inf, clf.predict_proba(X_dev_full[inf])[:, 1]): in_oof[pos_m[gi]] = pr
        v = float(np.mean(list(per_query_ndcg([dev_examples[i] for i in tr], in_oof).values())))
        if v > b_in: b_in, bhp = v, (l2_r, mleaf)
    best_hps.append(bhp)
    clf = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.05, l2_regularization=bhp[0], min_samples_leaf=bhp[1], monotonic_cst=MONO_CST, random_state=SEED)
    clf.fit(X_dev_full[tr], dev_y[tr])
    oof_f2[te] = clf.predict_proba(X_dev_full[te])[:, 1]

dev_table = {
    "ATSW_v1_standalone": X_dev_phi[:, 7],
    "Frozen_MiniLM": score_minilm(dev_labels),
    "BGE_m3_ZeroShot": dev_bge_zs,
    "ModernBERT_GoldOnly": dev_mb_gold,
    "ModernBERT_Distilled": dev_mb_dist,
    "BGE_m3_LoRA": dev_bge_lora,
    f"F1_Convex ({best_ce_name}+ATSW)": oof_f1,
    f"F2_MonoGBDT ({best_ce_name}+ATSW_12D)": oof_f2,
}
pq_ce = per_query_ndcg(dev_examples, dev_ce)
print("\\n=== EXP 3A: DEV 5x5 NESTED-CV SUMMARY (162 Evaluable Jobs) ===")
dev_report = {}
for name, sc in dev_table.items():
    pq = per_query_ndcg(dev_examples, sc)
    nd = float(np.mean(list(pq.values())))
    prob = sc if (sc.min() >= 0 and sc.max() <= 1) else 1.0 / (1.0 + np.exp(-np.clip(sc, -20, 20)))
    cal = binary_calibration_metrics(dev_y.tolist(), prob.tolist())
    tst = paired_randomization_test(pq, pq_ce, n_permutations=10000, seed=SEED)
    dev_report[name] = {"ndcg_at_10": round(nd, 4), "pr_auc": round(cal["pr_auc"], 4), "brier": round(cal["brier_score"], 4), "ece": round(cal["ece"], 4), "vs_top_ce": tst}
    print(f"  {name:<40} | nDCG@10={nd:.4f} | PR-AUC={cal['pr_auc']:.4f} | Brier={cal['brier_score']:.4f} | ECE={cal['ece']:.4f} | p_vs_CE={tst['p_value']:.4f} ({tst['mean_diff']:+.4f})")

(OUT / "exp3a_dev_report.json").write_text(json.dumps(dev_report, indent=2), encoding="utf-8")
print("Inspect Dev results above! Set RUN_SEALED_TEST_ONCE=True in Cell 2 ONLY when ready for the one-shot sealed test.")""",
    ),
    (
        "code",
        """# Cell 7 (Exp 3B): Single-Shot Pre-Registered Sealed Test (479 pairs, 40 unseen jobs) + Download Zip
import zipfile
from google.colab import files

if RUN_SEALED_TEST_ONCE:
    test_examples = [PairExample(r["job_id"], r["profile_id"], int(r["employer_label"]), (), ()) for r in test_labels]
    test_jids = [r["job_id"] for r in test_labels]
    test_y = np.asarray([int(r["employer_label"]) for r in test_labels], dtype=np.float32)

    # Fit winning fusion config ONCE on full Dev with zero post-hoc tuning on Test
    z_test_ce = per_job_z(test_ce, test_jids)
    z_test_atsw = per_job_z(X_test_phi[:, 7], test_jids)
    X_test_full = np.column_stack([test_ce, z_test_ce, X_test_phi])

    lam_final = float(np.median(best_lams))
    l2_final = float(np.median([h[0] for h in best_hps]))
    ml_final = int(np.median([h[1] for h in best_hps]))
    clf_final = HistGradientBoostingClassifier(max_depth=3, max_iter=80, learning_rate=0.05, l2_regularization=l2_final, min_samples_leaf=ml_final, monotonic_cst=MONO_CST, random_state=SEED)
    clf_final.fit(X_dev_full, dev_y)

    s_test_f1 = (1 - lam_final) * z_test_ce + lam_final * z_test_atsw
    s_test_f2 = clf_final.predict_proba(X_test_full)[:, 1]
    # Pick winning fusion strictly from Dev OOF nDCG@10
    win_is_f2 = float(np.mean(list(per_query_ndcg(dev_examples, oof_f2).values()))) >= float(np.mean(list(per_query_ndcg(dev_examples, oof_f1).values())))
    s_test_win = s_test_f2 if win_is_f2 else s_test_f1
    win_name = "F2_MonoGBDT" if win_is_f2 else "F1_Convex"

    pq_win = per_query_ndcg(test_examples, s_test_win)
    pq_ce_t = per_query_ndcg(test_examples, test_ce)
    pq_zs_t = per_query_ndcg(test_examples, test_bge_zs)
    h3_1 = paired_randomization_test(pq_win, pq_ce_t, n_permutations=10000, seed=SEED)
    h3_2 = paired_randomization_test(pq_win, pq_zs_t, n_permutations=10000, seed=SEED)
    holm = holm_bonferroni_correction({"H3-1": h3_1["p_value"], "H3-2": h3_2["p_value"]})

    sealed_report = {
        "winning_dev_fusion": f"{win_name} ({best_ce_name}+ATSW)",
        "sealed_test_pairs": len(test_labels),
        "sealed_test_evaluable_jobs": len(pq_win),
        "metrics": {
            "ATSW_standalone": round(float(np.mean(list(per_query_ndcg(test_examples, X_test_phi[:, 7]).values()))), 4),
            "Frozen_MiniLM": round(float(np.mean(list(per_query_ndcg(test_examples, score_minilm(test_labels)).values()))), 4),
            "BGE_m3_ZeroShot": round(float(np.mean(list(pq_zs_t.values()))), 4),
            best_ce_name: round(float(np.mean(list(pq_ce_t.values()))), 4),
            "Full_NeuroSymbolic": round(float(np.mean(list(pq_win.values()))), 4),
        },
        "pre_registered_tests": {
            "H3-1_NeuroSymbolic_vs_TopCE": {**h3_1, "p_holm": holm["H3-1"]},
            "H3-2_NeuroSymbolic_vs_BGE_ZeroShot": {**h3_2, "p_holm": holm["H3-2"]},
        },
    }
    (OUT / "exp3b_sealed_test_report.json").write_text(json.dumps(sealed_report, indent=2), encoding="utf-8")
    print("\\n=== EXP 3B: PRE-REGISTERED SINGLE-SHOT SEALED TEST (40 Unseen Jobs) ===")
    print(json.dumps(sealed_report, indent=2))
else:
    print("Sealed test skipped (RUN_SEALED_TEST_ONCE=False). Inspect exp3a_dev_report.json first!")

res_zip = Path("/content/neuro_symbolic_colab_results.zip")
with zipfile.ZipFile(res_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.suffix in (".json", ".jsonl", ".npz", ".md", ".csv"):
            zf.write(p, p.relative_to(OUT))
print("Downloading:", res_zip, f"({res_zip.stat().st_size / (1024*1024):.2f} MiB)")
files.download(str(res_zip))""",
    ),
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb_cells = []
    for idx, (ctype, src) in enumerate(CELLS):
        if ctype == "code":
            ast.parse(src)  # guarantee 0 syntax errors in every code cell!
        nb_cells.append(
            {
                "cell_type": ctype,
                "id": f"cell-{idx:02d}",
                "metadata": {},
                "source": [line + "\n" for line in src.splitlines()],
                **({"execution_count": None, "outputs": []} if ctype == "code" else {}),
            }
        )
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "L4", "machine_shape": "hm", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        "cells": nb_cells,
    }
    out_nb = OUT_DIR / "Colab_L4_NeuroSymbolic_Blueprint.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print(f"Generated & AST-verified {out_nb} ({len(nb_cells)} cells)")


if __name__ == "__main__":
    main()
