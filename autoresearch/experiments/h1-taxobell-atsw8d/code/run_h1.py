"""Run H1a (TaxoBell Held-Out Leaf Placement) and H1b (TaxoBell + 8-D Orthogonal ATSW on Dev)."""

from __future__ import annotations

import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.optimize import minimize
from sentence_transformers import SentenceTransformer

from autoresearch.src.taxobell import (
    TaxoBellConfig,
    bhattacharyya_distance_diag,
    containment_score,
    encode_all_boxes,
    evaluate_heldout_leaf_placement,
    kl_divergence_diag,
    save_taxobell_artifacts,
    train_taxobell,
)
from experiments.atsw.ablations import grouped_folds, load_examples, load_hybrid_taxonomy, per_query_ndcg
from experiments.atsw.contracts import ATSWConfig
from experiments.atsw.djinni_corpus_stats import OOV_TECH_LEXICON
from experiments.atsw.screening_adapter import make_weight_fn, score_candidate_job_max_alignment
from experiments.atsw.substitutability import SubstitutabilityIndex
from experiments.dpgnn_model.metrics import (
    binary_calibration_metrics,
    holm_bonferroni_correction,
    paired_randomization_test,
)

WORKSPACE = Path(__file__).resolve().parents[6]
ESCO_DIR = WORKSPACE / "Project/screening-runtime/assets/esco/v1.2.1"
SUB_DIR = WORKSPACE / "research/2026-12-02/atsw/substitutability_oov"
DEV_BASE = WORKSPACE / "research/2026-12-02/atsw/workbook2_dev_1269"
CACHE_DIR = WORKSPACE / "research/2026-12-02/atsw/taxobell_cache"
RES_DIR = Path(__file__).resolve().parents[1] / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

ENGLISH_ORD = {
    "no_english": 0.0,
    "no english": 0.0,
    "none": 0.0,
    "basic": 1.0,
    "beginner": 1.0,
    "elementary": 1.0,
    "a1": 1.0,
    "a2": 1.5,
    "pre": 2.0,
    "pre-intermediate": 2.0,
    "b1": 2.5,
    "intermediate": 3.0,
    "upper": 4.0,
    "upper-intermediate": 4.0,
    "b2": 4.0,
    "advanced": 5.0,
    "fluent": 5.0,
    "c1": 5.0,
    "c2": 5.5,
    "native": 6.0,
}


def parse_english(val) -> float | None:
    s = str(val or "").strip().lower()
    if not s or s in ("nan", "none", "null"):
        return None
    if s in ENGLISH_ORD:
        return ENGLISH_ORD[s]
    for k, v in ENGLISH_ORD.items():
        if k in s:
            return v
    return None


def parse_exp_years(val) -> float | None:
    if val is None:
        return None
    if isinstance(val, (int, float)) and not math.isnan(float(val)):
        return float(val)
    m = re.search(r"(\d+(?:\.\d+)?)", str(val))
    return float(m.group(1)) if m else None


def load_or_encode_esco_minilm(tax, oov_uris: list[str]) -> tuple[list[str], np.ndarray]:
    uris = sorted(u for u in tax.nodes if u != "esco:virtual_root") + sorted(oov_uris)
    cache_npz = CACHE_DIR / "esco_oov_minilm_embs.npz"
    cache_meta = CACHE_DIR / "esco_oov_minilm_uris.json"
    if cache_npz.exists() and cache_meta.exists():
        cached_uris = json.loads(cache_meta.read_text(encoding="utf-8"))
        if cached_uris == uris:
            return uris, np.load(cache_npz)["embeddings"]

    texts = []
    for u in uris:
        n = tax.nodes.get(u)
        if n:
            lbl = n.get("preferred_label") or n.get("label") or u
            desc = (n.get("description") or "")[:220]
            texts.append(f"{lbl}: {desc}" if desc else lbl)
        else:
            name = u.replace("oov:", "").replace("_", " ")
            texts.append(f"{name}: software engineering technology framework tool")

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=dev)
    embs = st.encode(texts, normalize_embeddings=True, batch_size=256, show_progress_bar=False)
    embs = np.asarray(embs, dtype=np.float32)
    np.savez_compressed(cache_npz, embeddings=embs)
    cache_meta.write_text(json.dumps(uris), encoding="utf-8")
    return uris, embs


def extract_djinni_supervision(tax, sub: SubstitutabilityIndex, uri_to_idx: dict[str, int]):
    """Harvest JD disjunctive positives ('X or Y') and conjunctive hard negatives ('X and Y')."""
    disj_pairs: list[tuple[int, int]] = []
    comp_negs: list[tuple[int, int]] = []

    for (a, b), (n_or, n_and) in sub.pairs.items():
        if a not in uri_to_idx or b not in uri_to_idx:
            continue
        ia, ib = uri_to_idx[a], uri_to_idx[b]
        if n_or >= 3:
            disj_pairs.append((ia, ib))
        elif n_or == 0 and n_and >= 20:
            # Ensure NOT ancestor-descendant in ESCO before using as conjunctive hard negative
            rel = tax.classify_relation(a, b)
            if rel not in ("exact", "child_to_parent", "parent_to_child"):
                d = sub.score_pair(a, b)
                if d["comp_conj"] >= 0.12:
                    comp_negs.append((ia, ib))
    return disj_pairs, comp_negs


def load_djinni_structured_metadata(need_jobs: set[str], need_profs: set[str]):
    jobs_pq = (
        Path.home()
        / ".cache/huggingface/hub/datasets--lang-uk--recruitment-dataset-job-descriptions-english"
        / "snapshots/b56a6054c10f1266a141e37c8df66c79ff2863af/data/train-00000-of-00001.parquet"
    )
    profs_pq = (
        Path.home()
        / ".cache/huggingface/hub/datasets--lang-uk--recruitment-dataset-candidate-profiles-english"
        / "snapshots/86255174c6c378a2b52cd7e81d79002c64d899a6/data/train-00000-of-00001.parquet"
    )
    j_meta, p_meta = {}, {}
    for b in pq.ParquetFile(jobs_pq).iter_batches(
        batch_size=2048, columns=["id", "Position", "Exp Years", "English Level", "Primary Keyword"]
    ):
        for r in b.to_pylist():
            if r["id"] in need_jobs:
                j_meta[r["id"]] = {
                    "position": str(r.get("Position") or ""),
                    "exp": parse_exp_years(r.get("Exp Years")),
                    "eng": parse_english(r.get("English Level")),
                    "kw": str(r.get("Primary Keyword") or ""),
                }
    for b in pq.ParquetFile(profs_pq).iter_batches(
        batch_size=2048,
        columns=["id", "Position", "Experience Years", "English Level", "Primary Keyword"],
    ):
        for r in b.to_pylist():
            if r["id"] in need_profs:
                p_meta[r["id"]] = {
                    "position": str(r.get("Position") or ""),
                    "exp": parse_exp_years(r.get("Experience Years")),
                    "eng": parse_english(r.get("English Level")),
                    "kw": str(r.get("Primary Keyword") or ""),
                }
    return j_meta, p_meta


def main():
    t0 = time.time()
    tax = load_hybrid_taxonomy(str(ESCO_DIR), str(SUB_DIR / "djinni_skill_counts.json"), "0.5")
    sub = SubstitutabilityIndex.load(SUB_DIR)
    oov_uris = sorted(u for u in OOV_TECH_LEXICON if u in sub.lookup)

    uris, text_embs = load_or_encode_esco_minilm(tax, oov_uris)
    uri_to_idx = {u: i for i, u in enumerate(uris)}
    print(f"Encoded {len(uris)} ESCO+OOV nodes in {time.time()-t0:.1f}s", flush=True)

    # Build direct ESCO child -> parent edges (excluding VIRTUAL_ROOT)
    all_parents_by_node: dict[int, set[int]] = {}
    all_edges: list[tuple[int, int]] = []
    candidate_parents_set: set[int] = set()
    for u, parents in tax.parents.items():
        if u not in uri_to_idx:
            continue
        ui = uri_to_idx[u]
        ps = {uri_to_idx[p] for p in parents if p in uri_to_idx}
        if ps:
            all_parents_by_node[ui] = ps
            for pi in ps:
                all_edges.append((ui, pi))
                candidate_parents_set.add(pi)

    # Identify IT / Djinni-observed ESCO leaf skills for H1a 10% held-out leaf placement
    djinni_counts = json.loads((SUB_DIR / "djinni_skill_counts.json").read_text(encoding="utf-8"))
    it_leaves = [
        uri_to_idx[u]
        for u in sorted(djinni_counts)
        if u in uri_to_idx
        and uri_to_idx[u] in all_parents_by_node
        and not tax.children.get(u)
    ]
    rng = random.Random(295)
    rng.shuffle(it_leaves)
    n_hold = max(20, int(0.10 * len(it_leaves)))
    heldout_ids = set(it_leaves[:n_hold])
    heldout_eval = [(u, all_parents_by_node[u]) for u in sorted(heldout_ids)]
    train_edges_h1a = [(c, p) for c, p in all_edges if c not in heldout_ids and p not in heldout_ids]

    disj_pairs, comp_negs = extract_djinni_supervision(tax, sub, uri_to_idx)
    disj_h1a = [(a, b) for a, b in disj_pairs if a not in heldout_ids and b not in heldout_ids]
    comp_h1a = [(a, b) for a, b in comp_negs if a not in heldout_ids and b not in heldout_ids]
    cand_parents = sorted(candidate_parents_set)
    print(
        f"H1a split: {len(it_leaves)} Djinni-IT leaves -> {len(heldout_ids)} held out (10%) | "
        f"train_edges={len(train_edges_h1a)}, disj={len(disj_h1a)}, comp_neg={len(comp_h1a)}, cand_parents={len(cand_parents)}",
        flush=True,
    )

    cfg_tb = TaxoBellConfig(in_dim=text_embs.shape[1], box_dim=64, epochs=80, batch_size=512, seed=295)
    t1 = time.time()
    model_h1a, hist_h1a = train_taxobell(
        text_embs,
        train_edges_h1a,
        disj_pairs=disj_h1a,
        comp_neg_pairs=comp_h1a,
        candidate_parent_ids=cand_parents,
        cfg=cfg_tb,
    )
    mu_h1a, ls_h1a = encode_all_boxes(model_h1a, text_embs)
    h1a_res = evaluate_heldout_leaf_placement(mu_h1a, ls_h1a, text_embs, heldout_eval, cand_parents)
    h1a_res["train_seconds"] = round(time.time() - t1, 2)
    h1a_res["history"] = hist_h1a
    print("\n=== H1a: HELD-OUT 10% ESCO IT LEAF PLACEMENT ===", flush=True)
    print(json.dumps({k: v for k, v in h1a_res.items() if k != "history"}, indent=2), flush=True)

    # Also train ablation WITHOUT conjunctive hard negatives to check H1b falsification!
    model_full, hist_full = train_taxobell(
        text_embs,
        all_edges,
        disj_pairs=disj_pairs,
        comp_neg_pairs=comp_negs,
        candidate_parent_ids=cand_parents,
        cfg=cfg_tb,
    )
    mu_full, ls_full = encode_all_boxes(model_full, text_embs)
    save_taxobell_artifacts(CACHE_DIR / "full_boxes", uris, mu_full, ls_full, cfg_tb, hist_full)

    # Print TaxoBell asymmetry + substitute vs complement geometry diagnostic
    def box_pair(a_name: str, b_name: str):
        ua = tax.resolve_label(a_name)[0] if tax.resolve_label(a_name) else f"oov:{a_name.lower()}"
        ub = tax.resolve_label(b_name)[0] if tax.resolve_label(b_name) else f"oov:{b_name.lower()}"
        if ua not in uri_to_idx or ub not in uri_to_idx:
            return None
        ia, ib = uri_to_idx[ua], uri_to_idx[ub]
        ma, lsa = torch.from_numpy(mu_full[ia]), torch.from_numpy(ls_full[ia])
        mb, lsb = torch.from_numpy(mu_full[ib]), torch.from_numpy(ls_full[ib])
        return {
            "pair": f"{a_name} -> {b_name}",
            "kl_ab": round(float(kl_divergence_diag(ma, lsa, mb, lsb)), 4),
            "kl_ba": round(float(kl_divergence_diag(mb, lsb, ma, lsa)), 4),
            "cont_ab": round(float(containment_score(ma, lsa, mb, lsb, gamma=1.0)), 4),
            "cont_ba": round(float(containment_score(mb, lsb, ma, lsa, gamma=1.0)), 4),
            "bc_sym": round(float(torch.exp(-bhattacharyya_distance_diag(ma, lsa, mb, lsb))), 4),
        }

    diag_pairs = []
    for a, b in [
        ("PostgreSQL", "database management systems"),
        ("PostgreSQL", "MySQL"),
        ("React", "Vue"),
        ("AWS", "GCP"),
        ("Docker", "Python (computer programming)"),
        ("SQL", "tools for software configuration management"),
        ("Python (computer programming)", "Linux"),
    ]:
        r = box_pair(a, b)
        if r:
            diag_pairs.append(r)
    print("\n=== TaxoBell Geometry Sanity Check ===", flush=True)
    for d in diag_pairs:
        print(f"  {d['pair']:<48} | cont A->B={d['cont_ab']:.4f} B->A={d['cont_ba']:.4f} | BC={d['bc_sym']:.4f}")

    # ---------------- H1b: 8-D Orthogonal ATSW + Structured Deltas on 1,258 JobBERT Dev Pairs ----------------
    examples, _ = load_examples(
        DEV_BASE / "workbook2_dev_labels.jsonl",
        DEV_BASE / "workbook2_dev_jobbert_sim60_pairs.jsonl",
    )
    need_jobs = {ex.job_id for ex in examples}
    need_profs = {ex.profile_id for ex in examples}
    j_meta, p_meta = load_djinni_structured_metadata(need_jobs, need_profs)

    # Load frozen MiniLM & BM25/Exact coverage scores for the exact same pairs
    job_order = json.loads(
        (WORKSPACE / "Project/explainability-fairness-audit/outputs/djinni-section-projection-ties-20261130/job_order.json").read_text()
    )
    nodes_meta = json.loads(
        (WORKSPACE / "Project/explainability-fairness-audit/outputs/skill-graph/nodes.json").read_text()
    )
    minilm_mat = np.load(
        WORKSPACE / "Project/explainability-fairness-audit/outputs/djinni-section-projection-ties-20261130/MiniLM-scores.npy"
    )
    cand_ids_mat = nodes_meta["candidate"] if isinstance(nodes_meta["candidate"], list) else list(nodes_meta["candidate"])
    j_mat_idx = {str(j): i for i, j in enumerate(job_order)}
    c_mat_idx = {str(c): i for i, c in enumerate(cand_ids_mat)}

    # Precompute numpy helpers for fast TaxoBell containment lookup
    mu_t = torch.from_numpy(mu_full)
    ls_t = torch.from_numpy(ls_full)
    var_t = torch.exp(2.0 * ls_t)

    def tb_cont(u_c: str, u_r: str) -> float:
        ic, ir = uri_to_idx.get(u_c), uri_to_idx.get(u_r)
        if ic is None or ir is None:
            return 0.0
        kl = 0.5 * (
            (var_t[ic] + (mu_t[ic] - mu_t[ir]).pow(2)) / (var_t[ir] + 1e-8)
            - 1.0
            + 2.0 * (ls_t[ir] - ls_t[ic])
        ).mean().clamp(min=0.0)
        return float(torch.exp(-kl).item())

    atsw_cfg = ATSWConfig(tau_sub=0.15)
    wfn_atsw = make_weight_fn(tax, sub, atsw_cfg)

    # Extract 8-D Orthogonal ATSW features + TaxoBell + MiniLM + metadata deltas
    feat_names = [
        "cov_exact_hard",       # 1. Exact hard-skill coverage (non-transversal, IDF-weighted)
        "cov_taxobell_resid",   # 2. Residual TaxoBell containment over UNMATCHED JD skills
        "cov_atsw_sub_resid",   # 3. Residual ATSW-v1 transfer over UNMATCHED JD skills
        "gap_core_deficit",     # 4. Weighted deficit of high-IDF JD reqs below tau_min (0.25)
        "surplus_narrow",       # 5. Fraction of JD skills satisfied by strictly narrower child skill
        "rho_hub_transversal",  # 6. Transversal-to-hard ratio on CV (buzzword diagnostic)
        "atsw_v1_score",        # 7. Full ATSW-v1 max-alignment score
        "delta_exp",            # 8a. Signed candidate_exp - job_exp (clipped [-5, 5])
        "delta_eng",            # 8b. Signed candidate_eng - job_eng
        "exp_deficit_flag",     # 8c. 1 if candidate_exp + 1 < job_exp else 0
        "kw_match_flag",        # 8d. 1 if Djinni Primary Keyword matches exactly else 0
    ]

    X_feats = []
    minilm_scores = []
    atsw_tb_raw = []
    y = []
    for ex in examples:
        y.append(ex.label)
        minilm_scores.append(float(minilm_mat[j_mat_idx[ex.job_id], c_mat_idx[ex.profile_id]]))

        res_v1 = score_candidate_job_max_alignment(
            ex.candidate_skills, ex.job_requirements, wfn_atsw, config=atsw_cfg
        )
        atsw_sc = float(res_v1["score"] or 0.0)

        ver_cands = [s for s in ex.candidate_skills if s.evidence_verified and s.verbatim_quote.strip()]
        cand_uris = {s.uri for s in ver_cands}
        hard_cands = [s for s in ver_cands if not tax.is_transversal(s.uri)]
        n_trans_cv = sum(1 for s in ver_cands if tax.is_transversal(s.uri))
        rho_hub = n_trans_cv / max(1, len(ver_cands))

        # IDF-weighted orthogonal breakdown over non-transversal JD requirements
        hard_reqs = [r for r in ex.job_requirements if not tax.is_transversal(r.uri)]
        if not hard_reqs:
            hard_reqs = list(ex.job_requirements)
        req_weights = [max(0.2, float(tax.ic_hyb.get(r.uri, 0.7))) for r in hard_reqs]
        w_sum = sum(req_weights) or 1.0

        exact_num = 0.0
        tb_resid_num = 0.0
        atsw_resid_num = 0.0
        gap_core_num = 0.0
        narrow_cnt = 0
        comb_tb_num = 0.0

        for r, rw in zip(hard_reqs, req_weights, strict=True):
            if r.uri in cand_uris:
                exact_num += rw
                comb_tb_num += rw
                continue
            # Unmatched requirement: compute residual ATSW-v1 and residual TaxoBell containment
            best_v1 = 0.0
            best_tb = 0.0
            has_narrow = False
            for s in hard_cands:
                p_v1 = wfn_atsw(s.uri, r.uri, evidence_verified=True, verbatim_quote=s.verbatim_quote)
                if p_v1.w_atsw > best_v1:
                    best_v1 = p_v1.w_atsw
                if p_v1.relation_type == "child_to_parent":
                    has_narrow = True
                # TaxoBell containment gated by non-complement (no transversal)
                tb_c = tb_cont(s.uri, r.uri)
                if tb_c > best_tb:
                    best_tb = tb_c
            atsw_resid_num += rw * best_v1
            tb_resid_num += rw * (best_tb if best_tb >= 0.45 else 0.0)
            comb_tb_num += rw * max(best_v1, 0.5 * (best_tb if best_tb >= 0.55 else 0.0))
            if max(best_v1, 0.5 * best_tb) < 0.25:
                gap_core_num += rw
            if has_narrow:
                narrow_cnt += 1

        atsw_tb_raw.append(comb_tb_num / w_sum)

        jm = j_meta.get(ex.job_id, {})
        pm = p_meta.get(ex.profile_id, {})
        je, pe = jm.get("exp"), pm.get("exp")
        d_exp = float(np.clip(pe - je, -5.0, 5.0)) if (je is not None and pe is not None) else 0.0
        exp_def = 1.0 if (je is not None and pe is not None and pe + 1.0 < je) else 0.0
        jg, pg = jm.get("eng"), pm.get("eng")
        d_eng = float(np.clip(pg - jg, -4.0, 4.0)) if (jg is not None and pg is not None) else 0.0
        jkw, pkw = jm.get("kw", "").lower().strip(), pm.get("kw", "").lower().strip()
        kw_match = 1.0 if (jkw and pkw and jkw == pkw) else 0.0

        X_feats.append([
            exact_num / w_sum,
            tb_resid_num / w_sum,
            atsw_resid_num / w_sum,
            gap_core_num / w_sum,
            narrow_cnt / max(1, len(hard_reqs)),
            rho_hub,
            atsw_sc,
            d_exp,
            d_eng,
            exp_def,
            kw_match,
        ])

    X_feats = np.asarray(X_feats, dtype=np.float64)
    minilm_scores = np.asarray(minilm_scores, dtype=np.float64)
    atsw_tb_raw = np.asarray(atsw_tb_raw, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    q_ids = [ex.job_id for ex in examples]
    fmap = grouped_folds(q_ids, 5, seed=295)
    folds = [[i for i, q in enumerate(q_ids) if fmap[q] == f] for f in range(5)]

    # Save complete dev neuro-symbolic feature matrix for H3-local fusion experiments!
    np.savez_compressed(
        DEV_BASE / "dev_neuro_symbolic_features.npz",
        X_feats=X_feats,
        minilm_scores=minilm_scores,
        atsw_tb_raw=atsw_tb_raw,
        y=y_arr,
        job_ids=np.asarray([ex.job_id for ex in examples]),
        profile_ids=np.asarray([ex.profile_id for ex in examples]),
        feat_names=np.asarray(feat_names),
    )

    def cv_logit(X_in: np.ndarray, l2: float = 5.0) -> np.ndarray:
        oof = np.zeros(len(examples))
        for te in folds:
            te_s = set(te)
            tr = [i for i in range(len(examples)) if i not in te_s]
            mu = X_in[tr].mean(axis=0)
            sd = X_in[tr].std(axis=0) + 1e-8
            Xtr = (X_in[tr] - mu) / sd
            Xte = (X_in[te] - mu) / sd
            ytr = y_arr[tr]

            def obj(w):
                z = np.clip(Xtr @ w[:-1] + w[-1], -20, 20)
                p = 1.0 / (1.0 + np.exp(-z))
                return -np.mean(ytr * np.log(p + 1e-12) + (1 - ytr) * np.log(1 - p + 1e-12)) + 0.5 * l2 * np.sum(w[:-1] ** 2) / len(tr)

            w = minimize(obj, np.zeros(X_in.shape[1] + 1), method="BFGS").x
            oof[te] = 1.0 / (1.0 + np.exp(-np.clip(Xte @ w[:-1] + w[-1], -20, 20)))
        return oof

    skill_only_cols = [0, 1, 2, 3, 4, 5, 6]
    all_sym_cols = list(range(X_feats.shape[1]))

    scores_map = {
        "ATSW_v1_raw": X_feats[:, 6],
        "ATSW_TaxoBell_raw": atsw_tb_raw,
        "ATSW_7D_orth_skills_only": cv_logit(X_feats[:, skill_only_cols], l2=10.0),
        "ATSW_11D_orth_plus_deltas": cv_logit(X_feats[:, all_sym_cols], l2=10.0),
    }

    h1b_summary = {}
    pq_ref = per_query_ndcg(examples, scores_map["ATSW_v1_raw"])
    pvals = {}
    print("\n=== H1b: SYMBOLIC & ORTHOGONAL ATSW (162 Dev Jobs, 5-Fold Job-Grouped CV) ===", flush=True)
    for name, sc in scores_map.items():
        pq = per_query_ndcg(examples, sc)
        cal = binary_calibration_metrics(y_arr.tolist(), np.clip(sc, 0, 1).tolist())
        nd = float(np.mean(list(pq.values())))
        t_res = paired_randomization_test(pq, pq_ref, n_permutations=10000, seed=295) if name != "ATSW_v1_raw" else None
        if t_res:
            pvals[name] = t_res["p_value"]
        h1b_summary[name] = {
            "ndcg_at_10": round(nd, 4),
            "pr_auc": round(cal["pr_auc"], 4),
            "brier": round(cal["brier_score"], 4),
            "ece": round(cal["ece"], 4),
            "vs_atsw_v1": t_res,
        }
        p_str = f"p={t_res['p_value']:.4f} (diff={t_res['mean_diff']:+.4f})" if t_res else "ref"
        print(f"  {name:<28} | nDCG@10={nd:.4f} | PR-AUC={cal['pr_auc']:.4f} | Brier={cal['brier_score']:.4f} | ECE={cal['ece']:.4f} | {p_str}")

    holm = holm_bonferroni_correction(pvals)
    for k, v in holm.items():
        h1b_summary[k]["p_value_holm"] = v

    out = {
        "h1a": h1a_res,
        "geometry_diagnostics": diag_pairs,
        "h1b": h1b_summary,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (RES_DIR / "h1_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved H1 results to {RES_DIR / 'h1_results.json'} ({out['elapsed_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
