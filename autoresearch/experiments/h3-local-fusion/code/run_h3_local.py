"""Run H3-local: F1 (Convex), F2 (Shallow Monotonic GBDT), and F3 (Zero-Init Residual Gate) Fusion."""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments.atsw.ablations import grouped_folds, load_examples, per_query_ndcg
from experiments.dpgnn_model.metrics import (
    binary_calibration_metrics,
    holm_bonferroni_correction,
    paired_randomization_test,
)

WORKSPACE = Path(__file__).resolve().parents[6]
DEV_BASE = WORKSPACE / "research/2026-12-02/atsw/workbook2_dev_1269"
RES_DIR = Path(__file__).resolve().parents[1] / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)


def compute_bm25_scores(examples) -> np.ndarray:
    """Deterministic BM25 over the exact dev job/CV text docs (strictly self-contained, no test)."""
    jobs_p = WORKSPACE / "Project/Masters-Labeling/pairs/docs/jobs.jsonl"
    pool_p = WORKSPACE / "Project/Masters-Labeling/pairs/docs/pool.jsonl"
    need_j = {ex.job_id for ex in examples}
    need_p = {ex.profile_id for ex in examples}

    j_txt, p_txt = {}, {}
    for line in jobs_p.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        jid = str(r.get("id") or r.get("job_id") or "")
        if jid in need_j:
            j_txt[jid] = str(r.get("text") or r.get("Long Description") or "")
    for line in pool_p.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        pid = str(r.get("id") or r.get("cv_id") or "")
        if pid in need_p:
            p_txt[pid] = str(r.get("text") or r.get("CV") or "")

    def tok(s: str) -> list[str]:
        return [w for w in s.lower().split() if len(w) > 1]

    p_tfs = {pid: Counter(tok(t)) for pid, t in p_txt.items()}
    p_lens = {pid: sum(c.values()) for pid, c in p_tfs.items()}
    avgdl = float(np.mean(list(p_lens.values()))) if p_lens else 1.0
    df = Counter()
    for c in p_tfs.values():
        df.update(c.keys())
    n_docs = max(1, len(p_tfs))

    k1, b = 1.5, 0.75
    out = []
    for ex in examples:
        q_toks = set(tok(j_txt.get(ex.job_id, "")))
        tf = p_tfs.get(ex.profile_id, {})
        dl = p_lens.get(ex.profile_id, 0)
        sc = 0.0
        for w in q_toks:
            f = tf.get(w, 0)
            if not f:
                continue
            idf = math.log(1.0 + (n_docs - df[w] + 0.5) / (df[w] + 0.5))
            sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
        out.append(sc)
    return np.asarray(out, dtype=np.float64)


def per_job_zscore(scores: np.ndarray, job_ids: list[str]) -> np.ndarray:
    out = np.zeros_like(scores, dtype=np.float64)
    by_j: dict[str, list[int]] = {}
    for i, j in enumerate(job_ids):
        by_j.setdefault(j, []).append(i)
    for idxs in by_j.values():
        vals = scores[idxs]
        sd = vals.std()
        out[idxs] = (vals - vals.mean()) / (sd if sd > 1e-8 else 1.0)
    return out


class ZeroInitResidualGate(nn.Module):
    """Zero-initialized residual gated fusion: s = s_base + sigmoid(Wg[s_base; phi]) * W2(GELU(W1(phi)))."""

    def __init__(self, phi_dim: int, hidden: int = 16):
        super().__init__()
        self.gate = nn.Linear(1 + phi_dim, 1)
        self.fc1 = nn.Linear(phi_dim, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, base_score: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gate(torch.cat([base_score.unsqueeze(-1), phi], dim=-1))).squeeze(-1)
        delta = self.fc2(F.gelu(self.fc1(phi))).squeeze(-1)
        return base_score + g * delta


def fit_residual_gate(
    base_tr: np.ndarray,
    phi_tr: np.ndarray,
    y_tr: np.ndarray,
    j_tr: list[str],
    base_te: np.ndarray,
    phi_te: np.ndarray,
    *,
    wd: float = 1e-2,
    lr: float = 5e-3,
    epochs: int = 120,
    seed: int = 295,
) -> np.ndarray:
    torch.manual_seed(seed)
    mu = phi_tr.mean(axis=0)
    sd = phi_tr.std(axis=0) + 1e-8
    ptr = torch.from_numpy(((phi_tr - mu) / sd).astype(np.float32))
    pte = torch.from_numpy(((phi_te - mu) / sd).astype(np.float32))
    btr = torch.from_numpy(base_tr.astype(np.float32))
    bte = torch.from_numpy(base_te.astype(np.float32))
    ytr_t = torch.from_numpy(y_tr.astype(np.float32))

    # Build within-job positive vs negative pairs for pairwise ranking loss
    by_j: dict[str, tuple[list[int], list[int]]] = {}
    for i, (jid, lbl) in enumerate(zip(j_tr, y_tr, strict=True)):
        pos, neg = by_j.setdefault(jid, ([], []))
        (pos if lbl == 1 else neg).append(i)
    pos_idx, neg_idx = [], []
    for pos, neg in by_j.values():
        for pi in pos:
            for ni in neg:
                pos_idx.append(pi)
                neg_idx.append(ni)
    pos_t = torch.tensor(pos_idx, dtype=torch.long)
    neg_t = torch.tensor(neg_idx, dtype=torch.long)

    model = ZeroInitResidualGate(phi_tr.shape[1], hidden=16)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        s = model(btr, ptr)
        pair_loss = F.softplus(-(s[pos_t] - s[neg_t])).mean() if len(pos_t) else torch.tensor(0.0)
        bce_loss = F.binary_cross_entropy_with_logits(s, ytr_t)
        loss = pair_loss + 0.3 * bce_loss
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        s_te = model(bte, pte).numpy()
    return s_te


def main():
    t0 = time.time()
    data = np.load(DEV_BASE / "dev_neuro_symbolic_features.npz", allow_pickle=False)
    X_feats = data["X_feats"]
    minilm = data["minilm_scores"]
    atsw_tb_raw = data["atsw_tb_raw"]
    y = data["y"]
    feat_names = [str(x) for x in data["feat_names"].tolist()]

    examples, _ = load_examples(
        DEV_BASE / "workbook2_dev_labels.jsonl",
        DEV_BASE / "workbook2_dev_jobbert_sim60_pairs.jsonl",
    )
    assert len(examples) == len(y)
    job_ids = [ex.job_id for ex in examples]
    bm25 = compute_bm25_scores(examples)

    # Strict 5-fold outer / 5-fold inner job-grouped nested CV
    outer_map = grouped_folds(job_ids, 5, seed=295)
    outer_folds = [[i for i, q in enumerate(job_ids) if outer_map[q] == f] for f in range(5)]

    z_minilm = per_job_zscore(minilm, job_ids)
    z_atsw = per_job_zscore(atsw_tb_raw, job_ids)
    z_bm25 = per_job_zscore(bm25, job_ids)

    # Feature blocks & monotonic constraints (+1 higher is better, -1 deficit/noise)
    # X_feats order:
    # 0:cov_exact_hard (+1), 1:cov_taxobell_resid (+1), 2:cov_atsw_sub_resid (+1),
    # 3:gap_core_deficit (-1), 4:surplus_narrow (+1), 5:rho_hub_transversal (-1),
    # 6:atsw_v1_score (+1), 7:delta_exp (+1), 8:delta_eng (+1),
    # 9:exp_deficit_flag (-1), 10:kw_match_flag (+1)
    mono_skill = [1, 1, 1, -1, 1, -1, 1]
    mono_meta = [1, 1, -1, 1]
    X_skill = X_feats[:, :7]
    X_meta = X_feats[:, 7:]

    oof_scores: dict[str, np.ndarray] = {
        "BM25_alone": bm25,
        "MiniLM_alone": minilm,
        "F1_Convex_MiniLM_ATSW": np.zeros(len(y)),
        "F2_MonoGBDT_MiniLM_plus_Skills7D": np.zeros(len(y)),
        "F2_MonoGBDT_MiniLM_BM25_Meta_noATSW": np.zeros(len(y)),
        "F2_MonoGBDT_Full_NeuroSymbolic": np.zeros(len(y)),
        "F3_ResGate_MiniLM_plus_Skills7D": np.zeros(len(y)),
        "F3_ResGate_Full_NeuroSymbolic": np.zeros(len(y)),
    }

    X_s_only = np.column_stack([minilm, z_minilm, X_skill])
    cst_s_only = [1, 1] + mono_skill

    X_meta_no_atsw = np.column_stack([minilm, z_minilm, bm25, z_bm25, X_meta])
    cst_meta_no_atsw = [1, 1, 1, 1] + mono_meta

    X_full = np.column_stack([minilm, z_minilm, bm25, z_bm25, X_skill, X_meta])
    cst_full = [1, 1, 1, 1] + mono_skill + mono_meta

    lam_grid = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    gbdt_grid = [(1.0, 20), (5.0, 20), (10.0, 30), (20.0, 40)]
    wd_grid = [1e-3, 1e-2, 1e-1]

    def eval_ndcg(idxs: list[int], sc: np.ndarray) -> float:
        sub_ex = [examples[i] for i in idxs]
        pq = per_query_ndcg(sub_ex, sc)
        return float(np.mean(list(pq.values()))) if pq else 0.0

    for fold_idx, te in enumerate(outer_folds):
        te_set = set(te)
        tr = [i for i in range(len(y)) if i not in te_set]
        tr_q = [job_ids[i] for i in tr]
        in_map = grouped_folds(tr_q, 5, seed=295 + fold_idx)
        in_folds = [[tr[k] for k, q in enumerate(tr_q) if in_map[q] == f] for f in range(5)]

        # F1: tune convex lambda strictly on inner folds
        best_lam, best_v = 0.0, -1.0
        for lam in lam_grid:
            sc_tr = (1.0 - lam) * z_minilm[tr] + lam * z_atsw[tr]
            v = eval_ndcg(tr, sc_tr)
            if v > best_v:
                best_v, best_lam = v, lam
        oof_scores["F1_Convex_MiniLM_ATSW"][te] = (1.0 - best_lam) * z_minilm[te] + best_lam * z_atsw[te]

        # F2: tune shallow monotonic GBDT L2/min_samples_leaf strictly on inner folds
        for name, Xm, cst in [
            ("F2_MonoGBDT_MiniLM_plus_Skills7D", X_s_only, cst_s_only),
            ("F2_MonoGBDT_MiniLM_BM25_Meta_noATSW", X_meta_no_atsw, cst_meta_no_atsw),
            ("F2_MonoGBDT_Full_NeuroSymbolic", X_full, cst_full),
        ]:
            best_hp, best_in = gbdt_grid[0], -1.0
            for l2_reg, min_leaf in gbdt_grid:
                in_oof = np.zeros(len(tr))
                tr_pos = {gi: li for li, gi in enumerate(tr)}
                for inf in in_folds:
                    inf_s = set(inf)
                    itr = [i for i in tr if i not in inf_s]
                    clf = HistGradientBoostingClassifier(
                        max_depth=3,
                        max_iter=80,
                        learning_rate=0.05,
                        l2_regularization=l2_reg,
                        min_samples_leaf=min_leaf,
                        monotonic_cst=cst,
                        random_state=295,
                    )
                    clf.fit(Xm[itr], y[itr])
                    probs = clf.predict_proba(Xm[inf])[:, 1]
                    for gi, pr in zip(inf, probs, strict=True):
                        in_oof[tr_pos[gi]] = pr
                v = eval_ndcg(tr, in_oof)
                if v > best_in:
                    best_in, best_hp = v, (l2_reg, min_leaf)
            clf = HistGradientBoostingClassifier(
                max_depth=3,
                max_iter=80,
                learning_rate=0.05,
                l2_regularization=best_hp[0],
                min_samples_leaf=best_hp[1],
                monotonic_cst=cst,
                random_state=295,
            )
            clf.fit(Xm[tr], y[tr])
            oof_scores[name][te] = clf.predict_proba(Xm[te])[:, 1]

        # F3: Zero-Initialized Residual Gate (base = per-job z-scored MiniLM)
        for name, phi_mat in [
            ("F3_ResGate_MiniLM_plus_Skills7D", X_skill),
            ("F3_ResGate_Full_NeuroSymbolic", np.column_stack([z_bm25, X_skill, X_meta])),
        ]:
            best_wd, best_in = wd_grid[0], -1.0
            for wd in wd_grid:
                in_oof = np.zeros(len(tr))
                tr_pos = {gi: li for li, gi in enumerate(tr)}
                for inf in in_folds:
                    inf_s = set(inf)
                    itr = [i for i in tr if i not in inf_s]
                    preds = fit_residual_gate(
                        z_minilm[itr], phi_mat[itr], y[itr], [job_ids[i] for i in itr],
                        z_minilm[inf], phi_mat[inf], wd=wd, seed=295,
                    )
                    for gi, pr in zip(inf, preds, strict=True):
                        in_oof[tr_pos[gi]] = pr
                v = eval_ndcg(tr, in_oof)
                if v > best_in:
                    best_in, best_wd = v, wd
            oof_scores[name][te] = fit_residual_gate(
                z_minilm[tr], phi_mat[tr], y[tr], [job_ids[i] for i in tr],
                z_minilm[te], phi_mat[te], wd=best_wd, seed=295,
            )

    pq_minilm = per_query_ndcg(examples, oof_scores["MiniLM_alone"])
    pvals = {}
    summary = {}
    print("\n=== H3-LOCAL: 5x5 NESTED JOB-GROUPED CV NEURO-SYMBOLIC FUSION (162 Dev Jobs) ===")
    print(f"{'Method':<38} | {'nDCG@10':>7} | {'Delta':>7} | {'PR-AUC':>6} | {'Brier':>6} | {'ECE':>6} | {'p_rand':>7} | {'p_holm':>7}")
    print("-" * 106)
    temp_rows = {}
    for name, sc in oof_scores.items():
        pq = per_query_ndcg(examples, sc)
        nd = float(np.mean(list(pq.values())))
        # Convert arbitrary logits/z-scores to [0,1] via sigmoid ONLY if outside [0,1] for Brier/ECE
        prob_sc = sc if (sc.min() >= 0.0 and sc.max() <= 1.0) else (1.0 / (1.0 + np.exp(-np.clip(sc, -20, 20))))
        cal = binary_calibration_metrics(y.tolist(), prob_sc.tolist())
        t_res = paired_randomization_test(pq, pq_minilm, n_permutations=10000, seed=295) if name != "MiniLM_alone" else None
        if t_res and name != "BM25_alone":
            pvals[name] = t_res["p_value"]
        temp_rows[name] = (nd, cal, t_res)

    holm = holm_bonferroni_correction(pvals)
    for name, (nd, cal, t_res) in temp_rows.items():
        ph = holm.get(name)
        diff = t_res["mean_diff"] if t_res else 0.0
        pr_s = f"{t_res['p_value']:.4f}" if t_res else "  ref  "
        ph_s = f"{ph:.4f}" if ph is not None else "  ---  "
        print(f"{name:<38} | {nd:7.4f} | {diff:+7.4f} | {cal['pr_auc']:6.4f} | {cal['brier_score']:6.4f} | {cal['ece']:6.4f} | {pr_s:>7} | {ph_s:>7}")
        summary[name] = {
            "ndcg_at_10": round(nd, 4),
            "delta_vs_minilm": round(diff, 4),
            "pr_auc": round(cal["pr_auc"], 4),
            "brier": round(cal["brier_score"], 4),
            "ece": round(cal["ece"], 4),
            "p_value_vs_minilm": t_res["p_value"] if t_res else None,
            "p_value_holm": ph,
        }

    # Direct isolation check: Full NeuroSymbolic vs Meta-only (no ATSW)
    pq_full = per_query_ndcg(examples, oof_scores["F2_MonoGBDT_Full_NeuroSymbolic"])
    pq_no_atsw = per_query_ndcg(examples, oof_scores["F2_MonoGBDT_MiniLM_BM25_Meta_noATSW"])
    iso_test = paired_randomization_test(pq_full, pq_no_atsw, n_permutations=10000, seed=295)
    print("\nDirect ATSW isolation (Full NeuroSymbolic vs MiniLM+BM25+Meta without ATSW):", iso_test)

    out = {
        "results": summary,
        "atsw_isolation_test": iso_test,
        "feat_names": feat_names,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (RES_DIR / "h3_local_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved H3-local results to {RES_DIR / 'h3_local_results.json'} ({out['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
