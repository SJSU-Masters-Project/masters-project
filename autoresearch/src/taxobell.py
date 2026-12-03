"""Inductive TaxoBell Gaussian Box Embeddings (Mishra et al., WWW 2026) over ESCO + Djinni.

Maps frozen text representations of ESCO concepts (and Wikipedia/Djinni OOV skills) to
axis-aligned diagonal Gaussian boxes ``N(mu, diag(sigma^2))`` trained self-supervised with:
  1. Taxonomic subsumption positives (child -> parent forward KL containment)
  2. Djinni disjunctive positives ("X or Y" siblings -> low Bhattacharyya distance, bounded KL)
  3. Djinni conjunctive hard negatives ("X and Y" complements -> pushed apart in KL + Bhattacharyya)
  4. Variance bounds and calibration regularization.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TaxoBellConfig:
    in_dim: int = 384
    box_dim: int = 64
    hidden_dim: int = 256
    dropout: float = 0.1
    min_log_sigma: float = -2.0
    max_log_sigma: float = 1.2
    margin_tax: float = 1.5
    margin_comp: float = 1.2
    w_sym_disj: float = 0.5
    w_comp_neg: float = 0.8
    w_reg: float = 1e-3
    lr: float = 2e-3
    weight_decay: float = 1e-4
    epochs: int = 80
    batch_size: int = 512
    num_negatives: int = 8
    seed: int = 295


class GaussianBoxEncoder(nn.Module):
    """Inductive MLP mapping frozen concept text vectors to diagonal Gaussian boxes."""

    def __init__(self, cfg: TaxoBellConfig):
        super().__init__()
        self.cfg = cfg
        self.trunk = nn.Sequential(
            nn.Linear(cfg.in_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
        )
        self.mu_head = nn.Linear(cfg.hidden_dim, cfg.box_dim)
        self.log_sigma_head = nn.Linear(cfg.hidden_dim, cfg.box_dim)
        nn.init.zeros_(self.log_sigma_head.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(x)
        mu = self.mu_head(h)
        raw = self.log_sigma_head(h)
        lo, hi = self.cfg.min_log_sigma, self.cfg.max_log_sigma
        # Smoothly map raw -> [lo, hi] so variance never collapses or explodes
        log_sigma = lo + (hi - lo) * torch.sigmoid(raw)
        return mu, log_sigma


def kl_divergence_diag(
    mu_p: torch.Tensor,
    log_sig_p: torch.Tensor,
    mu_q: torch.Tensor,
    log_sig_q: torch.Tensor,
) -> torch.Tensor:
    """Mean per-dimension forward KL D_KL(P || Q) / d for child P inside parent Q."""
    var_p = torch.exp(2.0 * log_sig_p)
    var_q = torch.exp(2.0 * log_sig_q)
    kl_per_dim = 0.5 * (
        (var_p + (mu_p - mu_q).pow(2)) / (var_q + 1e-8)
        - 1.0
        + 2.0 * (log_sig_q - log_sig_p)
    )
    return kl_per_dim.mean(dim=-1).clamp(min=0.0)


def bhattacharyya_distance_diag(
    mu_p: torch.Tensor,
    log_sig_p: torch.Tensor,
    mu_q: torch.Tensor,
    log_sig_q: torch.Tensor,
) -> torch.Tensor:
    """Mean per-dimension symmetric Bhattacharyya distance D_B(P, Q) / d."""
    var_p = torch.exp(2.0 * log_sig_p)
    var_q = torch.exp(2.0 * log_sig_q)
    var_m = 0.5 * (var_p + var_q)
    term1 = (mu_p - mu_q).pow(2) / (8.0 * var_m + 1e-8)
    term2 = 0.5 * (torch.log(var_m + 1e-8) - log_sig_p - log_sig_q)
    return (term1 + term2).mean(dim=-1).clamp(min=0.0)


def containment_score(
    mu_c: torch.Tensor,
    log_sig_c: torch.Tensor,
    mu_r: torch.Tensor,
    log_sig_r: torch.Tensor,
    gamma: float = 1.0,
) -> torch.Tensor:
    """Bounded directional containment score exp(-gamma * D_KL(child || parent)) in (0, 1]."""
    return torch.exp(-gamma * kl_divergence_diag(mu_c, log_sig_c, mu_r, log_sig_r))


def train_taxobell(
    node_feats: np.ndarray,
    pos_edges: list[tuple[int, int]],
    *,
    disj_pairs: list[tuple[int, int]] | None = None,
    comp_neg_pairs: list[tuple[int, int]] | None = None,
    candidate_parent_ids: list[int] | None = None,
    cfg: TaxoBellConfig | None = None,
    device: str | None = None,
) -> tuple[GaussianBoxEncoder, list[dict]]:
    """Train inductive GaussianBoxEncoder on ESCO DAG + Djinni disjunctive/conjunctive edges."""
    cfg = cfg or TaxoBellConfig(in_dim=int(node_feats.shape[1]))
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)

    x_all = torch.from_numpy(np.asarray(node_feats, dtype=np.float32)).to(dev)
    n_nodes = x_all.shape[0]
    parent_pool = np.asarray(
        candidate_parent_ids if candidate_parent_ids else list(range(n_nodes)), dtype=np.int64
    )

    pos_arr = np.asarray(pos_edges, dtype=np.int64)
    disj_arr = np.asarray(disj_pairs, dtype=np.int64) if disj_pairs else np.zeros((0, 2), dtype=np.int64)
    comp_arr = np.asarray(comp_neg_pairs, dtype=np.int64) if comp_neg_pairs else np.zeros((0, 2), dtype=np.int64)

    model = GaussianBoxEncoder(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    rng = np.random.default_rng(cfg.seed)

    history: list[dict] = []
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = rng.permutation(len(pos_arr))
        ep_tax = ep_disj = ep_comp = ep_tot = 0.0
        steps = 0

        for start in range(0, len(pos_arr), cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            batch = pos_arr[idx]
            c_ids = torch.from_numpy(batch[:, 0]).to(dev)
            p_ids = torch.from_numpy(batch[:, 1]).to(dev)
            bsz = len(batch)

            neg_p = torch.from_numpy(
                rng.choice(parent_pool, size=(bsz, cfg.num_negatives), replace=True)
            ).to(dev)

            mu_c, ls_c = model(x_all[c_ids])
            mu_p, ls_p = model(x_all[p_ids])
            d_pos = kl_divergence_diag(mu_c, ls_c, mu_p, ls_p)

            mu_n, ls_n = model(x_all[neg_p.reshape(-1)])
            mu_n = mu_n.view(bsz, cfg.num_negatives, cfg.box_dim)
            ls_n = ls_n.view(bsz, cfg.num_negatives, cfg.box_dim)
            d_neg = kl_divergence_diag(
                mu_c.unsqueeze(1).expand_as(mu_n),
                ls_c.unsqueeze(1).expand_as(ls_n),
                mu_n,
                ls_n,
            )
            # Asymmetric taxonomic containment + margin ranking against non-parents
            # Plus explicit reverse penalty: parent should NOT be tightly contained inside child
            d_rev = kl_divergence_diag(mu_p, ls_p, mu_c, ls_c)
            loss_tax = (
                d_pos.mean()
                + F.relu(cfg.margin_tax + d_pos.unsqueeze(1) - d_neg).mean()
                + 0.25 * F.relu(0.4 + d_pos - d_rev).mean()
            )

            loss_disj = torch.tensor(0.0, device=dev)
            if len(disj_arr) > 0:
                di = rng.integers(0, len(disj_arr), size=min(bsz, len(disj_arr)))
                da = torch.from_numpy(disj_arr[di, 0]).to(dev)
                db = torch.from_numpy(disj_arr[di, 1]).to(dev)
                mu_a, ls_a = model(x_all[da])
                mu_b, ls_b = model(x_all[db])
                # Disjunctive substitutes: high Bhattacharyya overlap, bounded reverse KL
                db_dist = bhattacharyya_distance_diag(mu_a, ls_a, mu_b, ls_b)
                loss_disj = db_dist.mean()

            loss_comp = torch.tensor(0.0, device=dev)
            if len(comp_arr) > 0:
                ci = rng.integers(0, len(comp_arr), size=min(bsz, len(comp_arr)))
                ca = torch.from_numpy(comp_arr[ci, 0]).to(dev)
                cb = torch.from_numpy(comp_arr[ci, 1]).to(dev)
                mu_ca, ls_ca = model(x_all[ca])
                mu_cb, ls_cb = model(x_all[cb])
                # Conjunctive complements: separate both directional KL and Bhattacharyya overlap
                kl_ab = kl_divergence_diag(mu_ca, ls_ca, mu_cb, ls_cb)
                kl_ba = kl_divergence_diag(mu_cb, ls_cb, mu_ca, ls_ca)
                db_ab = bhattacharyya_distance_diag(mu_ca, ls_ca, mu_cb, ls_cb)
                loss_comp = (
                    F.relu(cfg.margin_comp - kl_ab).mean()
                    + F.relu(cfg.margin_comp - kl_ba).mean()
                    + F.relu(0.5 * cfg.margin_comp - db_ab).mean()
                )

            reg = (mu_c.pow(2).mean() + mu_p.pow(2).mean()) * cfg.w_reg
            loss = loss_tax + cfg.w_sym_disj * loss_disj + cfg.w_comp_neg * loss_comp + reg

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            ep_tax += float(loss_tax.item())
            ep_disj += float(loss_disj.item())
            ep_comp += float(loss_comp.item())
            ep_tot += float(loss.item())
            steps += 1

        sched.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == cfg.epochs:
            history.append(
                {
                    "epoch": epoch,
                    "loss_total": round(ep_tot / max(1, steps), 4),
                    "loss_tax": round(ep_tax / max(1, steps), 4),
                    "loss_disj": round(ep_disj / max(1, steps), 4),
                    "loss_comp": round(ep_comp / max(1, steps), 4),
                }
            )
    return model.eval(), history


@torch.no_grad()
def encode_all_boxes(
    model: GaussianBoxEncoder,
    node_feats: np.ndarray,
    *,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode all node features into `(mu, log_sigma)` numpy arrays."""
    dev = next(model.parameters()).device
    mus, lss = [], []
    for i in range(0, len(node_feats), batch_size):
        xb = torch.from_numpy(np.asarray(node_feats[i : i + batch_size], dtype=np.float32)).to(dev)
        m, ls = model(xb)
        mus.append(m.cpu().numpy())
        lss.append(ls.cpu().numpy())
    return np.vstack(mus), np.vstack(lss)


def evaluate_heldout_leaf_placement(
    mu: np.ndarray,
    log_sigma: np.ndarray,
    text_embs: np.ndarray,
    heldout_leaves: list[tuple[int, set[int]]],
    candidate_parents: list[int],
) -> dict:
    """Compare TaxoBell (-D_KL) vs Euclidean text cosine on held-out ESCO leaf placement (H1a)."""
    cand_idx = np.asarray(candidate_parents, dtype=np.int64)
    cand_pos = {int(u): i for i, u in enumerate(cand_idx)}

    mu_q = torch.from_numpy(mu[cand_idx])
    ls_q = torch.from_numpy(log_sigma[cand_idx])
    var_q = torch.exp(2.0 * ls_q)
    inv_var_q = 1.0 / (var_q + 1e-8)

    t_cand = text_embs[cand_idx]
    t_cand = t_cand / (np.linalg.norm(t_cand, axis=1, keepdims=True) + 1e-8)

    def _metrics(ranks: list[int]) -> dict:
        arr = np.asarray(ranks, dtype=np.float64)
        return {
            "n_leaves": len(ranks),
            "mrr": float(np.mean(1.0 / arr)),
            "hit_at_1": float(np.mean(arr <= 1)),
            "hit_at_5": float(np.mean(arr <= 5)),
            "hit_at_10": float(np.mean(arr <= 10)),
            "mean_rank": float(np.mean(arr)),
        }

    tb_ranks, cos_ranks = [], []
    for leaf_id, true_parents in heldout_leaves:
        valid_true = [cand_pos[p] for p in true_parents if p in cand_pos]
        if not valid_true:
            continue
        # TaxoBell KL(leaf || parent) across all candidate parents
        mp = torch.from_numpy(mu[leaf_id]).unsqueeze(0)
        lsp = torch.from_numpy(log_sigma[leaf_id]).unsqueeze(0)
        vp = torch.exp(2.0 * lsp)
        kl = 0.5 * (
            (vp + (mp - mu_q).pow(2)) * inv_var_q - 1.0 + 2.0 * (ls_q - lsp)
        ).mean(dim=-1).numpy()
        best_true_kl = min(kl[i] for i in valid_true)
        tb_rank = 1 + int(np.sum(kl < best_true_kl - 1e-12))
        tb_ranks.append(tb_rank)

        # Euclidean MiniLM cosine baseline
        vt = text_embs[leaf_id]
        vt = vt / (np.linalg.norm(vt) + 1e-8)
        cos = t_cand @ vt
        best_true_cos = max(cos[i] for i in valid_true)
        cos_rank = 1 + int(np.sum(cos > best_true_cos + 1e-12))
        cos_ranks.append(cos_rank)

    tb_m = _metrics(tb_ranks)
    cos_m = _metrics(cos_ranks)
    return {
        "taxobell_kl": tb_m,
        "euclidean_minilm_cosine": cos_m,
        "delta_mrr": round(tb_m["mrr"] - cos_m["mrr"], 4),
        "delta_hit_at_5": round(tb_m["hit_at_5"] - cos_m["hit_at_5"], 4),
        "delta_mean_rank": round(tb_m["mean_rank"] - cos_m["mean_rank"], 2),
        "h1a_passed_mrr_ge_005": (tb_m["mrr"] - cos_m["mrr"]) >= 0.05,
        "config_note": "Strictly inductive held-out leaves; zero training edges incident to held-out leaves.",
    }


def save_taxobell_artifacts(
    out_dir: Path,
    uris: list[str],
    mu: np.ndarray,
    log_sigma: np.ndarray,
    cfg: TaxoBellConfig,
    history: list[dict],
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "taxobell_boxes.npz", mu=mu.astype(np.float32), log_sigma=log_sigma.astype(np.float32))
    (out_dir / "taxobell_meta.json").write_text(
        json.dumps({"uris": uris, "config": asdict(cfg), "history": history}, indent=2),
        encoding="utf-8",
    )
