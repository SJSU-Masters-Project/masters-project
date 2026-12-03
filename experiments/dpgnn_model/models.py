"""DPGNN model (Yang et al., RecSys 2022, §3.2-3.3) and Two-Head Text-Only Comparator.

Cold-start policy (explicitly documented):
- Train-seen entities have learned active and passive preference embeddings `e_n` fused with
  projected frozen document features `W_role * t_n`, propagated through L LightGCN-style hybrid
  preference layers (Eqs. 1-3).
- Unseen (cold-start) entities are NOT in the training lookup table and have zero training
  interaction edges. Their preference slot is initialized deterministically (`zero` or
  `train_mean`, default `zero`), their text representation is projected via the same learned
  role projections `W_role * t_n` (with optional same-entity active/passive mixing matching
  the graph normalization), and they are scored via the exact same directional dot products:
      r_{i->k} = c_i^a . j_k^p   (candidate-to-job)
      s_{k->i} = j_k^a . c_i^p   (employer-to-candidate)
      y_{i,k}  = 0.5 * r_{i->k} + 0.5 * s_{k->i}  (equal-weight mutual score, Eq. 5)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

from experiments.dpgnn_model.graph import DualPerspectiveGraph


@dataclass
class DPGNNConfig:
    """Hyperparameters and ablation switches for DPGNN and its text comparator."""

    text_dim: int = 384
    text_proj_dim: int = 64
    pref_dim: int = 64
    num_layers: int = 2
    omega: float = 0.5  # weight on confirmed one-sided edges (paper Eq. 2)
    same_entity_weight: float = 1.0  # weight on same-entity active<->passive edges
    dropout: float = 0.1
    tau: float = 0.2  # InfoNCE temperature (paper Eq. 8)
    lambda_ssl: float = 0.1  # contrastive loss weight (paper Eq. 10)
    cold_start_pref_init: str = "zero"  # "zero" or "train_mean"
    # Ablations
    disable_propagation: bool = False
    merge_active_passive: bool = False
    use_ssl: bool = True
    # Objective variant:
    # - "paper_quadruple_ssl": exact Yang et al. Eq. (7) + lambda * Eq. (9)
    # - "directional_bpr_v1": separately named sparse directional pairwise BPR (+ optional ssl)
    # - "hybrid_quadruple_directional_ssl": paper quadruple + directional_bpr_v1 + ssl
    objective_variant: str = "hybrid_quadruple_directional_ssl"
    directional_loss_weight: float = 1.0
    # Optional structural pair features (e.g. the 5-D ATSW vector). 0 = disabled: the model,
    # its parameters and its serialized config are exactly those without this option.
    pair_feature_dim: int = 0
    pair_feature_l2: float = 1e-2  # strength of ``pair_feature_l2_penalty``

    def to_dict(self) -> dict:
        out = asdict(self)
        if not self.pair_feature_dim:  # keep config hashes of existing runs identical
            del out["pair_feature_dim"], out["pair_feature_l2"]
        return out


class _PairFeatureHeads:
    """Optional L2-regularized linear directional heads over structural pair features.

    Heads have no bias and start at zero, so an untrained head leaves every score unchanged.
    They add ``w_cand . f`` to candidate->job and ``w_emp . f`` to employer->candidate scores.
    The caller adds ``pair_feature_l2_penalty()`` to its training loss.
    """

    def _init_pair_heads(self) -> None:
        dim = self.config.pair_feature_dim
        if dim < 0:
            raise ValueError("pair_feature_dim must be >= 0")
        if dim:
            self.cand_pair_head = nn.Linear(dim, 1, bias=False)
            self.emp_pair_head = nn.Linear(dim, 1, bias=False)
            nn.init.zeros_(self.cand_pair_head.weight)
            nn.init.zeros_(self.emp_pair_head.weight)

    def pair_feature_l2_penalty(self) -> torch.Tensor:
        if not self.config.pair_feature_dim:
            return torch.zeros(())
        squared = self.cand_pair_head.weight.pow(2).sum() + self.emp_pair_head.weight.pow(2).sum()
        return self.config.pair_feature_l2 * squared

    def score_pairs(
        self,
        c_active: torch.Tensor,
        c_passive: torch.Tensor,
        j_active: torch.Tensor,
        j_passive: torch.Tensor,
        pair_features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Row-aligned (candidate->job, employer->candidate, mutual) scores.

        ``pair_features`` has shape ``(n_pairs, pair_feature_dim)``. ``None`` scores without
        structural features. Features passed to a model built with ``pair_feature_dim=0``, a
        wrong shape or non-finite values raise instead of being silently ignored.
        """
        cand = DPGNNModel.score_candidate_to_job(c_active, j_passive)
        emp = DPGNNModel.score_employer_to_candidate(j_active, c_passive)
        if pair_features is not None:
            dim = self.config.pair_feature_dim
            if not dim:
                raise ValueError("this model was built with pair_feature_dim=0")
            if pair_features.shape != (cand.shape[0], dim):
                raise ValueError(
                    f"pair_features must have shape ({cand.shape[0]}, {dim}), "
                    f"got {tuple(pair_features.shape)}"
                )
            if not torch.isfinite(pair_features).all():
                raise ValueError("pair_features must be finite")
            feats = pair_features.to(device=cand.device, dtype=cand.dtype)
            cand = cand + self.cand_pair_head(feats).squeeze(-1)
            emp = emp + self.emp_pair_head(feats).squeeze(-1)
        return cand, emp, DPGNNModel.score_mutual(cand, emp)


class DPGNNModel(_PairFeatureHeads, nn.Module):
    """Dual-Perspective Graph Neural Network with explicit directional scoring and cold-start."""

    def __init__(
        self,
        num_train_candidates: int,
        num_train_jobs: int,
        config: DPGNNConfig,
    ):
        super().__init__()
        self.num_train_candidates = num_train_candidates
        self.num_train_jobs = num_train_jobs
        self.config = config

        d_e = config.pref_dim
        d_t = config.text_proj_dim
        d_o = config.text_dim

        # Learned preference embeddings for train-seen entities (active & passive)
        self.cand_active_pref = nn.Embedding(max(1, num_train_candidates), d_e)
        self.cand_passive_pref = nn.Embedding(max(1, num_train_candidates), d_e)
        self.job_active_pref = nn.Embedding(max(1, num_train_jobs), d_e)
        self.job_passive_pref = nn.Embedding(max(1, num_train_jobs), d_e)

        # Shared frozen-text projection + role-specific projections so unseen cold-start
        # entities retain directional asymmetry (disabled when merge_active_passive=True).
        self.shared_text_proj = nn.Linear(d_o, d_t, bias=False)
        self.cand_active_text_delta = nn.Linear(d_o, d_t, bias=False)
        self.cand_passive_text_delta = nn.Linear(d_o, d_t, bias=False)
        self.job_active_text_delta = nn.Linear(d_o, d_t, bias=False)
        self.job_passive_text_delta = nn.Linear(d_o, d_t, bias=False)

        self.dropout = nn.Dropout(config.dropout)
        self._reset_parameters()
        self._init_pair_heads()  # after the base initialization, which it therefore cannot alter

    def _reset_parameters(self) -> None:
        for emb in (
            self.cand_active_pref,
            self.cand_passive_pref,
            self.job_active_pref,
            self.job_passive_pref,
        ):
            nn.init.normal_(emb.weight, mean=0.0, std=0.05)
        nn.init.xavier_uniform_(self.shared_text_proj.weight)
        for delta in (
            self.cand_active_text_delta,
            self.cand_passive_text_delta,
            self.job_active_text_delta,
            self.job_passive_text_delta,
        ):
            nn.init.normal_(delta.weight, mean=0.0, std=0.02)

    def _project_text(self, text_feats: torch.Tensor, role: str) -> torch.Tensor:
        base = self.shared_text_proj(text_feats)
        if self.config.merge_active_passive:
            return base
        if role == "cand_active":
            return base + self.cand_active_text_delta(text_feats)
        if role == "cand_passive":
            return base + self.cand_passive_text_delta(text_feats)
        if role == "job_active":
            return base + self.job_active_text_delta(text_feats)
        if role == "job_passive":
            return base + self.job_passive_text_delta(text_feats)
        raise ValueError(f"Unknown role: {role!r}")

    def _initial_train_nodes(
        self,
        cand_text: torch.Tensor,
        job_text: torch.Tensor,
    ) -> torch.Tensor:
        """Build z^(0) = [e_n ; W_role * t_n] for all 2*n_c + 2*n_j training nodes (Eq. 1)."""
        n_c = cand_text.shape[0]
        n_j = job_text.shape[0]
        c_idx = torch.arange(n_c, device=cand_text.device)
        j_idx = torch.arange(n_j, device=job_text.device)

        ca_e = self.cand_active_pref(c_idx)
        ja_e = self.job_active_pref(j_idx)
        if self.config.merge_active_passive:
            cp_e = ca_e
            jp_e = ja_e
        else:
            cp_e = self.cand_passive_pref(c_idx)
            jp_e = self.job_passive_pref(j_idx)

        ca_t = self._project_text(cand_text, "cand_active")
        cp_t = self._project_text(cand_text, "cand_passive")
        ja_t = self._project_text(job_text, "job_active")
        jp_t = self._project_text(job_text, "job_passive")

        ca = torch.cat([ca_e, ca_t], dim=-1)
        cp = torch.cat([cp_e, cp_t], dim=-1)
        ja = torch.cat([ja_e, ja_t], dim=-1)
        jp = torch.cat([jp_e, jp_t], dim=-1)
        return torch.cat([ca, cp, ja, jp], dim=0)

    def propagate(
        self,
        graph: DualPerspectiveGraph,
        cand_text: torch.Tensor,
        job_text: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute final active/passive embeddings for training graph entities (Eqs. 2-3)."""
        z0 = self._initial_train_nodes(cand_text, job_text)
        n_c = graph.num_candidates
        n_j = graph.num_jobs

        if self.config.disable_propagation or self.config.num_layers == 0:
            z_final = z0
        else:
            device = z0.device
            a_mut = graph.norm_mutual.to(device)
            a_one = graph.norm_onesided.to(device)
            a_same = graph.norm_same_entity.to(device)

            layers = [z0]
            z_prev = z0
            for _ in range(self.config.num_layers):
                z_in = self.dropout(z_prev) if self.training else z_prev
                z_next = (
                    torch.sparse.mm(a_mut, z_in)
                    + self.config.omega * torch.sparse.mm(a_one, z_in)
                    + self.config.same_entity_weight * torch.sparse.mm(a_same, z_in)
                )
                layers.append(z_next)
                z_prev = z_next
            z_final = torch.stack(layers, dim=0).mean(dim=0)

        c_a = z_final[:n_c]
        c_p = z_final[n_c : 2 * n_c]
        j_a = z_final[2 * n_c : 2 * n_c + n_j]
        j_p = z_final[2 * n_c + n_j : 2 * n_c + 2 * n_j]
        return c_a, c_p, j_a, j_p

    def _cold_start_pref(self, side: str, role: str, n: int, device: torch.device) -> torch.Tensor:
        d_e = self.config.pref_dim
        if self.config.cold_start_pref_init == "train_mean":
            if side == "profile":
                emb = (
                    self.cand_active_pref.weight
                    if (role == "active" or self.config.merge_active_passive)
                    else self.cand_passive_pref.weight
                )
            else:
                emb = (
                    self.job_active_pref.weight
                    if (role == "active" or self.config.merge_active_passive)
                    else self.job_passive_pref.weight
                )
            return emb.detach().mean(dim=0, keepdim=True).expand(n, d_e).to(device)
        return torch.zeros((n, d_e), dtype=torch.float32, device=device)

    def encode_unseen(
        self,
        side: str,
        text_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode unseen cold-start candidates or jobs (zero incident interaction edges).

        Applies the same layer-averaging formula over the entity's isolated 2-node
        (active <-> passive) subgraph when same-entity edges are enabled.
        """
        n = text_feats.shape[0]
        device = text_feats.device
        a_role = "cand_active" if side == "profile" else "job_active"
        p_role = "cand_passive" if side == "profile" else "job_passive"

        e_a = self._cold_start_pref(side, "active", n, device)
        e_p = self._cold_start_pref(side, "passive", n, device)
        a0 = torch.cat([e_a, self._project_text(text_feats, a_role)], dim=-1)
        p0 = torch.cat([e_p, self._project_text(text_feats, p_role)], dim=-1)

        if self.config.disable_propagation or self.config.num_layers == 0:
            return a0, p0

        # Isolated 2-node graph with only same-entity edge (deg = 1 for both active & passive)
        w = self.config.same_entity_weight
        a_layers, p_layers = [a0], [p0]
        a_prev, p_prev = a0, p0
        for _ in range(self.config.num_layers):
            a_next = w * p_prev
            p_next = w * a_prev
            a_layers.append(a_next)
            p_layers.append(p_next)
            a_prev, p_prev = a_next, p_next
        return torch.stack(a_layers, dim=0).mean(dim=0), torch.stack(p_layers, dim=0).mean(dim=0)

    def encode_entities(
        self,
        side: str,
        entity_ids: list[str],
        text_by_id: dict[str, torch.Tensor],
        train_reps: tuple[torch.Tensor, torch.Tensor] | None,
        train_id_to_idx: dict[str, int] | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode arbitrary mix of train-seen (propagated) and unseen (cold-start) entities."""
        d_total = self.config.pref_dim + self.config.text_proj_dim
        active_out = torch.zeros((len(entity_ids), d_total), dtype=torch.float32, device=device)
        passive_out = torch.zeros((len(entity_ids), d_total), dtype=torch.float32, device=device)

        unseen_pos: list[int] = []
        unseen_feats: list[torch.Tensor] = []

        for pos, eid in enumerate(entity_ids):
            if train_reps is not None and train_id_to_idx is not None and eid in train_id_to_idx:
                idx = train_id_to_idx[eid]
                active_out[pos] = train_reps[0][idx]
                passive_out[pos] = train_reps[1][idx]
            else:
                unseen_pos.append(pos)
                unseen_feats.append(text_by_id[eid])

        if unseen_pos:
            feats = torch.stack(unseen_feats, dim=0).to(device)
            u_a, u_p = self.encode_unseen(side, feats)
            pos_t = torch.tensor(unseen_pos, dtype=torch.long, device=device)
            active_out[pos_t] = u_a
            passive_out[pos_t] = u_p

        return active_out, passive_out

    @staticmethod
    def score_candidate_to_job(c_active: torch.Tensor, j_passive: torch.Tensor) -> torch.Tensor:
        """Paper Eq. (4): r_{i->k} = c_i^a . j_k^p."""
        return (c_active * j_passive).sum(dim=-1)

    @staticmethod
    def score_employer_to_candidate(
        j_active: torch.Tensor,
        c_passive: torch.Tensor,
    ) -> torch.Tensor:
        """Paper Eq. (4): s_{k->i} = j_k^a . c_i^p."""
        return (j_active * c_passive).sum(dim=-1)

    @staticmethod
    def score_mutual(cand_to_job: torch.Tensor, emp_to_cand: torch.Tensor) -> torch.Tensor:
        """Paper Eq. (5): y_hat = 0.5 * r_{i->k} + 0.5 * s_{k->i}."""
        return 0.5 * cand_to_job + 0.5 * emp_to_cand


class TwoHeadTextComparator(_PairFeatureHeads, nn.Module):
    """Two-head text-only comparator isolating the contribution of graph propagation.

    Uses the exact same frozen document features, hidden dimension, directional dot-product
    scoring, and training losses as DPGNN, with zero graph propagation and zero ID embeddings.
    """

    def __init__(self, config: DPGNNConfig):
        super().__init__()
        self.config = config
        d_o = config.text_dim
        d_out = config.pref_dim + config.text_proj_dim

        self.shared_proj = nn.Linear(d_o, d_out)
        self.cand_active_head = nn.Linear(d_out, d_out)
        self.cand_passive_head = nn.Linear(d_out, d_out)
        self.job_active_head = nn.Linear(d_out, d_out)
        self.job_passive_head = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(config.dropout)
        self._init_pair_heads()  # same optional heads, so the comparison stays like for like

    def encode_candidates(self, cand_text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.dropout(torch.relu(self.shared_proj(cand_text)))
        c_a = self.cand_active_head(h)
        c_p = c_a if self.config.merge_active_passive else self.cand_passive_head(h)
        return c_a, c_p

    def encode_jobs(self, job_text: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.dropout(torch.relu(self.shared_proj(job_text)))
        j_a = self.job_active_head(h)
        j_p = j_a if self.config.merge_active_passive else self.job_passive_head(h)
        return j_a, j_p

    def propagate(
        self,
        graph: DualPerspectiveGraph,
        cand_text: torch.Tensor,
        job_text: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Interface-compatible helper (ignores graph edges by design)."""
        _ = graph
        c_a, c_p = self.encode_candidates(cand_text)
        j_a, j_p = self.encode_jobs(job_text)
        return c_a, c_p, j_a, j_p

    def encode_entities(
        self,
        side: str,
        entity_ids: list[str],
        text_by_id: dict[str, torch.Tensor],
        train_reps: tuple[torch.Tensor, torch.Tensor] | None,
        train_id_to_idx: dict[str, int] | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _ = (train_reps, train_id_to_idx)
        feats = torch.stack([text_by_id[eid] for eid in entity_ids], dim=0).to(device)
        if side == "profile":
            return self.encode_candidates(feats)
        return self.encode_jobs(feats)

    score_candidate_to_job = staticmethod(DPGNNModel.score_candidate_to_job)
    score_employer_to_candidate = staticmethod(DPGNNModel.score_employer_to_candidate)
    score_mutual = staticmethod(DPGNNModel.score_mutual)
