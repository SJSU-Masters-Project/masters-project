"""Loss functions for DPGNN and its two-head text comparator.

Implements:
1. Paper quadruple ranking loss (Yang et al., RecSys 2022, Eq. 7): `quadruple_ranking_loss`
2. Paper dual-perspective InfoNCE contrastive loss (Eqs. 8-9): `dual_perspective_contrastive_loss`
3. Separately named sparse-data directional pairwise BPR loss (`directional_bpr_v1`):
   `directional_pairwise_bpr_loss`

All objectives strictly mask unknown (`None`) directional labels and never treat
unjudged or unknown pairs as negatives.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from experiments.dpgnn_model.contracts import DirectionalLabel


@dataclass(frozen=True)
class QuadrupleSample:
    """One verified quadruple (c_i, j_k, c_i', j_k') with rejection provenance."""

    cand_pos_id: str
    job_pos_id: str
    cand_neg_id: str  # non-mutual negative candidate for job_pos_id
    job_neg_id: str  # non-mutual negative job for cand_pos_id
    cand_neg_rejected_by: str  # "employer" | "candidate" | "both"
    job_neg_rejected_by: str  # "employer" | "candidate" | "both"


@dataclass(frozen=True)
class DirectionalPairwiseSample:
    """One confirmed (pos, neg) pair for a single query in one direction."""

    direction: str  # "candidate_to_job" or "employer_to_candidate"
    query_id: str
    pos_target_id: str
    neg_target_id: str


def _rejection_reason(cand_label: int | None, emp_label: int | None) -> str | None:
    """Classify confirmed non-mutual negative while masking pure unknowns.

    A pair is a confirmed non-mutual negative ONLY if at least one direction explicitly
    rejected it (label == 0). Pairs with (1, None), (None, 1), or (None, None) are
    unknown and return None (excluded from negative sampling).
    """
    if cand_label == 0 and emp_label == 0:
        return "both"
    if cand_label == 0 and emp_label in (1, None):
        return "candidate"
    if emp_label == 0 and cand_label in (1, None):
        return "employer"
    return None


def sample_quadruples(
    train_labels: list[DirectionalLabel],
    *,
    rng: random.Random,
    max_per_positive: int = 4,
) -> list[QuadrupleSample]:
    """Build paper quadruples from confirmed mutual positives and confirmed non-mutual negatives.

    Unknown labels are strictly masked and excluded from negative sampling.
    Preserves which direction rejected each negative pair.
    """
    mutual_positives: list[DirectionalLabel] = []
    negs_for_cand: dict[str, list[tuple[str, str]]] = defaultdict(list)
    negs_for_job: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for lbl in train_labels:
        if lbl.candidate_label == 1 and lbl.employer_label == 1:
            mutual_positives.append(lbl)
            continue
        reason = _rejection_reason(lbl.candidate_label, lbl.employer_label)
        if reason is not None:
            negs_for_cand[lbl.profile_id].append((lbl.job_id, reason))
            negs_for_job[lbl.job_id].append((lbl.profile_id, reason))

    quads: list[QuadrupleSample] = []
    for pos in mutual_positives:
        j_negs = negs_for_cand.get(pos.profile_id)
        c_negs = negs_for_job.get(pos.job_id)
        if not j_negs or not c_negs:
            continue
        n_draws = min(max_per_positive, max(len(j_negs), len(c_negs)))
        for _ in range(n_draws):
            job_neg_id, j_reason = rng.choice(j_negs)
            cand_neg_id, c_reason = rng.choice(c_negs)
            quads.append(
                QuadrupleSample(
                    cand_pos_id=pos.profile_id,
                    job_pos_id=pos.job_id,
                    cand_neg_id=cand_neg_id,
                    job_neg_id=job_neg_id,
                    cand_neg_rejected_by=c_reason,
                    job_neg_rejected_by=j_reason,
                )
            )
    return quads


def sample_directional_pairs(
    train_labels: list[DirectionalLabel],
    *,
    rng: random.Random,
    max_per_positive: int = 4,
) -> tuple[list[DirectionalPairwiseSample], list[DirectionalPairwiseSample]]:
    """Sample confirmed (pos, neg) pairs per direction, strictly masking unknown (None) labels."""
    cand_pos: dict[str, list[str]] = defaultdict(list)
    cand_neg: dict[str, list[str]] = defaultdict(list)
    emp_pos: dict[str, list[str]] = defaultdict(list)
    emp_neg: dict[str, list[str]] = defaultdict(list)

    for lbl in train_labels:
        if lbl.candidate_label == 1:
            cand_pos[lbl.profile_id].append(lbl.job_id)
        elif lbl.candidate_label == 0:
            cand_neg[lbl.profile_id].append(lbl.job_id)
        # candidate_label is None -> strictly masked / ignored

        if lbl.employer_label == 1:
            emp_pos[lbl.job_id].append(lbl.profile_id)
        elif lbl.employer_label == 0:
            emp_neg[lbl.job_id].append(lbl.profile_id)
        # employer_label is None -> strictly masked / ignored

    cand_samples: list[DirectionalPairwiseSample] = []
    for cid, pos_jobs in sorted(cand_pos.items()):
        neg_jobs = cand_neg.get(cid)
        if not neg_jobs:
            continue
        for j_pos in pos_jobs:
            k = min(max_per_positive, len(neg_jobs))
            chosen = rng.sample(neg_jobs, k) if len(neg_jobs) > k else list(neg_jobs)
            for j_neg in chosen:
                cand_samples.append(
                    DirectionalPairwiseSample("candidate_to_job", cid, j_pos, j_neg)
                )

    emp_samples: list[DirectionalPairwiseSample] = []
    for jid, pos_cands in sorted(emp_pos.items()):
        neg_cands = emp_neg.get(jid)
        if not neg_cands:
            continue
        for c_pos in pos_cands:
            k = min(max_per_positive, len(neg_cands))
            chosen = rng.sample(neg_cands, k) if len(neg_cands) > k else list(neg_cands)
            for c_neg in chosen:
                emp_samples.append(
                    DirectionalPairwiseSample("employer_to_candidate", jid, c_pos, c_neg)
                )

    return cand_samples, emp_samples


def quadruple_ranking_loss(
    y_pos: torch.Tensor,
    y_cand_neg_job: torch.Tensor,
    y_neg_cand_job: torch.Tensor,
) -> torch.Tensor:
    """Paper Eq. (7): -mean(log(sigmoid(y_{i,k} - 0.5*y_{i,k'} - 0.5*y_{i',k}))).

    Uses -logsigmoid(x) = softplus(-x) for numerical stability.
    """
    if y_pos.numel() == 0:
        return y_pos.sum() * 0.0
    margin = y_pos - 0.5 * y_cand_neg_job - 0.5 * y_neg_cand_job
    return F.softplus(-margin).mean()


def _single_side_contrastive_loss(
    active: torch.Tensor,
    passive: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    """Paper Eq. (8) InfoNCE between active and passive views of the same entities.

    L = -mean_i log(exp(a_i . p_i / tau) /
        sum_{i'} (exp(a_i . p_{i'} / tau) + exp(a_{i'} . p_i / tau)))
    """
    n = active.shape[0]
    if n < 2:
        return (active.sum() + passive.sum()) * 0.0
    a_norm = F.normalize(active, p=2, dim=-1)
    p_norm = F.normalize(passive, p=2, dim=-1)
    # sim[i, j] = (a_i . p_j) / tau
    sim = torch.matmul(a_norm, p_norm.transpose(0, 1)) / tau
    pos = torch.diag(sim)  # [n]
    # Denominator sums over both row i (a_i . p_{i'}) and column i (a_{i'} . p_i)
    combined = torch.cat([sim, sim.transpose(0, 1)], dim=1)  # [n, 2n]
    log_denom = torch.logsumexp(combined, dim=1)
    return -(pos - log_denom).mean()


def dual_perspective_contrastive_loss(
    cand_active: torch.Tensor,
    cand_passive: torch.Tensor,
    job_active: torch.Tensor,
    job_passive: torch.Tensor,
    *,
    tau: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Paper Eqs. (8)-(9): L_ssl = L_ssl^C + L_ssl^J."""
    loss_c = _single_side_contrastive_loss(cand_active, cand_passive, tau)
    loss_j = _single_side_contrastive_loss(job_active, job_passive, tau)
    return loss_c + loss_j, loss_c, loss_j


def directional_pairwise_bpr_loss(
    cand_pos_scores: torch.Tensor,
    cand_neg_scores: torch.Tensor,
    emp_pos_scores: torch.Tensor,
    emp_neg_scores: torch.Tensor,
    *,
    cand_weight: float = 0.5,
    emp_weight: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Separately named sparse-data objective (`directional_bpr_v1`).

    Optimizes each direction directly on its own confirmed (positive, negative) pairs,
    leaving unknown-direction judgments strictly masked.
    """
    has_c = cand_pos_scores.numel() > 0
    has_e = emp_pos_scores.numel() > 0

    loss_c = (
        F.softplus(-(cand_pos_scores - cand_neg_scores)).mean()
        if has_c
        else cand_pos_scores.sum() * 0.0
    )
    loss_e = (
        F.softplus(-(emp_pos_scores - emp_neg_scores)).mean()
        if has_e
        else emp_pos_scores.sum() * 0.0
    )

    if has_c and has_e:
        total = (cand_weight * loss_c + emp_weight * loss_e) / (cand_weight + emp_weight)
    elif has_c:
        total = loss_c
    elif has_e:
        total = loss_e
    else:
        total = loss_c + loss_e
    return total, loss_c, loss_e
