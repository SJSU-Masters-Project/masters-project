"""Tests for DPGNN / TwoHeadTextComparator forward/backward, cold-start, and unknown masking."""

from __future__ import annotations

import random

import pytest
import torch

from experiments.dpgnn_model.contracts import DirectionalLabel
from experiments.dpgnn_model.graph import build_dual_perspective_graph
from experiments.dpgnn_model.losses import (
    directional_pairwise_bpr_loss,
    dual_perspective_contrastive_loss,
    quadruple_ranking_loss,
    sample_directional_pairs,
    sample_quadruples,
)
from experiments.dpgnn_model.models import DPGNNConfig, DPGNNModel, TwoHeadTextComparator


@pytest.mark.parametrize(
    "kwargs",
    [
        {"disable_propagation": False, "merge_active_passive": False, "use_ssl": True},
        {"disable_propagation": True, "merge_active_passive": False, "use_ssl": True},
        {"disable_propagation": False, "merge_active_passive": True, "use_ssl": False},
    ],
)
def test_dpgnn_forward_backward_and_directional_asymmetry(kwargs):
    torch.manual_seed(295)
    cands = ["c0", "c1", "c2"]
    jobs = ["j0", "j1", "j2"]
    labels = [
        DirectionalLabel("j0", "c0", "train", 1, 1),
        DirectionalLabel("j1", "c0", "train", 1, 0),
        DirectionalLabel("j0", "c1", "train", 0, 1),
        DirectionalLabel("j1", "c1", "train", 0, 0),
    ]
    g = build_dual_perspective_graph(cands, jobs, labels)
    cfg = DPGNNConfig(text_dim=16, text_proj_dim=8, pref_dim=8, num_layers=2, **kwargs)
    model = DPGNNModel(g.num_candidates, g.num_jobs, cfg)
    c_text = torch.randn(3, 16)
    j_text = torch.randn(3, 16)

    c_a, c_p, j_a, j_p = model.propagate(g, c_text, j_text)
    assert c_a.shape == (3, 16) and j_p.shape == (3, 16)

    r_score = model.score_candidate_to_job(c_a, j_p)
    s_score = model.score_employer_to_candidate(j_a, c_p)
    y_score = model.score_mutual(r_score, s_score)
    assert torch.allclose(y_score, 0.5 * r_score + 0.5 * s_score)

    if not kwargs["merge_active_passive"]:
        assert not torch.allclose(r_score, s_score)

    q_loss = quadruple_ranking_loss(y_score[:1], y_score[1:2], y_score[2:3])
    ssl_loss, _, _ = dual_perspective_contrastive_loss(c_a, c_p, j_a, j_p, tau=0.2)
    loss = q_loss + (0.1 * ssl_loss if kwargs["use_ssl"] else 0.0)
    loss.backward()

    assert model.shared_text_proj.weight.grad is not None
    assert torch.isfinite(model.shared_text_proj.weight.grad).all()
    assert model.cand_active_pref.weight.grad is not None


def test_unseen_cold_start_encoding_preserves_directional_scores():
    torch.manual_seed(7)
    cfg = DPGNNConfig(
        text_dim=16,
        text_proj_dim=8,
        pref_dim=8,
        num_layers=2,
        cold_start_pref_init="zero",
    )
    model = DPGNNModel(num_train_candidates=4, num_train_jobs=4, config=cfg)
    model.eval()
    c_unseen = torch.randn(2, 16)
    j_unseen = torch.randn(2, 16)

    ca, cp = model.encode_unseen("profile", c_unseen)
    ja, jp = model.encode_unseen("job", j_unseen)
    assert ca.shape == (2, 16) and jp.shape == (2, 16)
    # Zero pref init keeps first pref_dim coordinates strictly zero
    assert torch.allclose(ca[:, :8], torch.zeros(2, 8))
    # Role-specific text projections yield distinct candidate->job vs employer->candidate scores
    r = model.score_candidate_to_job(ca, jp)
    s = model.score_employer_to_candidate(ja, cp)
    assert not torch.allclose(r, s)

    # train_mean cold-start initialization also works cleanly
    cfg_mean = DPGNNConfig(
        text_dim=16, text_proj_dim=8, pref_dim=8, num_layers=2, cold_start_pref_init="train_mean"
    )
    model_mean = DPGNNModel(4, 4, cfg_mean)
    ca_m, _ = model_mean.encode_unseen("profile", c_unseen)
    assert torch.isfinite(ca_m).all()


def test_two_head_text_comparator_ignores_graph_and_backprops_cleanly():
    torch.manual_seed(11)
    cfg = DPGNNConfig(text_dim=16, text_proj_dim=8, pref_dim=8, dropout=0.0)
    comp = TwoHeadTextComparator(cfg)
    c_text = torch.randn(3, 16)
    j_text = torch.randn(3, 16)

    g_empty = build_dual_perspective_graph(["c0", "c1", "c2"], ["j0", "j1", "j2"], [])
    g_full = build_dual_perspective_graph(
        ["c0", "c1", "c2"],
        ["j0", "j1", "j2"],
        [DirectionalLabel("j0", "c0", "train", 1, 1)],
    )
    out_empty = comp.propagate(g_empty, c_text, j_text)
    out_full = comp.propagate(g_full, c_text, j_text)
    for t1, t2 in zip(out_empty, out_full, strict=True):
        assert torch.allclose(t1, t2)

    c_a, c_p, j_a, j_p = out_full
    r = comp.score_candidate_to_job(c_a, j_p)
    s = comp.score_employer_to_candidate(j_a, c_p)
    assert not torch.allclose(r, s)
    loss, _, _ = directional_pairwise_bpr_loss(r[:1], r[1:2], s[:1], s[1:2])
    loss.backward()
    assert comp.shared_proj.weight.grad is not None
    assert torch.isfinite(comp.shared_proj.weight.grad).all()


def test_unknown_labels_strictly_masked_in_quadruples_and_directional_bpr():
    base_labels = [
        DirectionalLabel("j0", "c0", "train", candidate_label=1, employer_label=1),
        DirectionalLabel("j1", "c0", "train", candidate_label=0, employer_label=1),
        DirectionalLabel("j0", "c1", "train", candidate_label=1, employer_label=0),
    ]
    # Add unknown-only pairs that MUST NEVER become negatives in either sampler
    with_unknowns = [
        *base_labels,
        DirectionalLabel("j2", "c0", "train", candidate_label=None, employer_label=None),
        DirectionalLabel("j0", "c2", "train", candidate_label=1, employer_label=None),
        DirectionalLabel("j3", "c0", "train", candidate_label=None, employer_label=1),
    ]

    q_base = sample_quadruples(base_labels, rng=random.Random(295), max_per_positive=4)
    q_unk = sample_quadruples(with_unknowns, rng=random.Random(295), max_per_positive=4)
    assert q_base == q_unk
    assert len(q_base) == 1
    assert q_base[0].job_neg_id == "j1" and q_base[0].job_neg_rejected_by == "candidate"
    assert q_base[0].cand_neg_id == "c1" and q_base[0].cand_neg_rejected_by == "employer"

    # Directional pairwise BPR: unknown labels never enter negative or positive sets
    c_base, e_base = sample_directional_pairs(base_labels, rng=random.Random(295))
    c_unk, e_unk = sample_directional_pairs(with_unknowns, rng=random.Random(295))
    assert c_base == c_unk
    assert e_base == e_unk
    assert all(s.neg_target_id not in {"j2", "j3", "c2"} for s in c_unk + e_unk)

    # Employer-only labels (all candidate labels None) produce zero cand loss, finite emp loss
    emp_only = [
        DirectionalLabel("j0", "c0", "train", candidate_label=None, employer_label=1),
        DirectionalLabel("j0", "c1", "train", candidate_label=None, employer_label=0),
    ]
    c_only, e_only = sample_directional_pairs(emp_only, rng=random.Random(295))
    assert c_only == [] and len(e_only) == 1
    e_pos = torch.tensor([0.8], requires_grad=True)
    e_neg = torch.tensor([0.2], requires_grad=True)
    total, lc, le = directional_pairwise_bpr_loss(
        torch.zeros((0,)), torch.zeros((0,)), e_pos, e_neg
    )
    assert lc.item() == 0.0 and torch.isclose(total, le)
    total.backward()
    assert e_pos.grad is not None and e_pos.grad.item() < 0.0
