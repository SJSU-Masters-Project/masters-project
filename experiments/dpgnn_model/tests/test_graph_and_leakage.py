"""Tests for dual-perspective graph edge orientation, unknown masking, and split leakage."""

from __future__ import annotations

import pytest
import torch

from experiments.dpgnn_model.contracts import (
    DirectionalLabel,
    SplitLeakageError,
    SplitManifest,
    assert_no_split_leakage,
    resolve_pair_split,
)
from experiments.dpgnn_model.graph import build_dual_perspective_graph
from experiments.dpgnn_model.models import DPGNNConfig, DPGNNModel
from experiments.dpgnn_model.trainer import verify_graph_sensitivity


def _sparse_edge_set(mat: torch.Tensor) -> set[tuple[int, int]]:
    coo = mat.coalesce()
    idx = coo.indices()
    return {(int(idx[0, i]), int(idx[1, i])) for i in range(idx.shape[1])}


def test_four_node_roles_and_exact_mutual_vs_onesided_edge_orientation():
    cands = ["c0", "c1", "c2"]
    jobs = ["j0", "j1", "j2"]
    labels = [
        # Mutual match: (c0^a <-> j0^p) AND (j0^a <-> c0^p) in mutual matrix ONLY
        DirectionalLabel("j0", "c0", "train", candidate_label=1, employer_label=1),
        # Confirmed candidate-only: (c1^a <-> j0^p) in onesided matrix ONLY
        DirectionalLabel("j0", "c1", "train", candidate_label=1, employer_label=0),
        # Confirmed employer-only: (j1^a <-> c0^p) in onesided matrix ONLY
        DirectionalLabel("j1", "c0", "train", candidate_label=0, employer_label=1),
        # Confirmed mutual negative: NO edge anywhere
        DirectionalLabel("j1", "c1", "train", candidate_label=0, employer_label=0),
        # Unknown-side pairs: MUST be excluded from primary graph edge typing
        DirectionalLabel("j2", "c2", "train", candidate_label=1, employer_label=None),
        DirectionalLabel("j2", "c1", "train", candidate_label=None, employer_label=1),
        DirectionalLabel("j0", "c2", "train", candidate_label=None, employer_label=None),
    ]
    g = build_dual_perspective_graph(cands, jobs, labels, include_same_entity_edges=True)

    assert g.num_nodes == 2 * 3 + 2 * 3
    ca0, cp0 = g.cand_active_idx("c0"), g.cand_passive_idx("c0")
    ca1, cp1 = g.cand_active_idx("c1"), g.cand_passive_idx("c1")
    ja0, jp0 = g.job_active_idx("j0"), g.job_passive_idx("j0")
    ja1, jp1 = g.job_active_idx("j1"), g.job_passive_idx("j1")

    mut = _sparse_edge_set(g.norm_mutual)
    one = _sparse_edge_set(g.norm_onesided)
    same = _sparse_edge_set(g.norm_same_entity)

    assert mut == {(ca0, jp0), (jp0, ca0), (ja0, cp0), (cp0, ja0)}
    assert one == {(ca1, jp0), (jp0, ca1), (ja1, cp0), (cp0, ja1)}
    # Ensure candidate-only did NOT leak into job-active -> cand-passive
    assert (ja0, cp1) not in one and (cp1, ja0) not in one
    # Ensure employer-only did NOT leak into cand-active -> job-passive
    assert (ca0, jp1) not in one and (jp1, ca0) not in one
    # Ensure same-entity associations exist
    assert (ca0, cp0) in same and (ja0, jp0) in same

    # Unknown-side pairs excluded from primary edge typing; c2 and j2 remain isolates
    assert len(g.excluded_unknown_pairs) == 3
    assert g.entity_degree("profile", "c2") == 0
    assert g.entity_degree("job", "j2") == 0
    assert g.entity_degree("profile", "c0") == 2
    assert g.entity_degree("profile", "c1") == 1


def test_split_dominance_and_leakage_guards_reject_heldout_edges_and_duplicates():
    assert resolve_pair_split("train", "train") == "train"
    assert resolve_pair_split("train", "validation") == "validation"
    assert resolve_pair_split("validation", "test") == "test"
    assert resolve_pair_split("train", "historical") == "historical"
    assert resolve_pair_split("test", "historical") == "historical"

    # Duplicate group spanning train and test must be rejected
    bad_manifest = SplitManifest(
        job_splits={"j_tr": "train", "j_te": "test"},
        profile_splits={"c_tr": "train"},
        job_dup_groups={"j_tr": "dup_1", "j_te": "dup_1"},
        profile_dup_groups={"c_tr": "p_1"},
    )
    with pytest.raises(SplitLeakageError, match="Duplicate group leakage"):
        bad_manifest.validate_duplicate_isolation()

    # Held-out test endpoint in training graph must be rejected
    manifest = SplitManifest(
        job_splits={"j_tr": "train", "j_te": "test"},
        profile_splits={"c_tr": "train", "c_va": "validation"},
        job_dup_groups={"j_tr": "g1", "j_te": "g2"},
        profile_dup_groups={"c_tr": "p1", "c_va": "p2"},
    )
    with pytest.raises(SplitLeakageError, match="Non-train job"):
        build_dual_perspective_graph(["c_tr"], ["j_tr", "j_te"], [], split_manifest=manifest)

    # Non-train label entering training graph must be rejected
    with pytest.raises(SplitLeakageError, match="Non-train label"):
        build_dual_perspective_graph(
            ["c_tr"],
            ["j_tr"],
            [DirectionalLabel("j_tr", "c_tr", "validation", 1, 1)],
            split_manifest=manifest,
        )

    # assert_no_split_leakage catches held-out graph edge
    with pytest.raises(SplitLeakageError, match="Held-out or non-train endpoint"):
        assert_no_split_leakage(
            manifest,
            train_labels=[DirectionalLabel("j_tr", "c_tr", "train", 1, 1)],
            graph_edge_pairs=[("j_te", "c_tr")],
        )


def test_removing_training_edges_changes_connected_nodes_not_isolates():
    torch.manual_seed(295)
    cands = ["c0", "c1", "c_iso"]
    jobs = ["j0", "j1", "j_iso"]
    labels = [
        DirectionalLabel("j0", "c0", "train", 1, 1),
        DirectionalLabel("j1", "c1", "train", 1, 0),
    ]
    g = build_dual_perspective_graph(cands, jobs, labels)
    cfg = DPGNNConfig(text_dim=16, text_proj_dim=8, pref_dim=8, num_layers=2, dropout=0.0)
    model = DPGNNModel(g.num_candidates, g.num_jobs, cfg)
    c_text = torch.randn(len(cands), 16)
    j_text = torch.randn(len(jobs), 16)

    report = verify_graph_sensitivity(model, g, c_text, j_text)
    assert report["edges_affect_connected_nodes"] is True
    assert report["max_connected_embedding_diff"] > 1e-4
    assert report["max_isolate_embedding_diff"] == pytest.approx(0.0, abs=1e-6)
