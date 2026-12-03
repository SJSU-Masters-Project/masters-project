"""DPGNN training, two-head text comparator, two-direction evaluator, and ConFit v2 adapter."""

from experiments.dpgnn_model.contracts import (
    ALLOWED_DIRECTIONS,
    ALLOWED_SPLITS,
    DirectionalLabel,
    RetrievalRecord,
    SplitManifest,
    assert_no_split_leakage,
    load_directional_labels,
    load_judging_pool,
    load_retrieval_runs,
    load_split_manifest,
    resolve_pair_split,
    write_model_scores,
)
from experiments.dpgnn_model.graph import DualPerspectiveGraph, build_dual_perspective_graph
from experiments.dpgnn_model.losses import (
    directional_pairwise_bpr_loss,
    dual_perspective_contrastive_loss,
    quadruple_ranking_loss,
)
from experiments.dpgnn_model.models import DPGNNConfig, DPGNNModel, TwoHeadTextComparator

__all__ = [
    "ALLOWED_DIRECTIONS",
    "ALLOWED_SPLITS",
    "DPGNNConfig",
    "DPGNNModel",
    "DirectionalLabel",
    "DualPerspectiveGraph",
    "RetrievalRecord",
    "SplitManifest",
    "TwoHeadTextComparator",
    "assert_no_split_leakage",
    "build_dual_perspective_graph",
    "directional_pairwise_bpr_loss",
    "dual_perspective_contrastive_loss",
    "load_directional_labels",
    "load_judging_pool",
    "load_retrieval_runs",
    "load_split_manifest",
    "quadruple_ranking_loss",
    "resolve_pair_split",
    "write_model_scores",
]
