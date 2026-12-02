"""Real PyG GNNExplainer execution with deletion faithfulness check.

Ported from evaluation/skill_graph/explain.py. Preserves honest states:
  - graph_unused: when ResidualScorer gate == 0 (model is pure MiniLM cosine)
  - no_direct_evidence: when (job, candidate) has no direct skill edges
  - unavailable: when an empty relation prevents native PyG mask initialization
  - ready (experimental): when PyG GNNExplainer executes on direct edges

Mask weights are reported as raw GNNExplainer mask values and are NEVER
labelled as percentage score contributions.
"""

import numpy as np
import torch
from torch_geometric.explain import Explainer, GNNExplainer

from services.matching_worker.gnn.model import RELATIONS, ResidualScorer


def direct_groups(edge_index_dict: dict, job_idx: int, cand_idx: int) -> list[tuple[str, int, int]]:
    groups: list[tuple[str, int, int]] = []
    for relation, kind, node_idx in (
        (RELATIONS[0], "job", job_idx),
        (RELATIONS[2], "candidate", cand_idx),
    ):
        for source, skill in edge_index_dict[relation].t().tolist():
            if source == node_idx:
                groups.append((kind, node_idx, skill))
    return groups


def remove_groups(
    edge_index_dict: dict,
    edge_weight_dict: dict | None,
    groups: set[tuple[str, int, int]],
) -> tuple[dict, dict | None]:
    """Remove each semantic evidence edge and its inverse together."""
    out_edges = {}
    out_weights = {} if edge_weight_dict is not None else None
    for relation, values in edge_index_dict.items():
        kind = relation[0] if relation[0] != "skill" else relation[2]
        forward = relation[0] != "skill"
        keep = [
            (kind, int(a if forward else b), int(b if forward else a)) not in groups
            for a, b in values.t().tolist()
        ]
        mask = torch.tensor(keep, dtype=torch.bool)
        out_edges[relation] = values[:, mask]
        if out_weights is not None and edge_weight_dict is not None:
            out_weights[relation] = edge_weight_dict[relation][mask]
    return out_edges, out_weights


def explain_pair(
    *,
    model,
    graph: dict,
    job_idx: int,
    cand_idx: int = 0,
    epochs: int = 60,
    seed: int = 295,
    top_k: int = 3,
) -> dict:
    """Run real PyG GNNExplainer on a single (job_idx, cand_idx) pair."""
    if isinstance(model, ResidualScorer) and float(model.gate.detach()) == 0.0:
        return {
            "explanation_status": "graph_unused",
            "evidence_status": "unavailable",
            "evidence_kind": "graph_attribution",
            "attribution_method": "gnnexplainer",
            "graph_paths": [],
        }

    x_dict = graph["x_dict"]
    edge_index_dict = graph["edge_index_dict"]
    edge_weight_dict = graph["edge_weight_dict"]
    groups = direct_groups(edge_index_dict, job_idx, cand_idx)

    if not groups:
        return {
            "explanation_status": "no_direct_evidence",
            "evidence_status": "no_direct_evidence",
            "evidence_kind": "graph_attribution",
            "attribution_method": "gnnexplainer",
            "graph_paths": [],
        }

    # PyG's heterogeneous GNNExplainer reduces indices.max() for every relation,
    # including zero-edge relations. Do not omit them to bypass that failure:
    # SAGEConv's lin_l.bias can contribute even when a relation has no edges,
    # so omission could explain a different scoring computation. Preserve the
    # scored graph and report unavailable attribution for this supported input.
    if any(indices.shape[1] == 0 for indices in edge_index_dict.values()):
        return {
            "explanation_status": "unavailable",
            "evidence_status": "unavailable",
            "evidence_kind": "graph_attribution",
            "attribution_method": "gnnexplainer",
            "graph_paths": [],
        }

    pairs = torch.tensor([[job_idx], [cand_idx]], dtype=torch.long)
    with torch.no_grad():
        full_score = float(model(x_dict, edge_index_dict, pairs, edge_weight_dict)[0])

    torch.manual_seed(seed)
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs, lr=0.01),
        explanation_type="model",
        edge_mask_type="object",
        node_mask_type=None,
        model_config={
            "mode": "regression",
            "task_level": "edge",
            "return_type": "raw",
        },
    )
    if edge_weight_dict is not None:
        explanation = explainer(
            x_dict,
            edge_index_dict,
            pairs=pairs,
            edge_weight_dict=edge_weight_dict,
            index=0,
        )
    else:
        explanation = explainer(x_dict, edge_index_dict, pairs=pairs, index=0)

    masks = explanation.edge_mask_dict
    importance: dict[tuple[str, int, int], list[float]] = {g: [] for g in groups}
    for rel, indices in edge_index_dict.items():
        kind = rel[0] if rel[0] != "skill" else rel[2]
        forward = rel[0] != "skill"
        for k, (u, v) in enumerate(indices.t().tolist()):
            group = (kind, u if forward else v, v if forward else u)
            if group in importance:
                importance[group].append(float(masks[rel][k]))

    ranked = sorted(groups, key=lambda g: (-float(np.mean(importance[g])), g))
    chosen = set(ranked[: min(top_k, len(ranked))])

    del_edges, del_weights = remove_groups(edge_index_dict, edge_weight_dict, chosen)
    with torch.no_grad():
        deleted_score = float(model(x_dict, del_edges, pairs, del_weights)[0])

    evidence_by_group: dict[tuple[str, int, int], list[dict]] = {}
    for rec in graph["evidence_records"]:
        key = (rec["kind"], rec["node_index"], rec["skill_index"])
        evidence_by_group.setdefault(key, []).append(rec)

    graph_paths = []
    for group in ranked[: len(chosen)]:
        kind, node_idx, skill_idx = group
        skill_info = graph["skills"][skill_idx]
        recs = evidence_by_group.get(group, [])
        graph_paths.append(
            {
                "kind": kind,
                "skill": skill_info["label"],
                "esco_uri": skill_info["id"],
                "mask_mean_forward_reverse": float(np.mean(importance[group])),
                "experimental": True,
                "note": (
                    "Experimental PyG GNNExplainer edge mask weight; "
                    "not a percentage score contribution or causal proof."
                ),
                "deletion_probe": {
                    "full_score": full_score,
                    "deleted_top_k_score": deleted_score,
                    "signed_score_drop": full_score - deleted_score,
                    "removed_edge_groups": len(chosen),
                    "direct_edge_groups": len(groups),
                },
                "source_mentions": [
                    {
                        "source_kind": r["source_kind"],
                        "source_id": r["source_id"],
                        "text_sha256": r["text_sha256"],
                        "quote": r["quote"],
                        "start": r["start"],
                        "end": r["end"],
                        "tagger": r["tagger"],
                    }
                    for r in recs[:3]
                ],
            }
        )

    return {
        "explanation_status": "ready",
        "evidence_status": "ready",
        "evidence_kind": "graph_attribution",
        "attribution_method": "gnnexplainer",
        "graph_paths": graph_paths,
    }
