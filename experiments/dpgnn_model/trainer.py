"""Deterministic DPGNN & Two-Head Text Comparator trainer, checkpointing, and edge sensitivity."""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from experiments.dpgnn_model.contracts import (
    DirectionalLabel,
    ModelScoreRecord,
    SplitManifest,
    assert_no_split_leakage,
    write_model_scores,
)
from experiments.dpgnn_model.graph import DualPerspectiveGraph, build_dual_perspective_graph
from experiments.dpgnn_model.losses import (
    directional_pairwise_bpr_loss,
    dual_perspective_contrastive_loss,
    quadruple_ranking_loss,
    sample_directional_pairs,
    sample_quadruples,
)
from experiments.dpgnn_model.metrics import (
    DirectionEvalResult,
    evaluate_direction,
    format_direction_markdown_table,
)
from experiments.dpgnn_model.models import DPGNNConfig, DPGNNModel, TwoHeadTextComparator


@dataclass
class TrainConfig:
    seed: int = 295
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 8
    max_neg_per_positive: int = 4
    model_family: str = "dpgnn"  # "dpgnn" or "two_head_text"
    model_name: str = "dpgnn_full"
    selection_metric: str = "mean_ndcg_at_10"  # validation early-stopping target

    def to_dict(self) -> dict:
        return asdict(self)


def set_deterministic(seed: int) -> None:
    """Enforce deterministic CPU execution (matching DJINNI_PROTOCOL.md)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def _lookup_pair_features(
    pairs: list[tuple[str, str]],
    pair_features_by_pair: dict[tuple[str, str], torch.Tensor | list[float]] | None,
    dim: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Build a row-aligned ``(len(pairs), dim)`` tensor for ``(job_id, profile_id)`` pairs."""
    if not dim or pair_features_by_pair is None:
        return None
    rows: list[torch.Tensor] = []
    zero = torch.zeros((dim,), dtype=torch.float32)
    for key in pairs:
        raw = pair_features_by_pair.get(key)
        if raw is None:
            rows.append(zero)
        elif isinstance(raw, torch.Tensor):
            rows.append(raw.detach().to(dtype=torch.float32).reshape(dim))
        else:
            rows.append(torch.tensor(raw, dtype=torch.float32).reshape(dim))
    if not rows:
        return torch.zeros((0, dim), dtype=torch.float32, device=device)
    return torch.stack(rows, dim=0).to(device)


def _score_pairs_with_model(
    model: DPGNNModel | TwoHeadTextComparator,
    graph: DualPerspectiveGraph,
    train_cand_text: torch.Tensor,
    train_job_text: torch.Tensor,
    cand_text_by_id: dict[str, torch.Tensor],
    job_text_by_id: dict[str, torch.Tensor],
    pairs: list[tuple[str, str]],
    *,
    model_name: str,
    checkpoint_id: str,
    split: str,
    device: torch.device,
    pair_features_by_pair: dict[tuple[str, str], torch.Tensor | list[float]] | None = None,
) -> list[ModelScoreRecord]:
    """Score arbitrary (job_id, profile_id) pairs cleanly for train-seen and unseen entities."""
    if not pairs:
        return []
    model.eval()
    with torch.no_grad():
        c_a_tr, c_p_tr, j_a_tr, j_p_tr = model.propagate(graph, train_cand_text, train_job_text)
        unique_jobs = sorted({jid for jid, _ in pairs})
        unique_profs = sorted({pid for _, pid in pairs})

        c_a, c_p = model.encode_entities(
            "profile",
            unique_profs,
            cand_text_by_id,
            (c_a_tr, c_p_tr),
            graph.candidate_to_idx,
            device,
        )
        j_a, j_p = model.encode_entities(
            "job",
            unique_jobs,
            job_text_by_id,
            (j_a_tr, j_p_tr),
            graph.job_to_idx,
            device,
        )

        p_idx = {pid: idx for idx, pid in enumerate(unique_profs)}
        j_idx = {jid: idx for idx, jid in enumerate(unique_jobs)}

        p_t = torch.tensor([p_idx[pid] for _, pid in pairs], dtype=torch.long, device=device)
        j_t = torch.tensor([j_idx[jid] for jid, _ in pairs], dtype=torch.long, device=device)

        pf = _lookup_pair_features(
            pairs, pair_features_by_pair, model.config.pair_feature_dim, device
        )
        if pf is not None:
            r_t, s_t, _ = model.score_pairs(
                c_a[p_t], c_p[p_t], j_a[j_t], j_p[j_t], pair_features=pf
            )
            r_scores = r_t.cpu().tolist()
            s_scores = s_t.cpu().tolist()
        else:
            r_scores = model.score_candidate_to_job(c_a[p_t], j_p[j_t]).cpu().tolist()
            s_scores = model.score_employer_to_candidate(j_a[j_t], c_p[p_t]).cpu().tolist()

    return [
        ModelScoreRecord(
            job_id=jid,
            profile_id=pid,
            candidate_score=float(r),
            employer_score=float(s),
            model=model_name,
            checkpoint_id=checkpoint_id,
            split=split,
        )
        for (jid, pid), r, s in zip(pairs, r_scores, s_scores, strict=True)
    ]


def verify_graph_sensitivity(
    model: DPGNNModel,
    graph: DualPerspectiveGraph,
    train_cand_text: torch.Tensor,
    train_job_text: torch.Tensor,
) -> dict:
    """Confirm that removing training interaction edges changes connected-node scores."""
    empty_graph = build_dual_perspective_graph(
        graph.candidate_ids,
        graph.job_ids,
        [],
        include_same_entity_edges=True,
    )
    model.eval()
    with torch.no_grad():
        ca1, cp1, ja1, jp1 = model.propagate(graph, train_cand_text, train_job_text)
        ca0, cp0, ja0, jp0 = model.propagate(empty_graph, train_cand_text, train_job_text)

    connected_c = [
        graph.candidate_to_idx[cid]
        for cid, deg in graph.candidate_interaction_degree.items()
        if deg > 0
    ]
    connected_j = [
        graph.job_to_idx[jid] for jid, deg in graph.job_interaction_degree.items() if deg > 0
    ]
    isolate_c = [
        graph.candidate_to_idx[cid]
        for cid, deg in graph.candidate_interaction_degree.items()
        if deg == 0
    ]

    max_connected_diff = 0.0
    if connected_c:
        idx = torch.tensor(connected_c, dtype=torch.long)
        max_connected_diff = max(
            max_connected_diff,
            float((ca1[idx] - ca0[idx]).abs().max().item()),
            float((cp1[idx] - cp0[idx]).abs().max().item()),
        )
    if connected_j:
        idx = torch.tensor(connected_j, dtype=torch.long)
        max_connected_diff = max(
            max_connected_diff,
            float((ja1[idx] - ja0[idx]).abs().max().item()),
            float((jp1[idx] - jp0[idx]).abs().max().item()),
        )

    max_isolate_diff = 0.0
    if isolate_c:
        idx = torch.tensor(isolate_c, dtype=torch.long)
        max_isolate_diff = max(
            float((ca1[idx] - ca0[idx]).abs().max().item()),
            float((cp1[idx] - cp0[idx]).abs().max().item()),
        )

    return {
        "connected_candidates": len(connected_c),
        "connected_jobs": len(connected_j),
        "isolate_candidates": len(isolate_c),
        "max_connected_embedding_diff": max_connected_diff,
        "max_isolate_embedding_diff": max_isolate_diff,
        "edges_affect_connected_nodes": max_connected_diff > 1e-7,
    }


def _compute_training_step_loss(
    model: DPGNNModel | TwoHeadTextComparator,
    graph: DualPerspectiveGraph,
    train_cand_text: torch.Tensor,
    train_job_text: torch.Tensor,
    train_labels: list[DirectionalLabel],
    config: DPGNNConfig,
    rng: random.Random,
    max_neg_per_positive: int,
    pair_features_by_pair: dict[tuple[str, str], torch.Tensor | list[float]] | None = None,
) -> tuple[torch.Tensor, dict]:
    """Compute one epoch's objective according to `config.objective_variant`."""
    device = train_cand_text.device
    c_a, c_p, j_a, j_p = model.propagate(graph, train_cand_text, train_job_text)
    use_pf = bool(config.pair_feature_dim and pair_features_by_pair is not None)

    quad_loss = torch.tensor(0.0, device=device)
    dir_loss = torch.tensor(0.0, device=device)
    dir_c_loss = torch.tensor(0.0, device=device)
    dir_e_loss = torch.tensor(0.0, device=device)
    ssl_loss = torch.tensor(0.0, device=device)
    pair_l2_loss = torch.tensor(0.0, device=device)

    n_quads = 0
    n_cand_pairs = 0
    n_emp_pairs = 0

    if config.objective_variant in ("paper_quadruple_ssl", "hybrid_quadruple_directional_ssl"):
        quads = sample_quadruples(train_labels, rng=rng, max_per_positive=max_neg_per_positive)
        n_quads = len(quads)
        if quads:
            ci = torch.tensor(
                [graph.candidate_to_idx[q.cand_pos_id] for q in quads],
                dtype=torch.long,
                device=device,
            )
            jk = torch.tensor(
                [graph.job_to_idx[q.job_pos_id] for q in quads],
                dtype=torch.long,
                device=device,
            )
            ci_neg = torch.tensor(
                [graph.candidate_to_idx[q.cand_neg_id] for q in quads],
                dtype=torch.long,
                device=device,
            )
            jk_neg = torch.tensor(
                [graph.job_to_idx[q.job_neg_id] for q in quads],
                dtype=torch.long,
                device=device,
            )

            if use_pf:
                pf_pos = _lookup_pair_features(
                    [(q.job_pos_id, q.cand_pos_id) for q in quads],
                    pair_features_by_pair,
                    config.pair_feature_dim,
                    device,
                )
                pf_ik_neg = _lookup_pair_features(
                    [(q.job_neg_id, q.cand_pos_id) for q in quads],
                    pair_features_by_pair,
                    config.pair_feature_dim,
                    device,
                )
                pf_i_neg_k = _lookup_pair_features(
                    [(q.job_pos_id, q.cand_neg_id) for q in quads],
                    pair_features_by_pair,
                    config.pair_feature_dim,
                    device,
                )
                _, _, y_pos = model.score_pairs(
                    c_a[ci], c_p[ci], j_a[jk], j_p[jk], pair_features=pf_pos
                )
                _, _, y_ik_neg = model.score_pairs(
                    c_a[ci], c_p[ci], j_a[jk_neg], j_p[jk_neg], pair_features=pf_ik_neg
                )
                _, _, y_i_neg_k = model.score_pairs(
                    c_a[ci_neg], c_p[ci_neg], j_a[jk], j_p[jk], pair_features=pf_i_neg_k
                )
            else:
                y_pos = model.score_mutual(
                    model.score_candidate_to_job(c_a[ci], j_p[jk]),
                    model.score_employer_to_candidate(j_a[jk], c_p[ci]),
                )
                y_ik_neg = model.score_mutual(
                    model.score_candidate_to_job(c_a[ci], j_p[jk_neg]),
                    model.score_employer_to_candidate(j_a[jk_neg], c_p[ci]),
                )
                y_i_neg_k = model.score_mutual(
                    model.score_candidate_to_job(c_a[ci_neg], j_p[jk]),
                    model.score_employer_to_candidate(j_a[jk], c_p[ci_neg]),
                )
            quad_loss = quadruple_ranking_loss(y_pos, y_ik_neg, y_i_neg_k)

    if config.objective_variant in ("directional_bpr_v1", "hybrid_quadruple_directional_ssl"):
        cand_samples, emp_samples = sample_directional_pairs(
            train_labels, rng=rng, max_per_positive=max_neg_per_positive
        )
        n_cand_pairs = len(cand_samples)
        n_emp_pairs = len(emp_samples)

        if cand_samples:
            cq = torch.tensor(
                [graph.candidate_to_idx[s.query_id] for s in cand_samples],
                dtype=torch.long,
                device=device,
            )
            jp_pos = torch.tensor(
                [graph.job_to_idx[s.pos_target_id] for s in cand_samples],
                dtype=torch.long,
                device=device,
            )
            jp_neg = torch.tensor(
                [graph.job_to_idx[s.neg_target_id] for s in cand_samples],
                dtype=torch.long,
                device=device,
            )
            if use_pf:
                pf_c_pos = _lookup_pair_features(
                    [(s.pos_target_id, s.query_id) for s in cand_samples],
                    pair_features_by_pair,
                    config.pair_feature_dim,
                    device,
                )
                pf_c_neg = _lookup_pair_features(
                    [(s.neg_target_id, s.query_id) for s in cand_samples],
                    pair_features_by_pair,
                    config.pair_feature_dim,
                    device,
                )
                c_pos_s, _, _ = model.score_pairs(
                    c_a[cq], c_p[cq], j_a[jp_pos], j_p[jp_pos], pair_features=pf_c_pos
                )
                c_neg_s, _, _ = model.score_pairs(
                    c_a[cq], c_p[cq], j_a[jp_neg], j_p[jp_neg], pair_features=pf_c_neg
                )
            else:
                c_pos_s = model.score_candidate_to_job(c_a[cq], j_p[jp_pos])
                c_neg_s = model.score_candidate_to_job(c_a[cq], j_p[jp_neg])
        else:
            c_pos_s = torch.zeros((0,), device=device)
            c_neg_s = torch.zeros((0,), device=device)

        if emp_samples:
            jq = torch.tensor(
                [graph.job_to_idx[s.query_id] for s in emp_samples],
                dtype=torch.long,
                device=device,
            )
            cp_pos = torch.tensor(
                [graph.candidate_to_idx[s.pos_target_id] for s in emp_samples],
                dtype=torch.long,
                device=device,
            )
            cp_neg = torch.tensor(
                [graph.candidate_to_idx[s.neg_target_id] for s in emp_samples],
                dtype=torch.long,
                device=device,
            )
            if use_pf:
                pf_e_pos = _lookup_pair_features(
                    [(s.query_id, s.pos_target_id) for s in emp_samples],
                    pair_features_by_pair,
                    config.pair_feature_dim,
                    device,
                )
                pf_e_neg = _lookup_pair_features(
                    [(s.query_id, s.neg_target_id) for s in emp_samples],
                    pair_features_by_pair,
                    config.pair_feature_dim,
                    device,
                )
                _, e_pos_s, _ = model.score_pairs(
                    c_a[cp_pos], c_p[cp_pos], j_a[jq], j_p[jq], pair_features=pf_e_pos
                )
                _, e_neg_s, _ = model.score_pairs(
                    c_a[cp_neg], c_p[cp_neg], j_a[jq], j_p[jq], pair_features=pf_e_neg
                )
            else:
                e_pos_s = model.score_employer_to_candidate(j_a[jq], c_p[cp_pos])
                e_neg_s = model.score_employer_to_candidate(j_a[jq], c_p[cp_neg])
        else:
            e_pos_s = torch.zeros((0,), device=device)
            e_neg_s = torch.zeros((0,), device=device)

        dir_loss, dir_c_loss, dir_e_loss = directional_pairwise_bpr_loss(
            c_pos_s, c_neg_s, e_pos_s, e_neg_s
        )

    if config.use_ssl and not config.merge_active_passive:
        ssl_loss, _, _ = dual_perspective_contrastive_loss(c_a, c_p, j_a, j_p, tau=config.tau)

    if config.pair_feature_dim:
        pair_l2_loss = model.pair_feature_l2_penalty().to(device)

    total_loss = (
        quad_loss
        + config.directional_loss_weight * dir_loss
        + (config.lambda_ssl * ssl_loss if config.use_ssl else 0.0)
        + pair_l2_loss
    )
    stats = {
        "total_loss": float(total_loss.item()),
        "quad_loss": float(quad_loss.item()),
        "directional_bpr_v1_loss": float(dir_loss.item()),
        "directional_cand_loss": float(dir_c_loss.item()),
        "directional_emp_loss": float(dir_e_loss.item()),
        "ssl_loss": float(ssl_loss.item()),
        "pair_feature_l2_loss": float(pair_l2_loss.item()),
        "n_quadruples": n_quads,
        "n_cand_pairs": n_cand_pairs,
        "n_emp_pairs": n_emp_pairs,
    }
    return total_loss, stats


def train_and_evaluate(
    *,
    split_manifest: SplitManifest,
    train_labels: list[DirectionalLabel],
    val_labels: list[DirectionalLabel],
    cand_text_by_id: dict[str, torch.Tensor],
    job_text_by_id: dict[str, torch.Tensor],
    model_config: DPGNNConfig,
    train_config: TrainConfig,
    out_dir: Path,
    eval_labels: list[DirectionalLabel] | None = None,
    eval_split: str = "validation",
    emp_shortlists: dict[str, list[str]] | None = None,
    cand_shortlists: dict[str, list[str]] | None = None,
    end_to_end_emp_pairs: list[tuple[str, str]] | None = None,
    end_to_end_cand_pairs: list[tuple[str, str]] | None = None,
    data_hashes: dict[str, str] | None = None,
    is_synthetic_fixture: bool = False,
    pair_features_by_pair: dict[tuple[str, str], torch.Tensor | list[float]] | None = None,
) -> dict:
    """Train DPGNN or TwoHeadTextComparator with strict split guards, early stopping, and eval."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_deterministic(train_config.seed)
    device = torch.device("cpu")

    target_eval_labels = val_labels if eval_labels is None else eval_labels

    # Strict training graph (ONLY train-split entities & train-split fully judged edges)
    train_cands = split_manifest.entities_in_split("profile", "train")
    train_jobs = split_manifest.entities_in_split("job", "train")
    graph = build_dual_perspective_graph(
        train_cands,
        train_jobs,
        train_labels,
        split_manifest=split_manifest,
        include_same_entity_edges=True,
    )

    # Assert zero split leakage across train labels, training graph edges, val, and eval
    assert_no_split_leakage(
        split_manifest,
        train_labels,
        val_labels,
        graph.all_interaction_pairs(),
        eval_split="validation",
    )
    if eval_labels is not None:
        assert_no_split_leakage(
            split_manifest,
            train_labels,
            eval_labels,
            graph.all_interaction_pairs(),
            eval_split=eval_split,
        )

    train_cand_text = torch.stack([cand_text_by_id[cid] for cid in graph.candidate_ids]).to(device)
    train_job_text = torch.stack([job_text_by_id[jid] for jid in graph.job_ids]).to(device)

    if train_config.model_family == "dpgnn":
        model: DPGNNModel | TwoHeadTextComparator = DPGNNModel(
            graph.num_candidates, graph.num_jobs, model_config
        ).to(device)
    elif train_config.model_family == "two_head_text":
        model = TwoHeadTextComparator(model_config).to(device)
    else:
        raise ValueError(f"Unknown model_family: {train_config.model_family!r}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.lr,
        weight_decay=train_config.weight_decay,
    )
    rng = random.Random(train_config.seed)

    # Validation shortlists default to the judged pairs in validation if not explicitly passed
    val_emp_sl: dict[str, list[str]] = {}
    val_cand_sl: dict[str, list[str]] = {}
    for lbl in val_labels:
        val_emp_sl.setdefault(lbl.job_id, []).append(lbl.profile_id)
        val_cand_sl.setdefault(lbl.profile_id, []).append(lbl.job_id)
    val_pairs = sorted({lbl.pair_key for lbl in val_labels})

    cfg_json = json.dumps(model_config.to_dict(), sort_keys=True).encode()
    cfg_hash = hashlib.sha256(cfg_json).hexdigest()[:8]
    ckpt_tag = f"{train_config.model_name}_seed{train_config.seed}_{cfg_hash}"

    best_score = -1.0
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    stale_epochs = 0
    history: list[dict] = []

    for epoch in range(1, train_config.epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss, stats = _compute_training_step_loss(
            model,
            graph,
            train_cand_text,
            train_job_text,
            train_labels,
            model_config,
            rng,
            train_config.max_neg_per_positive,
            pair_features_by_pair=pair_features_by_pair,
        )
        if loss.requires_grad:
            loss.backward()
            optimizer.step()

        # Validation early-stopping evaluation (never inspects test!)
        val_scores = _score_pairs_with_model(
            model,
            graph,
            train_cand_text,
            train_job_text,
            cand_text_by_id,
            job_text_by_id,
            val_pairs,
            model_name=train_config.model_name,
            checkpoint_id=ckpt_tag,
            split="validation",
            device=device,
            pair_features_by_pair=pair_features_by_pair,
        )
        v_emp = evaluate_direction(
            direction="employer_to_candidate",
            mode="same_shortlist_reranking",
            labels=val_labels,
            scores=val_scores,
            query_shortlists=val_emp_sl,
            query_degrees=graph.job_interaction_degree,
            model=train_config.model_name,
            checkpoint_id=ckpt_tag,
            split="validation",
        )
        v_cand = evaluate_direction(
            direction="candidate_to_job",
            mode="same_shortlist_reranking",
            labels=val_labels,
            scores=val_scores,
            query_shortlists=val_cand_sl,
            query_degrees=graph.candidate_interaction_degree,
            model=train_config.model_name,
            checkpoint_id=ckpt_tag,
            split="validation",
        )
        vals = [x for x in (v_emp.ndcg_at_10, v_cand.ndcg_at_10) if x is not None]
        sel_metric = float(sum(vals) / len(vals)) if vals else -stats["total_loss"]

        history.append(
            {
                "epoch": epoch,
                **stats,
                "val_emp_ndcg_at_10": v_emp.ndcg_at_10,
                "val_cand_ndcg_at_10": v_cand.ndcg_at_10,
                "selection_metric": sel_metric,
            }
        )
        if sel_metric > best_score + 1e-8:
            best_score = sel_metric
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= train_config.patience:
                break

    model.load_state_dict(best_state)

    # Save reproducible checkpoint
    ckpt_path = out_dir / f"{ckpt_tag}.pt"
    torch.save(
        {
            "checkpoint_id": ckpt_tag,
            "model_family": train_config.model_family,
            "model_name": train_config.model_name,
            "model_config": model_config.to_dict(),
            "train_config": train_config.to_dict(),
            "best_epoch": best_epoch,
            "best_val_selection_metric": best_score,
            "train_candidate_ids": graph.candidate_ids,
            "train_job_ids": graph.job_ids,
            "state_dict": best_state,
            "data_hashes": data_hashes or {},
            "is_synthetic_fixture": is_synthetic_fixture,
        },
        ckpt_path,
    )

    # Build evaluation pairs for same-shortlist reranking and optional end-to-end retrieval
    eff_emp_sl = emp_shortlists
    if eff_emp_sl is None:
        eff_emp_sl = {}
        for lbl in target_eval_labels:
            eff_emp_sl.setdefault(lbl.job_id, []).append(lbl.profile_id)
    eff_cand_sl = cand_shortlists
    if eff_cand_sl is None:
        eff_cand_sl = {}
        for lbl in target_eval_labels:
            eff_cand_sl.setdefault(lbl.profile_id, []).append(lbl.job_id)

    rerank_pairs = sorted(
        {(jid, pid) for jid, pids in eff_emp_sl.items() for pid in pids}
        | {(jid, pid) for pid, jids in eff_cand_sl.items() for jid in jids}
        | {lbl.pair_key for lbl in target_eval_labels}
    )
    rerank_scores = _score_pairs_with_model(
        model,
        graph,
        train_cand_text,
        train_job_text,
        cand_text_by_id,
        job_text_by_id,
        rerank_pairs,
        model_name=train_config.model_name,
        checkpoint_id=ckpt_tag,
        split=eval_split,
        device=device,
        pair_features_by_pair=pair_features_by_pair,
    )
    scores_path = write_model_scores(out_dir / f"{ckpt_tag}_scores.csv", rerank_scores)

    emp_rerank = evaluate_direction(
        direction="employer_to_candidate",
        mode="same_shortlist_reranking",
        labels=target_eval_labels,
        scores=rerank_scores,
        query_shortlists=eff_emp_sl,
        query_degrees=graph.job_interaction_degree,
        model=train_config.model_name,
        checkpoint_id=ckpt_tag,
        split=eval_split,
    )
    cand_rerank = evaluate_direction(
        direction="candidate_to_job",
        mode="same_shortlist_reranking",
        labels=target_eval_labels,
        scores=rerank_scores,
        query_shortlists=eff_cand_sl,
        query_degrees=graph.candidate_interaction_degree,
        model=train_config.model_name,
        checkpoint_id=ckpt_tag,
        split=eval_split,
    )

    emp_results: list[DirectionEvalResult] = [emp_rerank]
    cand_results: list[DirectionEvalResult] = [cand_rerank]

    if end_to_end_emp_pairs is not None:
        e2e_emp_scores = _score_pairs_with_model(
            model,
            graph,
            train_cand_text,
            train_job_text,
            cand_text_by_id,
            job_text_by_id,
            end_to_end_emp_pairs,
            model_name=train_config.model_name,
            checkpoint_id=ckpt_tag,
            split=eval_split,
            device=device,
            pair_features_by_pair=pair_features_by_pair,
        )
        emp_results.append(
            evaluate_direction(
                direction="employer_to_candidate",
                mode="end_to_end_retrieval",
                labels=target_eval_labels,
                scores=e2e_emp_scores,
                query_degrees=graph.job_interaction_degree,
                model=train_config.model_name,
                checkpoint_id=ckpt_tag,
                split=eval_split,
            )
        )

    if end_to_end_cand_pairs is not None:
        e2e_cand_scores = _score_pairs_with_model(
            model,
            graph,
            train_cand_text,
            train_job_text,
            cand_text_by_id,
            job_text_by_id,
            end_to_end_cand_pairs,
            model_name=train_config.model_name,
            checkpoint_id=ckpt_tag,
            split=eval_split,
            device=device,
            pair_features_by_pair=pair_features_by_pair,
        )
        cand_results.append(
            evaluate_direction(
                direction="candidate_to_job",
                mode="end_to_end_retrieval",
                labels=target_eval_labels,
                scores=e2e_cand_scores,
                query_degrees=graph.candidate_interaction_degree,
                model=train_config.model_name,
                checkpoint_id=ckpt_tag,
                split=eval_split,
            )
        )

    sensitivity = (
        verify_graph_sensitivity(model, graph, train_cand_text, train_job_text)
        if isinstance(model, DPGNNModel)
        else {"note": "text_only_comparator_has_no_graph_edges"}
    )

    summary = {
        "checkpoint_id": ckpt_tag,
        "checkpoint_path": str(ckpt_path.name),
        "scores_path": str(scores_path.name),
        "is_synthetic_fixture": is_synthetic_fixture,
        "model_family": train_config.model_family,
        "model_name": train_config.model_name,
        "model_config": model_config.to_dict(),
        "train_config": train_config.to_dict(),
        "best_epoch": best_epoch,
        "best_val_selection_metric": best_score,
        "graph_summary": graph.summary(),
        "graph_sensitivity": sensitivity,
        "data_hashes": data_hashes or {},
        "employer_results": [r.to_summary_dict() for r in emp_results],
        "candidate_results": [r.to_summary_dict() for r in cand_results],
        "history": history,
    }

    (out_dir / f"{ckpt_tag}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_dir / f"{ckpt_tag}_employer_table.md").write_text(
        format_direction_markdown_table(emp_results) + "\n", encoding="utf-8"
    )
    (out_dir / f"{ckpt_tag}_candidate_table.md").write_text(
        format_direction_markdown_table(cand_results) + "\n", encoding="utf-8"
    )
    return summary


def score_from_checkpoint(
    ckpt_path: Path,
    graph: DualPerspectiveGraph,
    cand_text_by_id: dict[str, torch.Tensor],
    job_text_by_id: dict[str, torch.Tensor],
    pairs: Iterable[tuple[str, str]],
    *,
    split: str,
    pair_features_by_pair: dict[tuple[str, str], torch.Tensor | list[float]] | None = None,
) -> list[ModelScoreRecord]:
    """Reload a saved checkpoint and score `(job_id, profile_id)` pairs deterministically."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    mcfg = DPGNNConfig(**payload["model_config"])
    if payload["model_family"] == "dpgnn":
        model: DPGNNModel | TwoHeadTextComparator = DPGNNModel(
            len(payload["train_candidate_ids"]),
            len(payload["train_job_ids"]),
            mcfg,
        )
    else:
        model = TwoHeadTextComparator(mcfg)
    model.load_state_dict(payload["state_dict"])
    device = torch.device("cpu")
    train_cand_text = torch.stack([cand_text_by_id[cid] for cid in graph.candidate_ids]).to(device)
    train_job_text = torch.stack([job_text_by_id[jid] for jid in graph.job_ids]).to(device)
    return _score_pairs_with_model(
        model,
        graph,
        train_cand_text,
        train_job_text,
        cand_text_by_id,
        job_text_by_id,
        list(pairs),
        model_name=payload["model_name"],
        checkpoint_id=payload["checkpoint_id"],
        split=split,
        device=device,
        pair_features_by_pair=pair_features_by_pair,
    )
