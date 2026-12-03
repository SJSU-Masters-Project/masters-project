"""Separate employer-to-candidate and candidate-to-job ranking evaluation.

Separates:
- `same_shortlist_reranking`: reranks the exact shared shortlist per query (from Agent 1's pool)
- `end_to_end_retrieval`: evaluates over the full candidate/job retrieval pool, capturing misses

Explicitly distinguishes:
- `ndcg@10` (primary metric)
- `recall_of_judged_positives@K` (never mislabeled as full-corpus recall)
- `topk_judgment_coverage@K`
- `total_queries`, `queries_with_judgments`, `evaluable_queries_with_positive`,
  and `queries_without_positive`
- Degree-stratified breakdowns (explicitly isolating graph degree == 0 isolates)
- Query-level paired bootstrap confidence intervals
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from experiments.dpgnn_model.contracts import (
    ALLOWED_DIRECTIONS,
    DirectionalLabel,
    ModelScoreRecord,
    RetrievalRecord,
)


def _dcg(relevances: Sequence[int], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            total += float(rel) / math.log2(idx + 1.0)
    return total


def compute_ndcg_at_k(ranked_targets: Sequence[str], rel_map: dict[str, int], k: int) -> float:
    """Compute nDCG@k over a ranked target list using known binary relevances (unjudged -> 0)."""
    rels = [rel_map.get(tid, 0) for tid in ranked_targets[:k]]
    dcg = _dcg(rels, k)
    n_pos = sum(1 for v in rel_map.values() if v > 0)
    if n_pos == 0:
        return float("nan")
    ideal_rels = [1] * min(k, n_pos)
    idcg = _dcg(ideal_rels, k)
    return dcg / idcg if idcg > 0 else 0.0


def compute_recall_of_judged_positives_at_k(
    ranked_targets: Sequence[str],
    rel_map: dict[str, int],
    k: int,
) -> float:
    """Fraction of known judged positives for this query appearing in top-k."""
    positives = {tid for tid, v in rel_map.items() if v > 0}
    if not positives:
        return float("nan")
    hits = sum(1 for tid in ranked_targets[:k] if tid in positives)
    return hits / len(positives)


def compute_topk_judgment_coverage(
    ranked_targets: Sequence[str],
    rel_map: dict[str, int],
    k: int,
) -> float:
    """Fraction of top-k ranked targets that have a non-null judgment (0 or 1)."""
    top = ranked_targets[:k]
    if not top:
        return 0.0
    judged = sum(1 for tid in top if tid in rel_map)
    return judged / len(top)


def compute_mrr(ranked_targets: Sequence[str], rel_map: dict[str, int]) -> float:
    """Reciprocal rank of the first judged positive (0.0 if none retrieved)."""
    if not any(v > 0 for v in rel_map.values()):
        return float("nan")
    for idx, tid in enumerate(ranked_targets, start=1):
        if rel_map.get(tid, 0) > 0:
            return 1.0 / idx
    return 0.0


@dataclass
class DirectionEvalResult:
    direction: str
    mode: str  # "same_shortlist_reranking" or "end_to_end_retrieval"
    model: str
    checkpoint_id: str
    split: str
    total_queries: int
    queries_with_judgments: int
    evaluable_queries_with_positive: int
    queries_without_positive: int
    ndcg_at_10: float | None
    ndcg_at_5: float | None
    ndcg_at_20: float | None
    recall_of_judged_positives_at_10: float | None
    recall_of_judged_positives_at_50: float | None
    recall_of_judged_positives_at_100: float | None
    topk_judgment_coverage_at_10: float | None
    mrr: float | None
    retrieved_judged_positive_rate: float | None
    per_query_ndcg_at_10: dict[str, float]
    by_degree_group: dict[str, dict]

    def to_summary_dict(self) -> dict:
        return {
            "direction": self.direction,
            "mode": self.mode,
            "model": self.model,
            "checkpoint_id": self.checkpoint_id,
            "split": self.split,
            "total_queries": self.total_queries,
            "queries_with_judgments": self.queries_with_judgments,
            "evaluable_queries_with_positive": self.evaluable_queries_with_positive,
            "queries_without_positive": self.queries_without_positive,
            "ndcg_at_10": self.ndcg_at_10,
            "ndcg_at_5": self.ndcg_at_5,
            "ndcg_at_20": self.ndcg_at_20,
            "recall_of_judged_positives_at_10": self.recall_of_judged_positives_at_10,
            "recall_of_judged_positives_at_50": self.recall_of_judged_positives_at_50,
            "recall_of_judged_positives_at_100": self.recall_of_judged_positives_at_100,
            "topk_judgment_coverage_at_10": self.topk_judgment_coverage_at_10,
            "mrr": self.mrr,
            "retrieved_judged_positive_rate": self.retrieved_judged_positive_rate,
            "by_degree_group": self.by_degree_group,
        }


def _mean_or_none(vals: list[float]) -> float | None:
    clean = [v for v in vals if not math.isnan(v)]
    return float(sum(clean) / len(clean)) if clean else None


def build_shortlists_from_retrieval(
    retrieval_records: Iterable[RetrievalRecord],
    *,
    direction: str,
    split: str | None = None,
    methods: set[str] | None = None,
    max_per_query: int | None = None,
) -> dict[str, list[str]]:
    """Build per-query deduplicated target shortlists from Agent 1 retrieval runs."""
    if direction not in ALLOWED_DIRECTIONS:
        raise ValueError(f"Invalid direction: {direction!r}")
    grouped: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for rec in retrieval_records:
        if rec.direction != direction:
            continue
        if split is not None and rec.split != split:
            continue
        if methods is not None and rec.method not in methods:
            continue
        grouped[rec.query_id].append((rec.rank, rec.target_id))

    shortlists: dict[str, list[str]] = {}
    for qid, items in grouped.items():
        items.sort(key=lambda x: (x[0], x[1]))
        deduped: list[str] = []
        seen: set[str] = set()
        for _, tid in items:
            if tid not in seen:
                seen.add(tid)
                deduped.append(tid)
                if max_per_query is not None and len(deduped) >= max_per_query:
                    break
        shortlists[qid] = deduped
    return shortlists


def evaluate_direction(
    *,
    direction: str,
    mode: str,
    labels: Iterable[DirectionalLabel],
    scores: Iterable[ModelScoreRecord],
    query_shortlists: dict[str, Sequence[str]] | None = None,
    query_degrees: dict[str, int] | None = None,
    model: str = "",
    checkpoint_id: str = "",
    split: str = "",
) -> DirectionEvalResult:
    """Evaluate rankings for a single direction (`employer_to_candidate` or `candidate_to_job`).

    - In `same_shortlist_reranking` mode, `query_shortlists` MUST be supplied; each query is
      ranked strictly over its shared shortlist so every compared model reranks the exact same
      candidate set. Targets missing a score for a query are ordered last deterministically.
    - In `end_to_end_retrieval` mode, each query's ranked list is built from all scored targets
      for that query (e.g., full corpus or retrieval output), explicitly measuring retrieval misses
      against ALL judged positives for that query (even those not retrieved!).
    """
    if direction not in ALLOWED_DIRECTIONS:
        raise ValueError(f"Invalid direction: {direction!r}")
    if mode not in {"same_shortlist_reranking", "end_to_end_retrieval"}:
        raise ValueError(f"Invalid evaluation mode: {mode!r}")
    if mode == "same_shortlist_reranking" and query_shortlists is None:
        raise ValueError("same_shortlist_reranking requires explicit query_shortlists")

    # Map query_id -> {target_id: 0|1}, preserving unknown (None) as absent (unjudged).
    judged_by_query: dict[str, dict[str, int]] = defaultdict(dict)
    for lbl in labels:
        if split and lbl.split != split:
            continue
        if direction == "employer_to_candidate":
            qid, tid, val = lbl.job_id, lbl.profile_id, lbl.employer_label
        else:
            qid, tid, val = lbl.profile_id, lbl.job_id, lbl.candidate_label
        if val is not None:
            judged_by_query[qid][tid] = int(val)

    # Map query_id -> {target_id: score}
    scores_by_query: dict[str, dict[str, float]] = defaultdict(dict)
    inferred_model = model
    inferred_ckpt = checkpoint_id
    for rec in scores:
        if split and rec.split != split:
            continue
        if not inferred_model:
            inferred_model = rec.model
        if not inferred_ckpt:
            inferred_ckpt = rec.checkpoint_id
        if direction == "employer_to_candidate":
            qid, tid, sc = rec.job_id, rec.profile_id, rec.employer_score
        else:
            qid, tid, sc = rec.profile_id, rec.job_id, rec.candidate_score
        if sc is not None and math.isfinite(sc):
            scores_by_query[qid][tid] = float(sc)

    if query_shortlists is not None:
        all_queries = sorted(set(query_shortlists.keys()) | set(judged_by_query.keys()))
    else:
        all_queries = sorted(set(judged_by_query.keys()) | set(scores_by_query.keys()))

    ndcg10_list: list[float] = []
    ndcg5_list: list[float] = []
    ndcg20_list: list[float] = []
    rec10_list: list[float] = []
    rec50_list: list[float] = []
    rec100_list: list[float] = []
    cov10_list: list[float] = []
    mrr_list: list[float] = []
    retrieved_pos_rates: list[float] = []
    per_query_ndcg10: dict[str, float] = {}

    queries_with_judgments = 0
    evaluable_with_pos = 0
    without_pos = 0

    degree_buckets: dict[str, list[dict]] = defaultdict(list)

    for qid in all_queries:
        rel_map = judged_by_query.get(qid, {})
        q_scores = scores_by_query.get(qid, {})

        if mode == "same_shortlist_reranking":
            assert query_shortlists is not None
            pool = list(query_shortlists.get(qid, []))
            ranked = sorted(
                pool,
                key=lambda tid: (0 if tid in q_scores else 1, -q_scores.get(tid, 0.0), tid),
            )
            # In reranking mode, evaluate against the judgments present inside the shortlist
            eval_rel_map = {tid: v for tid, v in rel_map.items() if tid in set(pool)}
        else:
            # End-to-end retrieval: rank all targets produced by the system, judge against ALL
            # known judgments for this query (so unretrieved positives count as retrieval misses!)
            ranked = sorted(q_scores.keys(), key=lambda tid: (-q_scores[tid], tid))
            eval_rel_map = rel_map

        if eval_rel_map:
            queries_with_judgments += 1
        cov10 = compute_topk_judgment_coverage(ranked, eval_rel_map, 10)
        if eval_rel_map:
            cov10_list.append(cov10)

        positives = {tid for tid, v in eval_rel_map.items() if v > 0}
        if not positives:
            without_pos += 1
            continue

        evaluable_with_pos += 1
        n10 = compute_ndcg_at_k(ranked, eval_rel_map, 10)
        n5 = compute_ndcg_at_k(ranked, eval_rel_map, 5)
        n20 = compute_ndcg_at_k(ranked, eval_rel_map, 20)
        r10 = compute_recall_of_judged_positives_at_k(ranked, eval_rel_map, 10)
        r50 = compute_recall_of_judged_positives_at_k(ranked, eval_rel_map, 50)
        r100 = compute_recall_of_judged_positives_at_k(ranked, eval_rel_map, 100)
        mrr = compute_mrr(ranked, eval_rel_map)
        ranked_set = set(ranked)
        ret_rate = sum(1 for p in positives if p in ranked_set) / len(positives)

        ndcg10_list.append(n10)
        ndcg5_list.append(n5)
        ndcg20_list.append(n20)
        rec10_list.append(r10)
        rec50_list.append(r50)
        rec100_list.append(r100)
        mrr_list.append(mrr)
        retrieved_pos_rates.append(ret_rate)
        per_query_ndcg10[qid] = n10

        deg = query_degrees.get(qid, 0) if query_degrees is not None else 0
        bucket = "degree_0_isolate" if deg == 0 else "degree_gt_0_connected"
        degree_buckets[bucket].append(
            {
                "ndcg_at_10": n10,
                "recall_of_judged_positives_at_10": r10,
                "topk_judgment_coverage_at_10": cov10,
            }
        )

    by_degree_summary: dict[str, dict] = {}
    for bucket, rows in sorted(degree_buckets.items()):
        by_degree_summary[bucket] = {
            "evaluable_queries": len(rows),
            "ndcg_at_10": _mean_or_none([r["ndcg_at_10"] for r in rows]),
            "recall_of_judged_positives_at_10": _mean_or_none(
                [r["recall_of_judged_positives_at_10"] for r in rows]
            ),
            "topk_judgment_coverage_at_10": _mean_or_none(
                [r["topk_judgment_coverage_at_10"] for r in rows]
            ),
        }

    return DirectionEvalResult(
        direction=direction,
        mode=mode,
        model=inferred_model,
        checkpoint_id=inferred_ckpt,
        split=split,
        total_queries=len(all_queries),
        queries_with_judgments=queries_with_judgments,
        evaluable_queries_with_positive=evaluable_with_pos,
        queries_without_positive=without_pos,
        ndcg_at_10=_mean_or_none(ndcg10_list),
        ndcg_at_5=_mean_or_none(ndcg5_list),
        ndcg_at_20=_mean_or_none(ndcg20_list),
        recall_of_judged_positives_at_10=_mean_or_none(rec10_list),
        recall_of_judged_positives_at_50=_mean_or_none(rec50_list),
        recall_of_judged_positives_at_100=_mean_or_none(rec100_list),
        topk_judgment_coverage_at_10=_mean_or_none(cov10_list),
        mrr=_mean_or_none(mrr_list),
        retrieved_judged_positive_rate=_mean_or_none(retrieved_pos_rates),
        per_query_ndcg_at_10=per_query_ndcg10,
        by_degree_group=by_degree_summary,
    )


def paired_bootstrap_ci(
    per_query_a: dict[str, float],
    per_query_b: dict[str, float],
    *,
    n_boot: int = 1000,
    seed: int = 295,
    alpha: float = 0.05,
) -> dict:
    """Query-level paired bootstrap CI for mean(A - B) over shared evaluable queries."""
    shared = sorted(set(per_query_a.keys()) & set(per_query_b.keys()))
    if not shared:
        return {
            "n_shared_queries": 0,
            "mean_diff": None,
            "ci_low": None,
            "ci_high": None,
            "excludes_zero": False,
        }
    diffs = np.array([per_query_a[q] - per_query_b[q] for q in shared], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot_means = diffs[idx].mean(axis=1)
    low = float(np.quantile(boot_means, alpha / 2.0))
    high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    mean_diff = float(diffs.mean())
    return {
        "n_shared_queries": len(shared),
        "mean_diff": mean_diff,
        "ci_low": low,
        "ci_high": high,
        "excludes_zero": bool(low > 0.0 or high < 0.0),
    }


def format_direction_markdown_table(results: Sequence[DirectionEvalResult]) -> str:
    """Render a clean Markdown results table for one direction."""
    header = (
        "| Model | Mode | Queries (eval/total) | nDCG@10 | Recall(judged pos)@10 | "
        "Top-10 Coverage | MRR |"
    )
    sep = "|---|---|---:|---:|---:|---:|---:|"
    lines = [header, sep]

    def _fmt(v: float | None) -> str:
        return "N/A" if v is None else f"{v:.4f}"

    for r in results:
        lines.append(
            f"| {r.model} | {r.mode} | "
            f"{r.evaluable_queries_with_positive}/{r.total_queries} | "
            f"{_fmt(r.ndcg_at_10)} | {_fmt(r.recall_of_judged_positives_at_10)} | "
            f"{_fmt(r.topk_judgment_coverage_at_10)} | {_fmt(r.mrr)} |"
        )
    return "\n".join(lines)
