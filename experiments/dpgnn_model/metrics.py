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


# ------------------------------------------------------------------ incomplete judgments
def condensed_ndcg_at_k(relevances: Sequence[int | None], k: int = 10) -> float:
    """nDCG@k on the condensed list (Sakai, SIGIR 2007).

    ``relevances`` is the system ranking, one entry per ranked item: 1/0 (or a graded gain) when
    judged, ``None`` when unjudged. Unjudged items are REMOVED before ranking, never scored as
    non-relevant. The ideal ranking uses all judged items in the list. NaN without a positive.
    """
    judged = [int(r) for r in relevances if r is not None]
    ideal = sorted(judged, reverse=True)
    idcg = _dcg(ideal, k)
    if idcg <= 0:
        return float("nan")
    return _dcg(judged, k) / idcg


def bpref_score(relevances: Sequence[int | None]) -> float:
    """bpref (Buckley & Voorhees, SIGIR 2004), trec_eval form, over judged items only.

    1/R * sum over relevant r of (1 - min(n_r, R) / min(R, N)), where n_r counts judged
    non-relevant items ranked above r, R and N are the judged relevant and non-relevant counts
    in the list. With N = 0 every relevant item contributes 1. NaN when R = 0.
    """
    judged = [r for r in relevances if r is not None]
    n_rel = sum(1 for r in judged if r > 0)
    n_non = len(judged) - n_rel
    if n_rel == 0:
        return float("nan")
    total, above = 0.0, 0
    for r in judged:
        if r > 0:
            total += 1.0 if n_non == 0 else 1.0 - min(above, n_rel) / min(n_rel, n_non)
        else:
            above += 1
    return total / n_rel


# ------------------------------------------------------------------------- significance
def paired_randomization_test(
    scores_a,
    scores_b,
    n_permutations: int = 10000,
    seed: int = 295,
) -> dict:
    """Two-sided query-level paired randomization (sign-flip) test (Smucker et al., CIKM 2007).

    Inputs are either ``{query_id: value}`` mappings (shared queries are paired) or equal-length
    sequences. Queries where either value is NaN/None are dropped and counted. When all 2^n sign
    assignments fit within ``n_permutations`` the test is exact (full enumeration); otherwise it
    is Monte Carlo with the add-one estimate (Phipson & Smyth, 2010).
    """
    if isinstance(scores_a, dict) != isinstance(scores_b, dict):
        raise ValueError("scores_a and scores_b must both be mappings or both be sequences")
    if isinstance(scores_a, dict):
        keys = sorted(set(scores_a) & set(scores_b))
        a, b = [scores_a[q] for q in keys], [scores_b[q] for q in keys]
    else:
        a, b = list(scores_a), list(scores_b)
        if len(a) != len(b):
            raise ValueError("paired sequences must have equal length")
    pairs = [
        (float(x), float(y))
        for x, y in zip(a, b, strict=True)
        if x is not None and y is not None and not (math.isnan(x) or math.isnan(y))
    ]
    dropped = len(a) - len(pairs)
    n = len(pairs)
    if n == 0:
        return {
            "n_queries": 0,
            "n_dropped": dropped,
            "mean_diff": None,
            "p_value": None,
            "method": "no_queries",
            "n_permutations": 0,
        }
    diffs = np.array([x - y for x, y in pairs], dtype=np.float64)
    observed = abs(diffs.mean())
    tol = 1e-12
    if n < 63 and 2**n <= n_permutations:
        total = 2**n
        bits = (np.arange(total, dtype=np.int64)[:, None] >> np.arange(n)) & 1
        means = ((1 - 2 * bits) * diffs).mean(axis=1)
        p_value = float(np.sum(np.abs(means) >= observed - tol) / total)
        method, used = "exact_enumeration", total
    else:
        rng = np.random.default_rng(seed)
        hits, remaining = 0, n_permutations
        while remaining:
            size = min(remaining, 4096)
            signs = rng.integers(0, 2, size=(size, n)) * 2 - 1
            hits += int(np.sum(np.abs((signs * diffs).mean(axis=1)) >= observed - tol))
            remaining -= size
        p_value = float((hits + 1) / (n_permutations + 1))
        method, used = "monte_carlo", n_permutations
    return {
        "n_queries": n,
        "n_dropped": dropped,
        "mean_diff": float(diffs.mean()),
        "p_value": p_value,
        "method": method,
        "n_permutations": used,
    }


def holm_bonferroni_correction(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1) keyed like the input."""
    for name, p in p_values.items():
        if p is None or math.isnan(p) or not 0.0 <= p <= 1.0:
            raise ValueError(f"p-value for {name!r} must be in [0, 1], got {p!r}")
    ordered = sorted(p_values.items(), key=lambda kv: (kv[1], kv[0]))
    m, running, out = len(ordered), 0.0, {}
    for rank, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (m - rank) * p))
        out[name] = running
    return {name: out[name] for name in p_values}


# -------------------------------------------------------------------- binary calibration
def binary_calibration_metrics(y_true: Sequence, y_prob: Sequence, n_bins: int = 10) -> dict:
    """PR-AUC (average precision), precision at recall 0.80/0.90, Brier score and ECE.

    Pairs whose label is ``None`` (unknown) are excluded and counted, never treated as 0.
    Probabilities must lie in [0, 1]. Tied scores are processed as one threshold. ECE uses
    equal-width bins. PR metrics are ``None`` when there is no positive.
    """
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have equal length")
    if n_bins < 1:
        raise ValueError("n_bins must be positive")
    kept = [(t, p) for t, p in zip(y_true, y_prob, strict=True) if t is not None]
    excluded = len(y_true) - len(kept)
    empty = {
        "n": len(kept),
        "n_positive": 0,
        "n_unknown_excluded": excluded,
        "pr_auc": None,
        "precision_at_recall_80": None,
        "precision_at_recall_90": None,
        "brier_score": None,
        "ece": None,
    }
    if not kept:
        return empty
    y = np.array([t for t, _ in kept], dtype=np.float64)
    p = np.array([q for _, q in kept], dtype=np.float64)
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("labels must be 0, 1 or None")
    if not np.isfinite(p).all() or p.min() < 0.0 or p.max() > 1.0:
        raise ValueError("probabilities must be finite and within [0, 1]")
    brier = float(np.mean((p - y) ** 2))
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(float(y[m].mean()) - float(p[m].mean()))
    out = dict(empty, brier_score=brier, ece=float(ece), n_positive=int(y.sum()))
    if y.sum() == 0:
        return out
    order = np.argsort(-p, kind="stable")
    y_s, p_s = y[order], p[order]
    last = np.r_[p_s[1:] != p_s[:-1], True]  # last index of each tied-score group
    tp = np.cumsum(y_s)[last]
    seen = np.arange(1, len(y_s) + 1)[last]
    precision = tp / seen
    recall = tp / y.sum()
    out["pr_auc"] = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    for key, level in (("precision_at_recall_80", 0.8), ("precision_at_recall_90", 0.9)):
        reached = recall >= level - 1e-12
        out[key] = float(precision[reached].max()) if reached.any() else None
    return out
