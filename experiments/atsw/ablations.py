"""ATSW ablation harness: four baselines, two stress tests, 5x5 query-grouped nested CV.

Methods (all share the same evidence gate; an unverified quote never earns credit):

* ``ATSW``                          the full piecewise formula
* ``Flat-0.5`` / ``Flat-0.7``       Baseline A: constant credit, verified non-exact non-distant
* ``Sym-FaITH``                     Baseline B: symmetric taxonomy weight (beta = 1, gamma = 1)
* ``Sym-Cosine``                    Baseline B: cosine similarity, kept only when >= 0.75
* ``Tax-Only``                      Baseline C: w_tax at beta = 0, transversal exclusion, no S_sub
* ``Learned-4DOF``                  Baseline D: theta_c2p >= theta_sib >= theta_p2c >= theta_occ in
                                    [0, 1], L2-regularized, fitted only inside nested CV
* ``ATSW-noTransversalExclusion`` / ``ATSW-noComplementDiscount``   component stress tests

Evaluation (Cawley & Talbot, JMLR 2010): outer 5 folds and inner 5 folds are grouped by QUERY
(job id), so no query crosses folds. The advance cutoff of every method, and the L2 strength of
Learned-4DOF, are chosen only inside inner folds of the outer-training queries. Pairs whose
employer label is unknown are excluded and counted; they are never treated as negatives. The
sealed ``test`` and ``historical`` splits are excluded unless explicitly requested.

Inputs (JSONL):
  labels: the shared directional-label export (``job_id, profile_id, split, employer_label``)
  pairs:  ``{"job_id", "profile_id", "resume_length": int|null,
             "candidate_skills": [{"uri","evidence_verified","verbatim_quote","reuse_level"}]|null,
             "job_requirements": [{"uri", "importance": "required"|"preferred"}]}``

    python -m experiments.atsw.ablations --labels L.jsonl --pairs P.jsonl \\
        --taxonomy package.module:factory --substitutability package.module:factory \\
        [--similarity package.module:factory] --out report.json
"""

from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from experiments.atsw.contracts import (
    UNEVALUATED,
    ATSWConfig,
    ATSWProvenance,
    checked_taxonomy,
    finite_or_none,
)
from experiments.atsw.screening_adapter import (
    CandidateSkill,
    JobRequirement,
    make_weight_fn,
    score_candidate_job_max_alignment,
)
from experiments.dpgnn_model.metrics import (
    binary_calibration_metrics,
    compute_ndcg_at_k,
    holm_bonferroni_correction,
    paired_randomization_test,
)

FROZEN_CUTOFF = 0.25  # the screening study's advance threshold (reported alongside recalibrated)
CUTOFF_GRID = tuple(round(x * 0.025, 3) for x in range(1, 40))
L2_GRID = (0.001, 0.01, 0.1, 1.0)
RELATION_ORDER = ("child_to_parent", "sibling", "parent_to_child", "occupation_related")
SYM_COSINE_TAU = 0.75


@dataclass(frozen=True)
class PairExample:
    job_id: str
    profile_id: str
    label: int
    candidate_skills: tuple[CandidateSkill, ...]
    job_requirements: tuple[JobRequirement, ...]
    resume_length: int | None = None

    @property
    def key(self) -> tuple[str, str]:
        return (self.job_id, self.profile_id)


# --------------------------------------------------------------------------------- loading
def _read_jsonl(path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_examples(labels_path, pairs_path, *, splits=("train", "validation")):
    """Join employer labels with extracted skills. Returns (examples, exclusion counts)."""
    pairs = {}
    for row in _read_jsonl(pairs_path):
        key = (str(row["job_id"]), str(row["profile_id"]))
        if key in pairs:
            raise ValueError(f"duplicate pair in skill file: {key}")
        pairs[key] = row
    excluded: Counter = Counter()
    examples, seen = [], set()
    for row in _read_jsonl(labels_path):
        key = (str(row["job_id"]), str(row["profile_id"]))
        if row["split"] not in splits:
            excluded[f"split:{row['split']}"] += 1
            continue
        label = row.get("employer_label")
        if label is None:
            excluded["employer_label_unknown"] += 1
            continue
        if isinstance(label, bool) or label not in (0, 1):
            raise ValueError(f"employer_label must be 1, 0 or null, got {label!r}")
        if key in seen:
            raise ValueError(f"duplicate labeled pair: {key}")
        seen.add(key)
        extracted = pairs.get(key)
        if extracted is None or extracted.get("candidate_skills") is None:
            excluded["skills_unavailable"] += 1
            continue
        if not extracted.get("job_requirements"):
            excluded["no_requirements"] += 1
            continue
        examples.append(
            PairExample(
                key[0],
                key[1],
                int(label),
                tuple(
                    CandidateSkill(
                        str(s["uri"]),
                        s.get("evidence_verified") is True,
                        s.get("verbatim_quote") or "",
                        tuple(s["reuse_level"])
                        if isinstance(s.get("reuse_level"), list)
                        else s.get("reuse_level"),
                    )
                    for s in extracted["candidate_skills"]
                ),
                tuple(
                    JobRequirement(str(r["uri"]), r["importance"])
                    for r in extracted["job_requirements"]
                ),
                extracted.get("resume_length"),
            )
        )
    return examples, dict(excluded)


# ---------------------------------------------------------------------- baseline weights
def _gated_weight_fn(relation_weight: Callable[[str, str], tuple[str, float]]):
    """Wrap a baseline rule with the same evidence gate and provenance record as ATSW."""

    def weight_fn(s_c, s_r, *, evidence_verified, verbatim_quote):
        if evidence_verified is not True or not (verbatim_quote or "").strip():
            return ATSWProvenance(
                s_c, s_r, "", UNEVALUATED, None, None, None, 0.0, "evidence_not_verified"
            )
        if s_c == s_r:
            relation, w = "exact", 1.0
        else:
            relation, w = relation_weight(s_c, s_r)
        w = min(1.0, max(0.0, w))
        reason = None if w > 0 else "baseline_zero"
        return ATSWProvenance(s_c, s_r, verbatim_quote, relation, None, None, None, w, reason)

    return weight_fn


def flat_weight_fn(taxonomy, omega: float, config: ATSWConfig):
    def rule(s_c, s_r):
        rel = checked_taxonomy(taxonomy, s_c, s_r, beta=config.beta)["relation_type"]
        return rel, 0.0 if rel == "distant" else omega

    return _gated_weight_fn(rule)


def sym_faith_weight_fn(taxonomy):
    def rule(s_c, s_r):
        tax = checked_taxonomy(taxonomy, s_c, s_r, beta=1.0)
        return tax["relation_type"], finite_or_none(tax["w_sym_faith"]) or 0.0

    return _gated_weight_fn(rule)


def sym_cosine_weight_fn(similarity: Callable[[str, str], float], tau: float = SYM_COSINE_TAU):
    def rule(s_c, s_r):
        cos = finite_or_none(similarity(s_c, s_r))
        return "cosine", cos if cos is not None and cos >= tau else 0.0

    return _gated_weight_fn(rule)


def tax_only_weight_fn(taxonomy):
    def rule(s_c, s_r):
        tax = checked_taxonomy(taxonomy, s_c, s_r, beta=0.0)
        rel, w = tax["relation_type"], finite_or_none(tax["w_tax"]) or 0.0
        if rel in ("distant", "oov"):
            return rel, 0.0
        if rel in ("sibling", "occupation_related") and tax["non_transversal_mask"] == 0:
            return rel, 0.0
        return rel, w

    return _gated_weight_fn(rule)


def fixed_methods(taxonomy, subst, config: ATSWConfig, similarity=None) -> dict:
    """name -> weight_fn for every method without fitted parameters."""
    methods = {
        "ATSW": make_weight_fn(taxonomy, subst, config),
        "ATSW-noTransversalExclusion": make_weight_fn(
            taxonomy, subst, replace(config, enforce_transversal_exclusion=False)
        ),
        "ATSW-noComplementDiscount": make_weight_fn(
            taxonomy, subst, replace(config, enforce_complement_discount=False)
        ),
        "Flat-0.5": flat_weight_fn(taxonomy, 0.5, config),
        "Flat-0.7": flat_weight_fn(taxonomy, 0.7, config),
        "Sym-FaITH": sym_faith_weight_fn(taxonomy),
        "Tax-Only": tax_only_weight_fn(taxonomy),
    }
    if similarity is not None:
        methods["Sym-Cosine"] = sym_cosine_weight_fn(similarity)
    return methods


def fixed_scores(examples: Sequence[PairExample], weight_fn, config: ATSWConfig) -> np.ndarray:
    out = []
    for ex in examples:
        res = score_candidate_job_max_alignment(
            ex.candidate_skills, ex.job_requirements, weight_fn, config=config
        )
        out.append(res["score"])
    return np.asarray(out, dtype=np.float64)


# ------------------------------------------------------------------------- Learned-4DOF
def learned_design(
    examples: Sequence[PairExample], taxonomy, config: ATSWConfig
) -> tuple[np.ndarray, np.ndarray]:
    """score = exact_share + X @ theta.

    Under theta_c2p >= theta_sib >= theta_p2c >= theta_occ, the max over the relations available
    for a requirement is the first present in that order, so the score is linear in theta.
    """
    exact = np.zeros(len(examples))
    x = np.zeros((len(examples), len(RELATION_ORDER)))
    for i, ex in enumerate(examples):
        reqs = {}
        for r in ex.job_requirements:
            rho = 1.0 if r.importance == "required" else 0.5
            reqs[r.uri] = max(rho, reqs.get(r.uri, 0.0))
        total = sum(reqs.values())
        for s_r, rho in reqs.items():
            relations = set()
            for s in ex.candidate_skills:
                if not (s.evidence_verified and s.verbatim_quote.strip()):
                    continue
                if s.uri == s_r:
                    relations.add("exact")
                else:
                    tax = checked_taxonomy(taxonomy, s.uri, s_r, beta=config.beta)
                    relations.add(tax["relation_type"])
            if "exact" in relations:
                exact[i] += rho / total
                continue
            for k, rel in enumerate(RELATION_ORDER):
                if rel in relations:
                    x[i, k] += rho / total
                    break
    return exact, x


def fit_learned_4dof(exact: np.ndarray, x: np.ndarray, y: np.ndarray, l2: float) -> np.ndarray:
    """L2-regularized squared error with monotonicity and [0, 1] bounds (SLSQP)."""

    def loss(theta):
        resid = exact + x @ theta - y
        return float(np.mean(resid**2) + l2 * np.sum(theta**2))

    def grad(theta):
        resid = exact + x @ theta - y
        return 2.0 * (x.T @ resid) / len(y) + 2.0 * l2 * theta

    constraints = [
        {
            "type": "ineq",
            "fun": lambda t, i=i: t[i] - t[i + 1],
            "jac": lambda t, i=i: np.eye(4)[i] - np.eye(4)[i + 1],
        }
        for i in range(3)
    ]
    res = minimize(
        loss,
        np.array([0.6, 0.5, 0.4, 0.3]),
        jac=grad,
        bounds=[(0.0, 1.0)] * 4,
        constraints=constraints,
        method="SLSQP",
        options={"ftol": 1e-12, "maxiter": 500},
    )
    if not res.success:
        raise RuntimeError(f"Learned-4DOF optimization failed: {res.message}")
    theta = np.clip(res.x, 0.0, 1.0)
    return np.minimum.accumulate(theta)  # remove solver-tolerance order violations


# ------------------------------------------------------------------------ grouped folds
def grouped_folds(query_ids: Iterable[str], k: int, seed: int) -> dict[str, int]:
    """query id -> fold. Whole queries only; folds balanced by number of pairs."""
    sizes = Counter(query_ids)
    if len(sizes) < k:
        raise ValueError(f"need at least {k} distinct queries for {k} folds, got {len(sizes)}")
    queries = sorted(sizes)
    random.Random(seed).shuffle(queries)
    queries.sort(key=lambda q: -sizes[q])
    load = [0] * k
    folds = {}
    for q in queries:
        f = min(range(k), key=lambda i: (load[i], i))
        folds[q] = f
        load[f] += sizes[q]
    return folds


def assert_no_query_leak(train_queries: Iterable[str], held_out_queries: Iterable[str]) -> None:
    shared = set(train_queries) & set(held_out_queries)
    if shared:
        raise AssertionError(f"{len(shared)} query ids cross folds")


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float | None:
    pos, neg = y == 1, y == 0
    if not pos.any() or not neg.any():
        return None
    return float((pred[pos].mean() + (~pred[neg]).mean()) / 2.0)


def select_cutoff(scores: np.ndarray, y: np.ndarray, fold_of: np.ndarray) -> float:
    """Cutoff maximising mean balanced accuracy over inner folds (ties: nearest to 0.25)."""
    best, best_value = FROZEN_CUTOFF, -1.0
    for c in CUTOFF_GRID:
        values = []
        for f in np.unique(fold_of):
            m = fold_of == f
            v = balanced_accuracy(y[m], scores[m] >= c)
            if v is not None:
                values.append(v)
        if not values:
            continue
        value = float(np.mean(values))
        closer = abs(c - FROZEN_CUTOFF) < abs(best - FROZEN_CUTOFF)
        if value > best_value + 1e-12 or (abs(value - best_value) <= 1e-12 and closer):
            best, best_value = c, value
    return best


def nested_cv(
    examples: Sequence[PairExample],
    *,
    fixed: np.ndarray | None = None,
    design: tuple[np.ndarray, np.ndarray] | None = None,
    outer_k: int = 5,
    inner_k: int = 5,
    seed: int = 295,
) -> dict:
    """Out-of-fold scores and fold-specific cutoffs for one method (fixed or Learned-4DOF)."""
    if (fixed is None) == (design is None):
        raise ValueError("pass exactly one of fixed scores or a learned design")
    queries = np.array([ex.job_id for ex in examples])
    y = np.array([ex.label for ex in examples], dtype=np.float64)
    outer = grouped_folds(queries.tolist(), outer_k, seed)
    outer_of = np.array([outer[q] for q in queries])
    scores = np.full(len(examples), np.nan)
    cutoffs = np.full(len(examples), np.nan)
    folds = []
    for f in range(outer_k):
        test = outer_of == f
        train = ~test
        assert_no_query_leak(queries[train], queries[test])
        inner = grouped_folds(queries[train].tolist(), inner_k, seed + 1000 + f)
        inner_of = np.array([inner[q] for q in queries[train]])
        for g in range(inner_k):
            assert_no_query_leak(queries[train][inner_of != g], queries[train][inner_of == g])
        info = {"fold": f, "test_queries": sorted(set(queries[test].tolist()))}
        if fixed is not None:
            inner_scores = fixed[train]
            scores[test] = fixed[test]
        else:
            exact, x = design
            e_tr, x_tr, y_tr = exact[train], x[train], y[train]
            best = None
            for l2 in L2_GRID:
                oof = np.full(len(y_tr), np.nan)
                for g in range(inner_k):
                    fit, val = inner_of != g, inner_of == g
                    theta = fit_learned_4dof(e_tr[fit], x_tr[fit], y_tr[fit], l2)
                    oof[val] = e_tr[val] + x_tr[val] @ theta
                brier = float(np.mean((oof - y_tr) ** 2))
                if best is None or brier < best[0]:
                    best = (brier, l2, oof)
            _, l2, inner_scores = best
            theta = fit_learned_4dof(e_tr, x_tr, y_tr, l2)
            scores[test] = exact[test] + x[test] @ theta
            info.update(
                l2=l2, theta=dict(zip(RELATION_ORDER, theta.round(6).tolist(), strict=True))
            )
        cutoff = select_cutoff(inner_scores, y[train], inner_of)
        cutoffs[test] = cutoff
        info["cutoff"] = cutoff
        folds.append(info)
    return {"scores": scores, "cutoffs": cutoffs, "folds": folds}


# ------------------------------------------------------------------------------ reporting
def per_query_ndcg(examples: Sequence[PairExample], scores: np.ndarray, k: int = 10) -> dict:
    grouped = defaultdict(list)
    for ex, s in zip(examples, scores, strict=True):
        grouped[ex.job_id].append((float(s), ex.profile_id, ex.label))
    out = {}
    for q, items in grouped.items():
        items.sort(key=lambda t: (-t[0], t[1]))
        rel = {pid: label for _, pid, label in items}
        if any(rel.values()):
            out[q] = compute_ndcg_at_k([pid for _, pid, _ in items], rel, k)
    return out


def _confusion(y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
    }


def resume_length_audit(examples: Sequence[PairExample], pred: np.ndarray) -> dict:
    """False-positive rate by resume-length quartile (does credit grow with longer resumes?)."""
    idx = [i for i, ex in enumerate(examples) if ex.resume_length is not None]
    if len(idx) < 4:
        return {"status": "insufficient_resume_lengths", "n": len(idx)}
    lengths = np.array([examples[i].resume_length for i in idx], dtype=float)
    edges = np.quantile(lengths, [0.25, 0.5, 0.75])
    quartile = np.searchsorted(edges, lengths, side="left")
    rows = []
    for q in range(4):
        members = [idx[j] for j in range(len(idx)) if quartile[j] == q]
        negatives = [i for i in members if examples[i].label == 0]
        fp = int(sum(bool(pred[i]) for i in negatives))
        rows.append(
            {
                "quartile": q + 1,
                "pairs": len(members),
                "negatives": len(negatives),
                "false_positives": fp,
                "false_positive_rate": fp / len(negatives) if negatives else None,
            }
        )
    return {"status": "ready", "edges": edges.tolist(), "n": len(idx), "quartiles": rows}


def evaluate_method(examples: Sequence[PairExample], cv: dict) -> dict:
    y = np.array([ex.label for ex in examples])
    scores, cutoffs = cv["scores"], cv["cutoffs"]
    pred = scores >= cutoffs
    ndcg = per_query_ndcg(examples, scores)
    clipped = np.clip(scores, 0.0, 1.0)
    return {
        "pairs": len(examples),
        "evaluable_queries": len(ndcg),
        "ndcg_at_10": float(np.mean(list(ndcg.values()))) if ndcg else None,
        "per_query_ndcg_at_10": ndcg,
        "coverage_as_probability": binary_calibration_metrics(y.tolist(), clipped.tolist()),
        "at_recalibrated_cutoff": _confusion(y, pred),
        "at_frozen_cutoff_0.25": _confusion(y, scores >= FROZEN_CUTOFF),
        "resume_length_audit": resume_length_audit(examples, pred),
        "folds": cv["folds"],
    }


def run_ablations(
    examples: Sequence[PairExample],
    taxonomy,
    subst,
    *,
    config: ATSWConfig | None = None,
    similarity=None,
    outer_k: int = 5,
    inner_k: int = 5,
    seed: int = 295,
    n_permutations: int = 10000,
) -> dict:
    cfg = config or ATSWConfig()
    results = {}
    for name, weight_fn in fixed_methods(taxonomy, subst, cfg, similarity).items():
        cv = nested_cv(
            examples,
            fixed=fixed_scores(examples, weight_fn, cfg),
            outer_k=outer_k,
            inner_k=inner_k,
            seed=seed,
        )
        results[name] = evaluate_method(examples, cv)
    cv = nested_cv(
        examples,
        design=learned_design(examples, taxonomy, cfg),
        outer_k=outer_k,
        inner_k=inner_k,
        seed=seed,
    )
    results["Learned-4DOF"] = evaluate_method(examples, cv)

    comparisons, p_values = {}, {}
    reference = results["ATSW"]["per_query_ndcg_at_10"]
    for name, res in results.items():
        if name == "ATSW":
            continue
        test = paired_randomization_test(
            reference, res["per_query_ndcg_at_10"], n_permutations=n_permutations, seed=seed
        )
        comparisons[name] = test
        if test["p_value"] is not None:
            p_values[name] = test["p_value"]
    for name, adjusted in holm_bonferroni_correction(p_values).items():
        comparisons[name]["p_value_holm"] = adjusted

    labels = Counter(ex.label for ex in examples)
    return {
        "config": cfg.to_dict(),
        "cv": {
            "outer_folds": outer_k,
            "inner_folds": inner_k,
            "grouped_by": "job_id",
            "seed": seed,
        },
        "pairs": len(examples),
        "queries": len({ex.job_id for ex in examples}),
        "label_counts": {str(k): v for k, v in sorted(labels.items())},
        "methods_not_run": []
        if similarity is not None
        else ["Sym-Cosine (no similarity provider)"],
        "results": results,
        "atsw_vs_baselines_ndcg_at_10": comparisons,
        "limitations": [
            "labels are model-panel or human judgments of text, not hiring outcomes",
            "coverage scores are not calibrated probabilities; Brier/ECE describe them as if",
            "only judged pairs are ranked, so nDCG is over the judged pool",
        ],
    }


def load_hybrid_taxonomy(esco_dir: str, counts_json: str, alpha_corpus: str = "0.5"):
    """Factory for CLI: loads ESCO v1.2.1 DAG with Djinni corpus-propagated Hybrid IC."""
    from experiments.atsw.taxonomy import EscoTaxonomyGraph

    counts = json.loads(Path(counts_json).read_text(encoding="utf-8"))
    return EscoTaxonomyGraph.from_esco_dir(
        Path(esco_dir),
        djinni_counts=counts,
        alpha_corpus=float(alpha_corpus),
    )


def _load_factory(spec: str, args: Sequence[str] = ()):
    """``package.module:attr`` or ``package.module:Class.method``, called with ``args``."""
    module, _, attr = spec.partition(":")
    if not module or not attr:
        raise ValueError(f"expected package.module:factory, got {spec!r}")
    target = importlib.import_module(module)
    for part in attr.split("."):
        target = getattr(target, part)
    return target(*args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="experiments.atsw.ablations", description="ATSW ablations")
    ap.add_argument("--labels", required=True, help="panel_directional_labels.jsonl")
    ap.add_argument("--pairs", required=True, help="per-pair skills JSONL (see module docstring)")
    ap.add_argument("--taxonomy", required=True, help="package.module:factory")
    ap.add_argument("--substitutability", required=True, help="package.module:factory")
    ap.add_argument("--similarity", help="package.module:factory returning f(s_c, s_r) -> cosine")
    ap.add_argument("--taxonomy-arg", action="append", default=[], help="factory argument")
    ap.add_argument("--substitutability-arg", action="append", default=[], help="factory argument")
    ap.add_argument("--splits", nargs="+", default=["train", "validation"])
    ap.add_argument("--tau-sub", type=float, default=0.30, help="substitutability threshold")
    ap.add_argument("--seed", type=int, default=295)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    missing = [p for p in (args.labels, args.pairs) if not Path(p).is_file()]
    if missing:
        print(f"NOT RUN: missing artifact(s): {', '.join(missing)}", file=sys.stderr)
        return 2
    try:
        taxonomy = _load_factory(args.taxonomy, args.taxonomy_arg)
        subst = _load_factory(args.substitutability, args.substitutability_arg)
        similarity = _load_factory(args.similarity) if args.similarity else None
    except (ImportError, AttributeError, ValueError, TypeError, OSError) as exc:
        print(f"NOT RUN: provider unavailable: {exc}", file=sys.stderr)
        return 2
    examples, excluded = load_examples(args.labels, args.pairs, splits=tuple(args.splits))
    cfg = ATSWConfig(tau_sub=args.tau_sub)
    try:
        report = run_ablations(
            examples, taxonomy, subst, config=cfg, similarity=similarity, seed=args.seed
        )
    except ValueError as exc:
        print(
            f"NOT RUN: {exc} (usable pairs: {len(examples)}, excluded: {excluded})", file=sys.stderr
        )
        return 2
    report["excluded"] = excluded
    report["splits"] = args.splits
    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    for name, res in report["results"].items():
        print(f"{name:30s} nDCG@10={res['ndcg_at_10']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
