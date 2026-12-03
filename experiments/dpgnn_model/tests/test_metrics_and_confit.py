"""Tests for separate two-direction evaluation, rerank vs retrieval modes, and ConFit v2 adapter."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from experiments.dpgnn_model.confit_adapter import (
    export_common_split_for_confit,
    ingest_confit_scores_csv,
    inventory_local_confit_artifacts,
)
from experiments.dpgnn_model.contracts import (
    DirectionalLabel,
    ModelScoreRecord,
    SplitManifest,
)
from experiments.dpgnn_model.metrics import (
    evaluate_direction,
    format_direction_markdown_table,
    paired_bootstrap_ci,
)


def test_separate_employer_and_candidate_metrics_and_rerank_vs_end_to_end():
    labels = [
        # Job j0 has 2 judged positives (c0, c2) and 1 negative (c1)
        DirectionalLabel("j0", "c0", "validation", candidate_label=0, employer_label=1),
        DirectionalLabel("j0", "c1", "validation", candidate_label=1, employer_label=0),
        DirectionalLabel("j0", "c2", "validation", candidate_label=1, employer_label=1),
        # Job j1 has NO judged positive (employer_label=0 only) -> excluded from nDCG mean!
        DirectionalLabel("j1", "c0", "validation", candidate_label=1, employer_label=0),
    ]
    # Shortlist for j0 contains ONLY [c0, c1] (misses c2!), plus unjudged c3
    emp_shortlists = {"j0": ["c0", "c1", "c3"], "j1": ["c0"]}
    # Scores rank c0 > c1 > c3 for j0 (and c2 is NOT retrieved in scores!)
    scores = [
        ModelScoreRecord("j0", "c0", 0.1, 0.9, "m", "ck", "validation"),
        ModelScoreRecord("j0", "c1", 0.9, 0.5, "m", "ck", "validation"),
        ModelScoreRecord("j0", "c3", 0.2, 0.1, "m", "ck", "validation"),
        ModelScoreRecord("j1", "c0", 0.8, 0.3, "m", "ck", "validation"),
    ]

    # 1. Same-shortlist reranking for employer: c0 is the only positive in shortlist & ranked #1!
    emp_rerank = evaluate_direction(
        direction="employer_to_candidate",
        mode="same_shortlist_reranking",
        labels=labels,
        scores=scores,
        query_shortlists=emp_shortlists,
        query_degrees={"j0": 0, "j1": 2},
        split="validation",
    )
    assert emp_rerank.total_queries == 2
    assert emp_rerank.evaluable_queries_with_positive == 1
    assert emp_rerank.queries_without_positive == 1
    assert emp_rerank.ndcg_at_10 == pytest.approx(1.0)
    assert emp_rerank.recall_of_judged_positives_at_10 == pytest.approx(1.0)
    # Coverage for j0: 2 judged out of 3 ranked = 2/3; j1: 1/1 = 1.0 -> mean 5/6
    assert emp_rerank.topk_judgment_coverage_at_10 == pytest.approx((2.0 / 3.0 + 1.0) / 2.0)
    assert "degree_0_isolate" in emp_rerank.by_degree_group

    # 2. End-to-end retrieval for employer: c2 is a judged positive NOT retrieved -> recall = 0.5!
    emp_e2e = evaluate_direction(
        direction="employer_to_candidate",
        mode="end_to_end_retrieval",
        labels=labels,
        scores=scores,
        split="validation",
    )
    assert emp_e2e.recall_of_judged_positives_at_10 == pytest.approx(0.5)
    assert emp_e2e.retrieved_judged_positive_rate == pytest.approx(0.5)
    assert emp_e2e.ndcg_at_10 < emp_rerank.ndcg_at_10

    # 3. Candidate-to-job direction uses candidate_label & candidate_score independently!
    cand_sl = {"c0": ["j0", "j1"], "c1": ["j0"]}
    cand_rerank = evaluate_direction(
        direction="candidate_to_job",
        mode="same_shortlist_reranking",
        labels=labels,
        scores=scores,
        query_shortlists=cand_sl,
        split="validation",
    )
    # c0 prefers j1 (score 0.8 > 0.1, label 1 vs 0 -> nDCG=1.0); c1 prefers j0 (label 1 -> nDCG=1.0)
    assert cand_rerank.evaluable_queries_with_positive == 2
    assert cand_rerank.ndcg_at_10 == pytest.approx(1.0)

    # Bootstrap CI and markdown formatting
    ci = paired_bootstrap_ci({"q1": 0.9, "q2": 0.8}, {"q1": 0.4, "q2": 0.3}, n_boot=200, seed=295)
    assert ci["mean_diff"] == pytest.approx(0.5)
    assert ci["excludes_zero"] is True
    md = format_direction_markdown_table([emp_rerank, emp_e2e])
    assert "Recall(judged pos)@10" in md and "same_shortlist_reranking" in md


def test_confit_v2_adapter_ingest_win_guard_and_common_split_export(tmp_path: Path):
    # 1. Ingestion with cv_id -> profile_id normalization and smoke vs matched_full guard
    scores_csv = tmp_path / "confit_scores.csv"
    with scores_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["job_id", "cv_id", "score"])
        w.writerow(["j0", "c0", "0.75"])
        w.writerow(["j0", "c1", "0.25"])

    recs_smoke, meta_smoke = ingest_confit_scores_csv(
        scores_csv,
        split="validation",
        checkpoint_id="confit_smoke_ep1",
        run_kind="smoke",
        hyre_enabled=True,
        ruhm_enabled=False,
        direction="employer_to_candidate",
    )
    assert len(recs_smoke) == 2
    assert recs_smoke[0].profile_id == "c0"
    assert recs_smoke[0].employer_score == pytest.approx(0.75)
    assert recs_smoke[0].candidate_score is None
    assert meta_smoke.eligible_for_head_to_head_win is False

    _, meta_full = ingest_confit_scores_csv(
        scores_csv,
        split="validation",
        checkpoint_id="confit_full_stage2",
        run_kind="matched_full",
        hyre_enabled=True,
        ruhm_enabled=True,
        direction="employer_to_candidate",
    )
    assert meta_full.eligible_for_head_to_head_win is True

    # 2. Common-split export masks unknowns and excludes historical
    manifest = SplitManifest(
        job_splits={"j_tr": "train", "j_va": "validation", "j_hist": "historical"},
        profile_splits={"c_tr": "train", "c_va": "validation"},
        job_dup_groups={"j_tr": "g1", "j_va": "g2", "j_hist": "g3"},
        profile_dup_groups={"c_tr": "p1", "c_va": "p2"},
    )
    labels = [
        DirectionalLabel("j_tr", "c_tr", "train", candidate_label=1, employer_label=1),
        DirectionalLabel("j_tr", "c_va", "validation", candidate_label=1, employer_label=None),
        DirectionalLabel("j_va", "c_va", "validation", candidate_label=0, employer_label=1),
        DirectionalLabel("j_hist", "c_tr", "historical", candidate_label=None, employer_label=1),
    ]
    export_dir = tmp_path / "confit_common"
    exp = export_common_split_for_confit(
        split_manifest=manifest,
        directional_labels=labels,
        jobs_text={"j_tr": "Python role", "j_va": "ML role", "j_hist": "Old"},
        profiles_text={"c_tr": "Python CV", "c_va": "ML CV"},
        out_dir=export_dir,
        direction="employer_to_candidate",
    )
    assert exp["train_pairs"] == 1
    assert exp["validation_pairs"] == 1
    assert exp["skipped_unknown_pairs"] == 1
    assert exp["skipped_historical_pairs"] == 1
    assert (export_dir / "all_jd.csv").is_file()
    assert (export_dir / "valid_rank_job.json").is_file()
    vrj = json.loads((export_dir / "valid_rank_job.json").read_text(encoding="utf-8"))
    assert vrj["j_va"]["user_ids"] == ["c_va"]

    # 3. Inventory handles arbitrary root cleanly
    inv = inventory_local_confit_artifacts(tmp_path)
    assert inv["historical_smoke_reference"]["ruhm_enabled"] is False
    assert inv["matched_full_run_present"] is False
