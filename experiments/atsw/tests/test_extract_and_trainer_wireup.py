"""Tests for Stage-U OOV lexicon, dev pair extraction, and DPGNN trainer pair-feature wire-up."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import torch

from experiments.atsw.djinni_corpus_stats import PhraseMatcher, aliases
from experiments.atsw.extract_pairs import (
    extract_candidate_skills,
    extract_job_requirements,
    extract_pairs_jsonl,
)
from experiments.atsw.substitutability import build_index
from experiments.dpgnn_model.contracts import DirectionalLabel, SplitManifest
from experiments.dpgnn_model.models import DPGNNConfig
from experiments.dpgnn_model.trainer import TrainConfig, score_from_checkpoint, train_and_evaluate


def _mini_esco_skills() -> list[dict]:
    return [
        {
            "uri": "http://data.europa.eu/esco/skill/pg",
            "preferred_label": "PostgreSQL",
            "alt_labels": ["Postgres"],
            "reuse_level": ["sector-specific"],
            "essential_for_occupations": ["http://data.europa.eu/esco/occ/1"],
            "optional_for_occupations": [],
        },
        {
            "uri": "http://data.europa.eu/esco/skill/py",
            "preferred_label": "Python (computer programming)",
            "alt_labels": ["Python"],
            "reuse_level": ["sector-specific"],
            "essential_for_occupations": ["http://data.europa.eu/esco/occ/1"],
            "optional_for_occupations": [],
        },
    ]


def test_oov_lexicon_extends_without_overriding_esco_and_scores_in_index() -> None:
    skills = _mini_esco_skills()
    surf_esco, _ = aliases(skills, include_oov_lexicon=False)
    surf_both, _ = aliases(skills, include_oov_lexicon=True)
    assert surf_both["postgresql"] == surf_esco["postgresql"]
    assert surf_both["python"] == surf_esco["python"]
    assert surf_both["pytorch"] == "oov:pytorch"
    assert surf_both["tensorflow"] == "oov:tensorflow"

    stats = {
        "n_jobs": 20,
        "counts_by_uri": {
            "http://data.europa.eu/esco/skill/pg": 10,
            "oov:pytorch": 8,
            "oov:tensorflow": 8,
        },
        "role_counts": [
            ["http://data.europa.eu/esco/skill/pg", "backend | python", 10],
            ["oov:pytorch", "ml engineer | python", 8],
            ["oov:tensorflow", "ml engineer | python", 8],
        ],
        "pairs": [["oov:pytorch", "oov:tensorflow", 5, 1]],
    }
    occ = [
        {"uri": "http://data.europa.eu/esco/occ/1", "essential_skills": [], "optional_skills": []}
    ]
    idx = build_index(skills, occ, stats, balanced_second_order=True)
    res = idx.score_pair("oov:pytorch", "oov:tensorflow")
    assert res["s_sub"] > 0.5
    assert res["n_or"] == 5
    # Rare ESCO skill with 0 corpus count is filtered when min_corpus_count > 0
    tops = idx.top_substitutes("oov:pytorch", k=5, min_score=0.1, min_corpus_count=5)
    assert tops and tops[0][0] == "oov:tensorflow"


def test_extract_pairs_verifies_quotes_splits_and_importance(tmp_path: Path) -> None:
    skills_path = tmp_path / "skills.jsonl"
    skills = _mini_esco_skills()
    skills_path.write_text("\n".join(json.dumps(r) for r in skills) + "\n", encoding="utf-8")

    surf, _ = aliases(skills, include_oov_lexicon=True)
    matcher = PhraseMatcher(surf)

    cv_text = "Senior ML Engineer with 5 years in Python, PyTorch, and PostgreSQL databases."
    cand = extract_candidate_skills(cv_text, matcher, {r["uri"]: r["reuse_level"] for r in skills})
    by_uri = {c["uri"]: c for c in cand}
    assert "oov:pytorch" in by_uri and "http://data.europa.eu/esco/skill/pg" in by_uri
    for item in cand:
        assert item["evidence_verified"] is True
        assert item["verbatim_quote"] in cv_text

    jd_text = (
        "Requirements:\n- Strong Python and PyTorch experience.\n"
        "Nice to have:\n- Experience with Docker and TensorFlow is a plus.\n"
    )
    reqs = {r["uri"]: r["importance"] for r in extract_job_requirements(jd_text, matcher)}
    assert reqs["http://data.europa.eu/esco/skill/py"] == "required"
    assert reqs["oov:pytorch"] == "required"
    assert reqs["oov:docker"] == "preferred"
    assert reqs["oov:tensorflow"] == "preferred"

    jobs_p = tmp_path / "jobs.jsonl"
    profs_p = tmp_path / "profs.jsonl"
    pool_p = tmp_path / "pool.csv"
    out_p = tmp_path / "atsw_pairs.jsonl"
    jobs_p.write_text(
        json.dumps({"id": "j1", "Position": "ML Eng", "Long Description": jd_text}) + "\n",
        encoding="utf-8",
    )
    profs_p.write_text(
        json.dumps({"id": "p1", "CV": cv_text}) + "\n",
        encoding="utf-8",
    )
    with pool_p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["job_id", "profile_id", "split"])
        w.writerow(["j1", "p1", "train"])
        w.writerow(["j1", "p1", "test"])  # must be skipped!

    summ = extract_pairs_jsonl(
        pool_csv=pool_p,
        jobs_jsonl=jobs_p,
        profiles_jsonl=profs_p,
        skills_jsonl=skills_path,
        out_jsonl=out_p,
        include_oov_lexicon=True,
    )
    assert summ["pairs_written"] == 1
    assert summ["skipped_splits"] == 1
    rows = [json.loads(line) for line in out_p.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == 1
    assert rows[0]["resume_length"] == len(cv_text.split())


def test_trainer_trains_and_reloads_pair_feature_heads(tmp_path: Path) -> None:
    manifest = SplitManifest(
        job_splits={"j1": "train", "j2": "train", "jv1": "validation"},
        profile_splits={"p1": "train", "p2": "train", "pv1": "validation"},
        job_dup_groups={"j1": "g1", "j2": "g2", "jv1": "g3"},
        profile_dup_groups={"p1": "c1", "p2": "c2", "pv1": "c3"},
    )
    train_labels = [
        DirectionalLabel("j1", "p1", "train", 1, 1),
        DirectionalLabel("j1", "p2", "train", 0, 0),
        DirectionalLabel("j2", "p1", "train", 0, 0),
        DirectionalLabel("j2", "p2", "train", 1, 1),
    ]
    val_labels = [
        DirectionalLabel("jv1", "pv1", "validation", 1, 1),
        DirectionalLabel("jv1", "p2", "validation", 0, 0),
    ]
    g = torch.Generator().manual_seed(7)
    cand_text = {pid: torch.randn(16, generator=g) for pid in ("p1", "p2", "pv1")}
    job_text = {jid: torch.randn(16, generator=g) for jid in ("j1", "j2", "jv1")}
    pf_map = {
        ("j1", "p1"): [1.0, 0.2, 0.5, 1.0, 0.0],
        ("j1", "p2"): [0.0, 0.0, 0.0, 0.0, 1.0],
        ("j2", "p1"): [0.0, 0.0, 0.0, 0.0, 1.0],
        ("j2", "p2"): [1.0, 0.3, 0.5, 1.0, 0.0],
        ("jv1", "pv1"): [0.9, 0.1, 0.5, 1.0, 0.1],
        ("jv1", "p2"): [0.1, 0.0, 0.0, 0.0, 0.9],
    }

    mcfg = DPGNNConfig(
        text_dim=16, text_proj_dim=8, pref_dim=8, pair_feature_dim=5, pair_feature_l2=0.05
    )
    tcfg = TrainConfig(
        seed=295, epochs=6, patience=6, model_family="dpgnn", model_name="dpgnn_atsw"
    )
    summ = train_and_evaluate(
        split_manifest=manifest,
        train_labels=train_labels,
        val_labels=val_labels,
        cand_text_by_id=cand_text,
        job_text_by_id=job_text,
        model_config=mcfg,
        train_config=tcfg,
        out_dir=tmp_path,
        pair_features_by_pair=pf_map,
        is_synthetic_fixture=True,
    )
    assert summ["history"][-1]["pair_feature_l2_loss"] > 0.0
    ckpt = tmp_path / summ["checkpoint_path"]
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert float(payload["state_dict"]["emp_pair_head.weight"].abs().sum()) > 0.0

    from experiments.dpgnn_model.graph import build_dual_perspective_graph

    graph = build_dual_perspective_graph(["p1", "p2"], ["j1", "j2"], train_labels)
    recs = score_from_checkpoint(
        ckpt,
        graph,
        cand_text,
        job_text,
        [("jv1", "pv1"), ("jv1", "p2")],
        split="validation",
        pair_features_by_pair=pf_map,
    )
    assert len(recs) == 2
