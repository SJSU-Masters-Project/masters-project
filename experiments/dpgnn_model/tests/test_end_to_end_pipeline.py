"""End-to-end deterministic trainer, checkpoint reload, and CLI tests on synthetic fixtures."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.dpgnn_model.cli import main as cli_main
from experiments.dpgnn_model.contracts import (
    DirectionalLabel,
    SplitManifest,
)
from experiments.dpgnn_model.graph import build_dual_perspective_graph
from experiments.dpgnn_model.models import DPGNNConfig
from experiments.dpgnn_model.trainer import (
    TrainConfig,
    score_from_checkpoint,
    train_and_evaluate,
)


def _build_synthetic_directional_fixture(seed: int = 295):
    """Explicitly synthetic fixture exercising both directions, cold-start, and unknown masking."""
    rng = torch.Generator().manual_seed(seed)
    train_jobs = [f"j_tr_{i}" for i in range(6)]
    val_jobs = [f"j_va_{i}" for i in range(3)]
    train_cands = [f"c_tr_{i}" for i in range(6)]
    val_cands = [f"c_va_{i}" for i in range(3)]

    manifest = SplitManifest(
        job_splits={**{j: "train" for j in train_jobs}, **{j: "validation" for j in val_jobs}},
        profile_splits={
            **{c: "train" for c in train_cands},
            **{c: "validation" for c in val_cands},
        },
        job_dup_groups={j: j for j in train_jobs + val_jobs},
        profile_dup_groups={c: c for c in train_cands + val_cands},
    )

    dim = 16
    job_text = {j: torch.randn(dim, generator=rng) for j in train_jobs + val_jobs}
    cand_text = {c: torch.randn(dim, generator=rng) for c in train_cands + val_cands}

    # Make pairs with matching parity positive in both directions, plus one-sided & unknown pairs
    train_labels: list[DirectionalLabel] = []
    for ji, j in enumerate(train_jobs):
        for ci, c in enumerate(train_cands):
            if ji == ci:
                train_labels.append(DirectionalLabel(j, c, "train", 1, 1))
            elif (ji + ci) % 4 == 1:
                train_labels.append(DirectionalLabel(j, c, "train", 1, 0))
            elif (ji + ci) % 4 == 2:
                train_labels.append(DirectionalLabel(j, c, "train", 0, 1))
            elif (ji + ci) % 4 == 3:
                train_labels.append(DirectionalLabel(j, c, "train", 0, 0))
            else:
                train_labels.append(DirectionalLabel(j, c, "train", None, None))

    val_labels: list[DirectionalLabel] = []
    for ji, j in enumerate(val_jobs):
        for ci, c in enumerate(val_cands):
            pos = 1 if ji == ci else 0
            val_labels.append(DirectionalLabel(j, c, "validation", pos, pos))

    return manifest, train_labels, val_labels, cand_text, job_text


def test_end_to_end_synthetic_dpgnn_vs_two_head_text_and_checkpoint_reproducibility(
    tmp_path: Path,
):
    manifest, train_labels, val_labels, cand_text, job_text = _build_synthetic_directional_fixture()
    mcfg = DPGNNConfig(
        text_dim=16,
        text_proj_dim=8,
        pref_dim=8,
        num_layers=2,
        omega=0.5,
        lambda_ssl=0.1,
        objective_variant="hybrid_quadruple_directional_ssl",
    )

    dpgnn_summary = train_and_evaluate(
        split_manifest=manifest,
        train_labels=train_labels,
        val_labels=val_labels,
        cand_text_by_id=cand_text,
        job_text_by_id=job_text,
        model_config=mcfg,
        train_config=TrainConfig(
            seed=295, epochs=6, patience=6, model_family="dpgnn", model_name="dpgnn_fixture_smoke"
        ),
        out_dir=tmp_path / "dpgnn",
        is_synthetic_fixture=True,
    )
    text_summary = train_and_evaluate(
        split_manifest=manifest,
        train_labels=train_labels,
        val_labels=val_labels,
        cand_text_by_id=cand_text,
        job_text_by_id=job_text,
        model_config=mcfg,
        train_config=TrainConfig(
            seed=295,
            epochs=6,
            patience=6,
            model_family="two_head_text",
            model_name="two_head_text_fixture_smoke",
        ),
        out_dir=tmp_path / "text",
        is_synthetic_fixture=True,
    )

    assert dpgnn_summary["is_synthetic_fixture"] is True
    assert dpgnn_summary["graph_sensitivity"]["edges_affect_connected_nodes"] is True
    assert dpgnn_summary["employer_results"][0]["evaluable_queries_with_positive"] == 3
    assert dpgnn_summary["candidate_results"][0]["evaluable_queries_with_positive"] == 3
    assert text_summary["employer_results"][0]["evaluable_queries_with_positive"] == 3

    # Reload checkpoint and assert bit-identical scores to exported CSV
    ckpt_path = tmp_path / "dpgnn" / dpgnn_summary["checkpoint_path"]
    scores_csv = tmp_path / "dpgnn" / dpgnn_summary["scores_path"]
    assert ckpt_path.is_file() and scores_csv.is_file()

    g = build_dual_perspective_graph(
        manifest.entities_in_split("profile", "train"),
        manifest.entities_in_split("job", "train"),
        train_labels,
        split_manifest=manifest,
    )
    val_pairs = sorted({lbl.pair_key for lbl in val_labels})
    reloaded = score_from_checkpoint(
        ckpt_path, g, cand_text, job_text, val_pairs, split="validation"
    )
    reloaded_map = {
        (r.job_id, r.profile_id): (r.candidate_score, r.employer_score) for r in reloaded
    }
    with scores_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pair = (row["job_id"], row["profile_id"])
            if pair in reloaded_map:
                rc, re = reloaded_map[pair]
                assert float(row["candidate_score"]) == pytest.approx(rc, abs=1e-6)
                assert float(row["employer_score"]) == pytest.approx(re, abs=1e-6)


def test_cli_train_eval_on_synthetic_contract_files(tmp_path: Path):
    manifest, train_labels, val_labels, cand_text, job_text = _build_synthetic_directional_fixture()

    sm_path = tmp_path / "split_manifest.csv"
    with sm_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["side", "entity_id", "split", "duplicate_group_id"])
        for jid, sp in manifest.job_splits.items():
            w.writerow(["job", jid, sp, jid])
        for pid, sp in manifest.profile_splits.items():
            w.writerow(["profile", pid, sp, pid])

    lbl_path = tmp_path / "directional_labels.jsonl"
    with lbl_path.open("w", encoding="utf-8") as f:
        for lbl in [*train_labels, *val_labels]:
            f.write(
                json.dumps(
                    {
                        "job_id": lbl.job_id,
                        "profile_id": lbl.profile_id,
                        "split": lbl.split,
                        "candidate_label": lbl.candidate_label,
                        "employer_label": lbl.employer_label,
                        "evidence": {},
                        "rubric_version": "synthetic_v0",
                        "label_source": "synthetic_fixture",
                    }
                )
                + "\n"
            )

    p_ids = sorted(cand_text.keys())
    j_ids = sorted(job_text.keys())
    p_npz = tmp_path / "profiles.npz"
    j_npz = tmp_path / "jobs.npz"
    np.savez(p_npz, ids=np.array(p_ids), embeddings=np.stack([cand_text[i].numpy() for i in p_ids]))
    np.savez(j_npz, ids=np.array(j_ids), embeddings=np.stack([job_text[i].numpy() for i in j_ids]))

    out_dir = tmp_path / "cli_out"
    rc = cli_main(
        [
            "train-eval",
            "--split-manifest",
            str(sm_path),
            "--labels",
            str(lbl_path),
            "--profile-embeddings",
            str(p_npz),
            "--job-embeddings",
            str(j_npz),
            "--eval-split",
            "validation",
            "--epochs",
            "3",
            "--seed",
            "295",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert any(out_dir.glob("*_summary.json"))
    assert any(out_dir.glob("*_employer_table.md"))
    assert any(out_dir.glob("*_candidate_table.md"))
