"""CLI entrypoint for DPGNN training, ablation, two-direction evaluation, and ConFit v2 adapter."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from experiments.dpgnn_model.confit_adapter import (
    ingest_confit_scores_csv,
    inventory_local_confit_artifacts,
)
from experiments.dpgnn_model.contracts import (
    file_sha256,
    load_directional_labels,
    load_retrieval_runs,
    load_split_manifest,
)
from experiments.dpgnn_model.metrics import (
    build_shortlists_from_retrieval,
    evaluate_direction,
)
from experiments.dpgnn_model.models import DPGNNConfig
from experiments.dpgnn_model.trainer import TrainConfig, train_and_evaluate


def _load_embeddings_npz(path: Path) -> tuple[dict[str, torch.Tensor], int]:
    """Load frozen entity embeddings from `.npz` containing `ids` and `embeddings` arrays."""
    data = np.load(path, allow_pickle=False)
    ids = [str(x) for x in data["ids"].tolist()]
    mat = np.asarray(data["embeddings"], dtype=np.float32)
    if len(ids) != mat.shape[0]:
        raise ValueError(f"Mismatch between ids ({len(ids)}) and embeddings ({mat.shape[0]})")
    return {eid: torch.from_numpy(mat[i]) for i, eid in enumerate(ids)}, int(mat.shape[1])


def cmd_confit_inventory(args: argparse.Namespace) -> int:
    report = inventory_local_confit_artifacts(Path(args.workspace_root))
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def cmd_confit_eval(args: argparse.Namespace) -> int:
    manifest = load_split_manifest(Path(args.split_manifest))
    labels = load_directional_labels(Path(args.labels), split_manifest=manifest)
    scores, meta = ingest_confit_scores_csv(
        Path(args.confit_scores),
        split=args.split,
        checkpoint_id=args.checkpoint_id,
        run_kind=args.run_kind,
        hyre_enabled=not args.no_hyre,
        ruhm_enabled=args.ruhm,
        direction=args.direction,
        split_manifest=manifest,
    )
    shortlists = None
    if args.retrieval_runs:
        ret = load_retrieval_runs(Path(args.retrieval_runs))
        shortlists = build_shortlists_from_retrieval(
            ret, direction=args.direction, split=args.split
        )
    res = evaluate_direction(
        direction=args.direction,
        mode="same_shortlist_reranking" if shortlists is not None else "end_to_end_retrieval",
        labels=labels,
        scores=scores,
        query_shortlists=shortlists,
        split=args.split,
    )
    out = {"confit_metadata": meta.to_dict(), "evaluation": res.to_summary_dict()}
    print(json.dumps(out, indent=2))
    return 0


def cmd_train_eval(args: argparse.Namespace) -> int:
    manifest = load_split_manifest(Path(args.split_manifest))
    all_labels = load_directional_labels(
        Path(args.labels),
        split_manifest=manifest,
        allow_historical_cv_id_alias=args.allow_historical_cv_id_alias,
    )
    train_labels = [lbl for lbl in all_labels if lbl.split == "train"]
    val_labels = [lbl for lbl in all_labels if lbl.split == "validation"]
    eval_labels = [lbl for lbl in all_labels if lbl.split == args.eval_split]

    cand_text, dim_c = _load_embeddings_npz(Path(args.profile_embeddings))
    job_text, dim_j = _load_embeddings_npz(Path(args.job_embeddings))
    if dim_c != dim_j:
        raise ValueError(f"Profile dim ({dim_c}) != Job dim ({dim_j})")

    emp_sl = None
    cand_sl = None
    if args.retrieval_runs:
        ret = load_retrieval_runs(Path(args.retrieval_runs))
        emp_sl = build_shortlists_from_retrieval(
            ret, direction="employer_to_candidate", split=args.eval_split
        )
        cand_sl = build_shortlists_from_retrieval(
            ret, direction="candidate_to_job", split=args.eval_split
        )

    data_hashes = {
        "split_manifest_sha256": manifest.source_sha256 or "",
        "labels_sha256": file_sha256(Path(args.labels)),
        "profile_embeddings_sha256": file_sha256(Path(args.profile_embeddings)),
        "job_embeddings_sha256": file_sha256(Path(args.job_embeddings)),
    }
    if args.retrieval_runs:
        data_hashes["retrieval_runs_sha256"] = file_sha256(Path(args.retrieval_runs))

    mcfg = DPGNNConfig(
        text_dim=dim_c,
        text_proj_dim=args.text_proj_dim,
        pref_dim=args.pref_dim,
        num_layers=args.num_layers,
        omega=args.omega,
        lambda_ssl=args.lambda_ssl,
        tau=args.tau,
        disable_propagation=args.disable_propagation,
        merge_active_passive=args.merge_active_passive,
        use_ssl=not args.no_ssl,
        objective_variant=args.objective_variant,
        cold_start_pref_init=args.cold_start_pref_init,
    )
    tcfg = TrainConfig(
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        model_family=args.model_family,
        model_name=args.model_name,
    )

    summary = train_and_evaluate(
        split_manifest=manifest,
        train_labels=train_labels,
        val_labels=val_labels,
        eval_labels=eval_labels,
        eval_split=args.eval_split,
        cand_text_by_id=cand_text,
        job_text_by_id=job_text,
        model_config=mcfg,
        train_config=tcfg,
        out_dir=Path(args.out_dir),
        emp_shortlists=emp_sl,
        cand_shortlists=cand_sl,
        data_hashes=data_hashes,
    )
    print(
        json.dumps(
            {
                "checkpoint_id": summary["checkpoint_id"],
                "best_epoch": summary["best_epoch"],
                "graph_summary": summary["graph_summary"],
                "employer_results": summary["employer_results"],
                "candidate_results": summary["candidate_results"],
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="DPGNN model, comparator, and ConFit v2 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inv = sub.add_parser("confit-inventory", help="Inventory local ConFit v2 artifacts")
    p_inv.add_argument("--workspace-root", required=True)
    p_inv.add_argument("--out", default=None)
    p_inv.set_defaults(func=cmd_confit_inventory)

    p_ceval = sub.add_parser("confit-eval", help="Evaluate ConFit v2 scores on common protocol")
    p_ceval.add_argument("--split-manifest", required=True)
    p_ceval.add_argument("--labels", required=True)
    p_ceval.add_argument("--confit-scores", required=True)
    p_ceval.add_argument("--split", default="validation")
    p_ceval.add_argument("--checkpoint-id", required=True)
    p_ceval.add_argument("--run-kind", choices=["smoke", "matched_full"], default="smoke")
    p_ceval.add_argument(
        "--direction",
        choices=["employer_to_candidate", "candidate_to_job"],
        default="employer_to_candidate",
    )
    p_ceval.add_argument("--no-hyre", action="store_true")
    p_ceval.add_argument("--ruhm", action="store_true")
    p_ceval.add_argument("--retrieval-runs", default=None)
    p_ceval.set_defaults(func=cmd_confit_eval)

    p_tr = sub.add_parser("train-eval", help="Train and evaluate DPGNN or TwoHeadTextComparator")
    p_tr.add_argument("--split-manifest", required=True)
    p_tr.add_argument("--labels", required=True)
    p_tr.add_argument("--profile-embeddings", required=True)
    p_tr.add_argument("--job-embeddings", required=True)
    p_tr.add_argument("--retrieval-runs", default=None)
    p_tr.add_argument("--eval-split", default="validation")
    p_tr.add_argument("--out-dir", required=True)
    p_tr.add_argument("--model-family", choices=["dpgnn", "two_head_text"], default="dpgnn")
    p_tr.add_argument("--model-name", default="dpgnn_full")
    p_tr.add_argument(
        "--objective-variant",
        choices=[
            "paper_quadruple_ssl",
            "directional_bpr_v1",
            "hybrid_quadruple_directional_ssl",
        ],
        default="hybrid_quadruple_directional_ssl",
    )
    p_tr.add_argument("--seed", type=int, default=295)
    p_tr.add_argument("--epochs", type=int, default=30)
    p_tr.add_argument("--patience", type=int, default=8)
    p_tr.add_argument("--lr", type=float, default=1e-3)
    p_tr.add_argument("--weight-decay", type=float, default=1e-4)
    p_tr.add_argument("--text-proj-dim", type=int, default=64)
    p_tr.add_argument("--pref-dim", type=int, default=64)
    p_tr.add_argument("--num-layers", type=int, default=2)
    p_tr.add_argument("--omega", type=float, default=0.5)
    p_tr.add_argument("--lambda-ssl", type=float, default=0.1)
    p_tr.add_argument("--tau", type=float, default=0.2)
    p_tr.add_argument("--cold-start-pref-init", choices=["zero", "train_mean"], default="zero")
    p_tr.add_argument("--disable-propagation", action="store_true")
    p_tr.add_argument("--merge-active-passive", action="store_true")
    p_tr.add_argument("--no-ssl", action="store_true")
    p_tr.add_argument("--allow-historical-cv-id-alias", action="store_true")
    p_tr.set_defaults(func=cmd_train_eval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
