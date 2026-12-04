"""Single-shot pre-registered Sealed Test evaluator (479 pairs, 40 unseen jobs).

Fits the locked Dev-selected models ONCE on full Dev (1,269 pairs) with zero
post-hoc tuning on Sealed Test, evaluates the strictly pre-registered m=2
Holm-Bonferroni hypotheses (H3-1, H3-2), and writes a JSON report.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.atsw.ablations import PairExample, per_query_ndcg
from experiments.dpgnn_model.metrics import (
    binary_calibration_metrics,
    bpref_score,
    holm_bonferroni_correction,
    paired_randomization_test,
)

SEED = 295
MONO_CST_15 = [1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, 1, 1, -1, 1]


def per_job_z(scores: np.ndarray, job_ids: list[str]) -> np.ndarray:
    out = np.zeros_like(scores, dtype=np.float64)
    by_j: dict[str, list[int]] = defaultdict(list)
    for idx, jid in enumerate(job_ids):
        by_j[jid].append(idx)
    for idxs in by_j.values():
        vals = scores[idxs]
        sd = float(vals.std())
        out[idxs] = (vals - float(vals.mean())) / (sd if sd > 1e-8 else 1.0)
    return out


def to_prob(scores: np.ndarray) -> np.ndarray:
    if float(scores.min()) >= 0.0 and float(scores.max()) <= 1.0:
        return scores.astype(np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(scores, -20.0, 20.0)))


def mean_bpref(examples: list[PairExample], scores: np.ndarray) -> float:
    by_j: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for ex, sc in zip(examples, scores, strict=True):
        by_j[ex.job_id].append((float(sc), int(ex.label)))
    vals: list[float] = []
    for items in by_j.values():
        labels = [lbl for _, lbl in items]
        if any(labels) and not all(labels):
            items_sorted = sorted(items, key=lambda x: x[0], reverse=True)
            bp = bpref_score([lbl for _, lbl in items_sorted])
            if bp is not None:
                vals.append(float(bp))
    return float(np.mean(vals)) if vals else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-shot pre-registered sealed test.")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--bundle-zip", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    with zipfile.ZipFile(args.bundle_zip) as zf:
        all_labels = [
            json.loads(line)
            for line in zf.read("data/workbook2_all_labels.jsonl").decode("utf-8").splitlines()
            if line.strip()
        ]

    dev_labels = [r for r in all_labels if r["split"] in ("train", "validation")]
    test_labels = [r for r in all_labels if r["split"] == "test"]
    assert len({r["job_id"] for r in dev_labels} & {r["job_id"] for r in test_labels}) == 0

    dev_jids = [r["job_id"] for r in dev_labels]
    test_jids = [r["job_id"] for r in test_labels]
    dev_y = np.asarray([int(r["employer_label"]) for r in dev_labels], dtype=np.float64)
    test_y = np.asarray([int(r["employer_label"]) for r in test_labels], dtype=np.float64)
    test_examples = [
        PairExample(r["job_id"], r["profile_id"], int(r["employer_label"]), (), ())
        for r in test_labels
    ]

    neural = np.load(args.results_dir / "exp2_neural_10k_oof_and_test.npz")
    sym = np.load(args.results_dir / "exp1_symbolic_features_dev_test.npz")
    X_dev_phi = sym["X_dev_phi"]
    X_test_phi = sym["X_test_phi"]

    # Dev features for fitting locked models ONCE on full Dev
    d_mb10, t_mb10 = neural["dev_mb_dist10k"], neural["test_mb_dist10k"]
    d_bge10, t_bge10 = neural["dev_bge_dist10k_lora"], neural["test_bge_dist10k_lora"]
    d_atsw, t_atsw = X_dev_phi[:, 7], X_test_phi[:, 7]

    zd_mb10, zt_mb10 = per_job_z(d_mb10, dev_jids), per_job_z(t_mb10, test_jids)
    zd_bge10, zt_bge10 = per_job_z(d_bge10, dev_jids), per_job_z(t_bge10, test_jids)
    zd_atsw, zt_atsw = per_job_z(d_atsw, dev_jids), per_job_z(t_atsw, test_jids)

    # 1. PRIMARY PRE-REGISTERED WINNER: NeuroSymbolic_2CE_ATSW (C=0.01, zero metadata)
    X_dev_win = np.column_stack([d_mb10, zd_mb10, d_bge10, zd_bge10, d_atsw, zd_atsw])
    X_test_win = np.column_stack([t_mb10, zt_mb10, t_bge10, zt_bge10, t_atsw, zt_atsw])
    clf_win = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000))
    clf_win.fit(X_dev_win, dev_y)
    s_test_win = clf_win.predict_proba(X_test_win)[:, 1]

    # 2. Descriptive secondary fusions (locked Dev HPs, zero test tuning)
    clf_2ce = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000))
    clf_2ce.fit(np.column_stack([d_mb10, zd_mb10, d_bge10, zd_bge10]), dev_y)
    s_test_2ce = clf_2ce.predict_proba(np.column_stack([t_mb10, zt_mb10, t_bge10, zt_bge10]))[:, 1]

    clf_1ce_atsw = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=1000))
    clf_1ce_atsw.fit(np.column_stack([d_mb10, zd_mb10, d_atsw, zd_atsw]), dev_y)
    X_t_1ce = np.column_stack([t_mb10, zt_mb10, t_atsw, zt_atsw])
    s_test_1ce_atsw = clf_1ce_atsw.predict_proba(X_t_1ce)[:, 1]

    clf_gbdt = HistGradientBoostingClassifier(
        max_depth=3,
        max_iter=80,
        learning_rate=0.05,
        l2_regularization=10.0,
        min_samples_leaf=20,
        monotonic_cst=MONO_CST_15,
        random_state=SEED,
    )
    clf_gbdt.fit(np.column_stack([d_mb10, zd_mb10, zd_atsw, X_dev_phi]), dev_y)
    X_t_gbdt = np.column_stack([t_mb10, zt_mb10, zt_atsw, X_test_phi])
    s_test_gbdt = clf_gbdt.predict_proba(X_t_gbdt)[:, 1]

    systems: list[tuple[str, np.ndarray]] = [
        ("BGE_m3_ZeroShot", neural["test_bge_zs"]),
        ("ATSW_v1_standalone", t_atsw),
        ("ModernBERT_GoldOnly", neural["test_mb_gold"]),
        ("BGE_m3_LoRA", neural["test_bge_lora"]),
        ("Frozen_MiniLM", neural["test_minilm"]),
        ("BGE_m3_Distilled_2.5k_LoRA", neural["test_bge_dist_lora"]),
        ("ModernBERT_Distilled_2.5k", neural["test_mb_dist"]),
        ("BGE_m3_Distilled_10k_LoRA", t_bge10),
        ("ModernBERT_Distilled_10k", t_mb10),
        ("SingleCE_ATSW_LogReg", s_test_1ce_atsw),
        ("SingleCE_Full12D_MonoGBDT", s_test_gbdt),
        ("Neural_2CE_Only_LogReg", s_test_2ce),
        ("NeuroSymbolic_2CE_ATSW", s_test_win),
    ]

    pq_by_name = {name: per_query_ndcg(test_examples, sc) for name, sc in systems}
    metrics_table = {}
    for name, sc in systems:
        pq = pq_by_name[name]
        cal = binary_calibration_metrics(test_y.tolist(), to_prob(sc).tolist())
        metrics_table[name] = {
            "ndcg_at_10": round(float(np.mean(list(pq.values()))), 4),
            "bpref": round(mean_bpref(test_examples, sc), 4),
            "pr_auc": round(float(cal["pr_auc"]), 4),
            "brier": round(float(cal["brier_score"]), 4),
            "ece": round(float(cal["ece"]), 4),
        }

    # Strictly m=2 pre-registered confirmatory tests (Holm-Bonferroni)
    h3_1 = paired_randomization_test(
        pq_by_name["NeuroSymbolic_2CE_ATSW"],
        pq_by_name["ModernBERT_Distilled_10k"],
        n_permutations=10000,
        seed=SEED,
    )
    h3_2 = paired_randomization_test(
        pq_by_name["NeuroSymbolic_2CE_ATSW"],
        pq_by_name["BGE_m3_ZeroShot"],
        n_permutations=10000,
        seed=SEED,
    )
    holm = holm_bonferroni_correction({"H3-1": h3_1["p_value"], "H3-2": h3_2["p_value"]})

    # Also log descriptive scaling & ablation deltas (explicitly marked exploratory/descriptive)
    descriptive = {
        "MB10k_vs_MB_GoldOnly": paired_randomization_test(
            pq_by_name["ModernBERT_Distilled_10k"],
            pq_by_name["ModernBERT_GoldOnly"],
            n_permutations=10000,
            seed=SEED,
        ),
        "BGE10k_vs_BGE_ZeroShot": paired_randomization_test(
            pq_by_name["BGE_m3_Distilled_10k_LoRA"],
            pq_by_name["BGE_m3_ZeroShot"],
            n_permutations=10000,
            seed=SEED,
        ),
        "NeuroSymbolic_vs_Neural2CE": paired_randomization_test(
            pq_by_name["NeuroSymbolic_2CE_ATSW"],
            pq_by_name["Neural_2CE_Only_LogReg"],
            n_permutations=10000,
            seed=SEED,
        ),
        "SingleCE_Full12D_vs_MB10k": paired_randomization_test(
            pq_by_name["SingleCE_Full12D_MonoGBDT"],
            pq_by_name["ModernBERT_Distilled_10k"],
            n_permutations=10000,
            seed=SEED,
        ),
    }

    # Extract locked linear coefficients for interpretability
    lr_step = clf_win.named_steps["logisticregression"]
    win_coefs = dict(
        zip(
            ["mb10k", "z_mb10k", "bge10k", "z_bge10k", "atsw_v1", "z_atsw_v1"],
            [round(float(x), 4) for x in lr_step.coef_[0]],
            strict=True,
        )
    )

    report = {
        "protocol": "autoresearch/experiments/H3_sealed_test_protocol.md",
        "sealed_test_pairs": len(test_labels),
        "sealed_test_total_jobs": len({r["job_id"] for r in test_labels}),
        "sealed_test_evaluable_jobs": len(pq_by_name["NeuroSymbolic_2CE_ATSW"]),
        "sealed_test_positives": int(test_y.sum()),
        "locked_primary_winner": (
            "NeuroSymbolic_2CE_ATSW (StandardScaler + LogReg C=0.01, zero metadata)"
        ),
        "locked_winner_standardized_coefs": win_coefs,
        "metrics": metrics_table,
        "pre_registered_confirmatory_tests_m2": {
            "H3-1_NeuroSymbolic_vs_ModernBERT_Distilled_10k": {
                **h3_1,
                "p_holm": holm["H3-1"],
                "alpha_holm_target": 0.025,
                "rejected": bool(holm["H3-1"] < 0.05),
            },
            "H3-2_NeuroSymbolic_vs_BGE_m3_ZeroShot": {
                **h3_2,
                "p_holm": holm["H3-2"],
                "alpha_holm_target": 0.050,
                "rejected": bool(holm["H3-2"] < 0.05),
            },
        },
        "descriptive_non_confirmatory_tests": descriptive,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
