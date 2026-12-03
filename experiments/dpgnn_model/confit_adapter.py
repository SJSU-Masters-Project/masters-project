"""ConFit v2 artifact inventory and common-protocol evaluation/export adapter.

Historical status (from PROJECT_CONTEXT_explainability_fairness.md & ConFit_v2_Djinni.ipynb):
- Official repo: github.com/jasonyux/ConFit-v2 @ commit 8022a9ee372664b35acad313abb4422de6d123f0
- Encoder: jinaai/jina-embeddings-v2-base-en
- Prior inspected A100 run: `smoke=true`, 1 epoch, batch 8, seed 42, HyRe enabled (Qwen2.5-7B),
  RUHM disabled (stage 1 only), 192 unresolved pairs dropped, employer-side qualification labels
  only (no candidate-to-job labels). Its checkpoint/results zip live on Drive, not locally.
- Head-to-head comparison rule: A ConFit v2 win/loss claim requires an actual matched full
  HyRe + RUHM run trained and evaluated on the common Agent 1 + Agent 2 split and pool.
  Smoke runs and historical employer-only runs are always explicitly labeled separately.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from experiments.dpgnn_model.contracts import (
    ALLOWED_DIRECTIONS,
    DirectionalLabel,
    ModelScoreRecord,
    SplitManifest,
    file_sha256,
)

HISTORICAL_SMOKE_PROVENANCE = {
    "repo": "github.com/jasonyux/ConFit-v2",
    "commit": "8022a9ee372664b35acad313abb4422de6d123f0",
    "encoder": "jinaai/jina-embeddings-v2-base-en",
    "run_kind": "smoke",
    "smoke": True,
    "epochs": 1,
    "batch_size": 8,
    "seed": 42,
    "hyre_enabled": True,
    "hyre_llm": "Qwen/Qwen2.5-7B-Instruct",
    "ruhm_enabled": False,
    "final_stage": "stage1",
    "unresolved_pairs_dropped": 192,
    "label_scope": "historical_employer_qualification_only",
    "eligible_for_head_to_head_win": False,
}


@dataclass(frozen=True)
class ConFitRunMetadata:
    run_kind: str  # "smoke" | "matched_full"
    hyre_enabled: bool
    ruhm_enabled: bool
    direction: str
    checkpoint_id: str
    split: str
    scores_sha256: str
    row_count: int

    @property
    def eligible_for_head_to_head_win(self) -> bool:
        """Only a matched full HyRe+RUHM run on the common split qualifies for head-to-head."""
        return self.run_kind == "matched_full" and self.hyre_enabled and self.ruhm_enabled

    def to_dict(self) -> dict:
        return {
            "run_kind": self.run_kind,
            "hyre_enabled": self.hyre_enabled,
            "ruhm_enabled": self.ruhm_enabled,
            "direction": self.direction,
            "checkpoint_id": self.checkpoint_id,
            "split": self.split,
            "scores_sha256": self.scores_sha256,
            "row_count": self.row_count,
            "eligible_for_head_to_head_win": self.eligible_for_head_to_head_win,
        }


def inventory_local_confit_artifacts(workspace_root: Path) -> dict:
    """Inspect local ConFit v2 notebooks, scripts, and prepared input files without external I/O."""
    root = Path(workspace_root)
    candidates = {
        "notebook_labeling": root / "Project/Masters-Labeling/ConFit_v2_Djinni.ipynb",
        "notebook_audit": root
        / "Project/explainability-fairness-audit/evaluation/confit/ConFit_v2_Djinni.ipynb",
        "scores_script": root
        / "Project/explainability-fairness-audit/evaluation/confit/confit_scores.py",
        "patch_script": root
        / "Project/explainability-fairness-audit/evaluation/confit/patch_confit.py",
        "pairs_confit_dir": root / "Project/Masters-Labeling/pairs/confit",
    }

    found_files: dict[str, dict] = {}
    for key, path in candidates.items():
        if path.is_file():
            found_files[key] = {
                "exists": True,
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        elif path.is_dir():
            children = {}
            for child in sorted(path.iterdir()):
                if child.is_file() and not child.name.startswith("."):
                    children[child.name] = {
                        "size_bytes": child.stat().st_size,
                        "sha256": file_sha256(child),
                    }
            found_files[key] = {"exists": True, "files": children}
        else:
            found_files[key] = {"exists": False}

    # Check if any trained ConFit weights (.ckpt) or exported confit_scores.csv exist locally
    local_ckpts = [
        p.name
        for p in root.glob("Project/**/*confit*.ckpt")
        if p.is_file()
    ]
    local_score_csvs = [
        p.name
        for p in root.glob("Project/**/confit_scores*.csv")
        if p.is_file()
    ]

    return {
        "historical_smoke_reference": HISTORICAL_SMOKE_PROVENANCE,
        "local_artifacts": found_files,
        "local_checkpoint_files": local_ckpts,
        "local_score_csv_files": local_score_csvs,
        "weights_present_locally": len(local_ckpts) > 0,
        "matched_full_run_present": False,
        "required_for_head_to_head_win": [
            "Export common Agent 1 + Agent 2 split via `export_common_split_for_confit`.",
            "Run full multi-epoch ConFit v2 with HyRe + RUHM enabled on the common split.",
            "Score the common shortlist / full pool via `confit_scores.py` for each direction.",
            "Ingest scores via `ingest_confit_scores_csv(..., run_kind='matched_full', "
            "hyre_enabled=True, ruhm_enabled=True)` and evaluate with `evaluate_direction`.",
        ],
    }


def ingest_confit_scores_csv(
    path: Path,
    *,
    split: str,
    checkpoint_id: str,
    run_kind: str = "smoke",
    hyre_enabled: bool = True,
    ruhm_enabled: bool = False,
    direction: str = "employer_to_candidate",
    split_manifest: SplitManifest | None = None,
) -> tuple[list[ModelScoreRecord], ConFitRunMetadata]:
    """Ingest ConFit v2 `job_id,cv_id,score` (or `job_id,profile_id,score`) into shared contract.

    Normalizes `cv_id` -> `profile_id` and populates ONLY the direction for which the ConFit
    model was trained/scored (leaving the opposite direction `None` unless both are supplied).
    """
    if run_kind not in {"smoke", "matched_full"}:
        raise ValueError(f"run_kind must be 'smoke' or 'matched_full', got {run_kind!r}")
    if direction not in ALLOWED_DIRECTIONS:
        raise ValueError(f"Invalid direction: {direction!r}")

    path = Path(path)
    model_name = (
        "confit_v2_matched_full"
        if (run_kind == "matched_full" and hyre_enabled and ruhm_enabled)
        else f"confit_v2_{run_kind}_hyre{int(hyre_enabled)}_ruhm{int(ruhm_enabled)}"
    )

    records: list[ModelScoreRecord] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            job_id = str(row["job_id"]).strip()
            profile_id = str(row.get("profile_id") or row.get("cv_id") or "").strip()
            if not job_id or not profile_id:
                raise ValueError(f"ConFit score row missing job_id or profile_id/cv_id: {row}")
            score = float(row["score"])
            rec_split = split
            if split_manifest is not None:
                # Verify query entity belongs to declared split when manifest is supplied
                q_side = "job" if direction == "employer_to_candidate" else "profile"
                q_id = job_id if q_side == "job" else profile_id
                sp = split_manifest.get_split(q_side, q_id)
                if sp is not None and sp != split:
                    continue

            records.append(
                ModelScoreRecord(
                    job_id=job_id,
                    profile_id=profile_id,
                    candidate_score=score if direction == "candidate_to_job" else None,
                    employer_score=score if direction == "employer_to_candidate" else None,
                    model=model_name,
                    checkpoint_id=checkpoint_id,
                    split=rec_split,
                )
            )

    meta = ConFitRunMetadata(
        run_kind=run_kind,
        hyre_enabled=hyre_enabled,
        ruhm_enabled=ruhm_enabled,
        direction=direction,
        checkpoint_id=checkpoint_id,
        split=split,
        scores_sha256=file_sha256(path),
        row_count=len(records),
    )
    return records, meta


def export_common_split_for_confit(
    *,
    split_manifest: SplitManifest,
    directional_labels: Iterable[DirectionalLabel],
    jobs_text: dict[str, str],
    profiles_text: dict[str, str],
    out_dir: Path,
    direction: str = "employer_to_candidate",
) -> dict:
    """Export common Agent 1 + Agent 2 split/labels into ConFit v2's expected dataset layout.

    Strictly masks unknown (`None`) labels for the chosen direction (never turns them into 0)
    and excludes `historical` pairs from the fresh benchmark export.
    """
    if direction not in ALLOWED_DIRECTIONS:
        raise ValueError(f"Invalid direction: {direction!r}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    by_split: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    rank_job: dict[str, dict[str, dict[str, list]]] = {
        "validation": defaultdict(lambda: {"user_ids": [], "satisfied": []}),
        "test": defaultdict(lambda: {"user_ids": [], "satisfied": []}),
    }
    rank_resume: dict[str, dict[str, dict[str, list]]] = {
        "validation": defaultdict(lambda: {"jd_nos": [], "satisfied": []}),
        "test": defaultdict(lambda: {"jd_nos": [], "satisfied": []}),
    }

    used_jobs: set[str] = set()
    used_profiles: set[str] = set()
    skipped_unknown = 0
    skipped_historical = 0

    for lbl in directional_labels:
        derived = split_manifest.pair_split(lbl.job_id, lbl.profile_id)
        if derived == "historical":
            skipped_historical += 1
            continue
        val = lbl.employer_label if direction == "employer_to_candidate" else lbl.candidate_label
        if val is None:
            skipped_unknown += 1
            continue

        row = {"user_id": lbl.profile_id, "jd_no": lbl.job_id, "satisfied": int(val)}
        by_split[derived].append(row)
        used_jobs.add(lbl.job_id)
        used_profiles.add(lbl.profile_id)

        if derived in ("validation", "test"):
            rank_job[derived][lbl.job_id]["user_ids"].append(lbl.profile_id)
            rank_job[derived][lbl.job_id]["satisfied"].append(int(val))
            rank_resume[derived][lbl.profile_id]["jd_nos"].append(lbl.job_id)
            rank_resume[derived][lbl.profile_id]["satisfied"].append(int(val))

    with (out_dir / "all_jd.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["jd_no", "text_job"])
        for jid in sorted(used_jobs):
            w.writerow([jid, jobs_text[jid]])

    with (out_dir / "all_resume.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "text_resume"])
        for pid in sorted(used_profiles):
            w.writerow([pid, profiles_text[pid]])

    file_map = {
        "train": "train_labeled_data.jsonl",
        "validation": "valid_classification_data.jsonl",
        "test": "test_classification_data.jsonl",
    }
    for sp, fname in file_map.items():
        with (out_dir / fname).open("w", encoding="utf-8") as f:
            for item in by_split[sp]:
                f.write(json.dumps(item) + "\n")

    (out_dir / "valid_rank_job.json").write_text(
        json.dumps(dict(rank_job["validation"]), indent=2), encoding="utf-8"
    )
    (out_dir / "valid_rank_resume.json").write_text(
        json.dumps(dict(rank_resume["validation"]), indent=2), encoding="utf-8"
    )
    (out_dir / "rank_job.json").write_text(
        json.dumps(dict(rank_job["test"]), indent=2), encoding="utf-8"
    )
    (out_dir / "rank_resume.json").write_text(
        json.dumps(dict(rank_resume["test"]), indent=2), encoding="utf-8"
    )

    manifest = {
        "direction": direction,
        "train_pairs": len(by_split["train"]),
        "validation_pairs": len(by_split["validation"]),
        "test_pairs": len(by_split["test"]),
        "skipped_unknown_pairs": skipped_unknown,
        "skipped_historical_pairs": skipped_historical,
        "unique_jobs": len(used_jobs),
        "unique_profiles": len(used_profiles),
        "split_manifest_sha256": split_manifest.source_sha256,
    }
    (out_dir / "confit_export_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest
