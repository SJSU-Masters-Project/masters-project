"""Build the self-contained Colab Pro L4 bundle (<15 MiB) for the 3-Experiment Blueprint.

Packages:
  - Code: experiments/atsw/**, experiments/dpgnn_model/metrics.py, autoresearch/src/taxobell.py
  - Data: workbook2_all_labels.jsonl (1,269 dev + 479 sealed test, strictly split-tagged),
          workbook2_jobbert_sim60_all_pairs.jsonl (dev + sealed test JobBERT ESCO mentions),
          workbook2_docs.jsonl (job + CV texts & structured Exp Years / English Level / Primary Keyword
          for the 272 Workbook-2 jobs & 1,297 CVs),
          esco/v1.2.1/{skills,groups,occupations}.jsonl,
          substitutability_oov/{context.npz,pair_counts.npz,index.json,djinni_skill_counts.json}.
Unlabeled Djinni JDs (141,897) and CVs (210,250) are streamed directly from HuggingFace Hub
on Colab at pinned revisions, excluding all sealed test + historical job IDs listed in
`sealed_excluded_job_ids.json`.
"""

from __future__ import annotations

import csv
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from experiments.atsw.djinni_corpus_stats import load_skills

WORKSPACE = Path(__file__).resolve().parents[4]
REPO = WORKSPACE / "Project/sprint-matching-integration"
OUT_DIR = WORKSPACE / "research/2026-12-03/colab_l4_blueprint"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle_zip = OUT_DIR / "colab_l4_neuro_symbolic_bundle.zip"

    labels_csv = WORKSPACE / "Project/Masters-Labeling/pairs/final_labels.csv"
    ev_path = WORKSPACE / "Project/explainability-fairness-audit/outputs/skill-graph/evidence.jsonl"
    esco_dir = WORKSPACE / "Project/screening-runtime/assets/esco/v1.2.1"
    sub_dir = WORKSPACE / "research/2026-12-02/atsw/substitutability_oov"
    split_manifest = WORKSPACE / "research/2026-12-02/dpgnn/retrieval_artifacts_v3/split_manifest.csv"

    jobs_pq = (
        Path.home()
        / ".cache/huggingface/hub/datasets--lang-uk--recruitment-dataset-job-descriptions-english"
        / "snapshots/b56a6054c10f1266a141e37c8df66c79ff2863af/data/train-00000-of-00001.parquet"
    )
    profs_pq = (
        Path.home()
        / ".cache/huggingface/hub/datasets--lang-uk--recruitment-dataset-candidate-profiles-english"
        / "snapshots/86255174c6c378a2b52cd7e81d79002c64d899a6/data/train-00000-of-00001.parquet"
    )

    # 1. Load all 1,748 Workbook-2 labels (1,077 train + 192 valid + 479 sealed test)
    all_rows = []
    need_jobs, need_profs = set(), set()
    sealed_test_jobs = set()
    with labels_csv.open(newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            sp = r["split"].strip()
            norm_sp = "validation" if sp == "valid" else sp
            jid, pid = r["job_id"].strip(), r["cv_id"].strip()
            if norm_sp == "test":
                sealed_test_jobs.add(jid)
            all_rows.append(
                {
                    "pair_id": r["pair_id"].strip(),
                    "job_id": jid,
                    "profile_id": pid,
                    "split": norm_sp,
                    "employer_label": int(r["label"]),
                    "label_source": f"workbook2_{r['label_source'].strip()}",
                }
            )
            need_jobs.add(jid)
            need_profs.add(pid)

    # Also collect all canonical sealed test + historical job IDs to exclude from DAPT/RUM
    excluded_unlabeled_jobs = set(sealed_test_jobs)
    if split_manifest.exists():
        with split_manifest.open(newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("side") == "job" and r.get("split") in ("test", "historical"):
                    excluded_unlabeled_jobs.add(r["entity_id"])

    # 2. Fetch full texts + structured metadata for all 272 jobs and 1,297 profiles
    jobs_docs = {}
    for b in pq.ParquetFile(jobs_pq).iter_batches(
        batch_size=2048,
        columns=["id", "Position", "Long Description", "Exp Years", "English Level", "Primary Keyword"],
    ):
        for r in b.to_pylist():
            if r["id"] in need_jobs:
                jobs_docs[r["id"]] = {
                    "id": r["id"],
                    "Position": str(r.get("Position") or ""),
                    "Long Description": str(r.get("Long Description") or ""),
                    "Exp Years": r.get("Exp Years"),
                    "English Level": r.get("English Level"),
                    "Primary Keyword": str(r.get("Primary Keyword") or ""),
                }

    profs_docs = {}
    for b in pq.ParquetFile(profs_pq).iter_batches(
        batch_size=2048,
        columns=["id", "Position", "CV", "Experience Years", "English Level", "Primary Keyword"],
    ):
        for r in b.to_pylist():
            if r["id"] in need_profs:
                profs_docs[r["id"]] = {
                    "id": r["id"],
                    "Position": str(r.get("Position") or ""),
                    "CV": str(r.get("CV") or ""),
                    "Experience Years": r.get("Experience Years"),
                    "English Level": r.get("English Level"),
                    "Primary Keyword": str(r.get("Primary Keyword") or ""),
                }

    assert len(jobs_docs) == len(need_jobs)
    assert len(profs_docs) == len(need_profs)

    # 3. Extract JobBERT sim60 ESCO pairs for all 1,748 pairs (dev + sealed test)
    skills = load_skills(esco_dir / "skills.jsonl")
    reuse_by_uri = {str(r["uri"]): list(r.get("reuse_level") or []) for r in skills}
    job_mentions = defaultdict(list)
    cand_mentions = defaultdict(list)
    for line in ev_path.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        eid = str(r["id"])
        if r["kind"] == "job" and eid in need_jobs:
            job_mentions[eid].append(r)
        elif r["kind"] == "candidate" and eid in need_profs:
            cand_mentions[eid].append(r)

    pair_records = []
    for row in all_rows:
        jid, pid = row["job_id"], row["profile_id"]
        j_best = {}
        for m in job_mentions.get(jid, []):
            u = str(m["uri"])
            sim = float(m.get("link_similarity", 1.0))
            if u not in j_best or sim > j_best[u]:
                j_best[u] = sim
        c_best = {}
        for m in cand_mentions.get(pid, []):
            u = str(m["uri"])
            sim = float(m.get("link_similarity", 1.0))
            q = str((m.get("evidence") or {}).get("text") or "").strip()
            if not q:
                continue
            if u not in c_best or sim > c_best[u][0]:
                c_best[u] = (sim, q)
        pair_records.append(
            {
                "job_id": jid,
                "profile_id": pid,
                "split": row["split"],
                "resume_length": len(profs_docs[pid]["CV"].split()),
                "candidate_skills": [
                    {
                        "uri": u,
                        "evidence_verified": True,
                        "verbatim_quote": c_best[u][1],
                        "reuse_level": reuse_by_uri.get(u, []),
                    }
                    for u in sorted(c_best)
                ],
                "job_requirements": [{"uri": u, "importance": "required"} for u in sorted(j_best)],
            }
        )

    # 4. Write zip bundle
    with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        # Code files
        code_files = [
            "experiments/atsw/__init__.py",
            "experiments/atsw/contracts.py",
            "experiments/atsw/taxonomy.py",
            "experiments/atsw/djinni_corpus_stats.py",
            "experiments/atsw/substitutability.py",
            "experiments/atsw/fusion.py",
            "experiments/atsw/screening_adapter.py",
            "experiments/atsw/ablations.py",
            "experiments/atsw/extract_pairs.py",
            "experiments/dpgnn_model/contracts.py",
            "experiments/dpgnn_model/metrics.py",
            "autoresearch/src/taxobell.py",
        ]
        for rel in code_files:
            p = REPO / rel
            if p.exists():
                zf.write(p, f"code/{rel}")
        zf.writestr("code/experiments/__init__.py", "")
        zf.writestr("code/experiments/dpgnn_model/__init__.py", "")
        zf.writestr("code/autoresearch/__init__.py", "")
        zf.writestr("code/autoresearch/src/__init__.py", "")

        # Labeled pairs + docs
        zf.writestr(
            "data/workbook2_all_labels.jsonl",
            "\n".join(json.dumps(r, sort_keys=True) for r in all_rows) + "\n",
        )
        zf.writestr(
            "data/workbook2_jobbert_sim60_all_pairs.jsonl",
            "\n".join(json.dumps(r, sort_keys=True) for r in pair_records) + "\n",
        )
        zf.writestr(
            "data/jobs_docs.jsonl",
            "\n".join(json.dumps(jobs_docs[k], sort_keys=True) for k in sorted(jobs_docs)) + "\n",
        )
        zf.writestr(
            "data/profs_docs.jsonl",
            "\n".join(json.dumps(profs_docs[k], sort_keys=True) for k in sorted(profs_docs)) + "\n",
        )
        zf.writestr(
            "data/excluded_unlabeled_job_ids.json",
            json.dumps(sorted(excluded_unlabeled_jobs)),
        )

        # ESCO v1.2.1 & Djinni substitutability index
        for name in ("skills.jsonl", "groups.jsonl", "occupations.jsonl"):
            zf.write(esco_dir / name, f"data/esco_v1.2.1/{name}")
        for name in ("context.npz", "pair_counts.npz", "index.json", "djinni_skill_counts.json"):
            zf.write(sub_dir / name, f"data/substitutability_oov/{name}")

        manifest = {
            "total_labels": len(all_rows),
            "train_labels": sum(r["split"] == "train" for r in all_rows),
            "validation_labels": sum(r["split"] == "validation" for r in all_rows),
            "sealed_test_labels": sum(r["split"] == "test" for r in all_rows),
            "sealed_test_jobs": len(sealed_test_jobs),
            "excluded_unlabeled_jobs": len(excluded_unlabeled_jobs),
            "djinni_jobs_hf": "lang-uk/recruitment-dataset-job-descriptions-english",
            "djinni_jobs_rev": "b56a6054c10f1266a141e37c8df66c79ff2863af",
            "djinni_profs_hf": "lang-uk/recruitment-dataset-candidate-profiles-english",
            "djinni_profs_rev": "86255174c6c378a2b52cd7e81d79002c64d899a6",
        }
        zf.writestr("data/bundle_manifest.json", json.dumps(manifest, indent=2) + "\n")

    size_mb = bundle_zip.stat().st_size / (1024 * 1024)
    print(f"Built {bundle_zip} ({size_mb:.2f} MiB)")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
