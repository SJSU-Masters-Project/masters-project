# Autoresearch Log — Neuro-Symbolic ATSW & Cold-Start Person-Job Matching

## 2026-12-03 — Bootstrap & Prior Verified Baseline Import
- Initialized `autoresearch/` workspace under `dpgnn/coordinator`.
- Imported verified baseline trajectory (all strictly on Djinni dev split, 0 sealed test leakage):
  - `run_001`: Exact JobBERT ESCO coverage (`sim60`, 162 jobs) -> `nDCG@10 = 0.7957`
  - `run_002`: JobBERT + `Flat-0.5` transfer -> `nDCG@10 = 0.7881`, `PR-AUC = 0.4258`, `@0.25 FPR = 0.95`, `ECE = 0.2836`
  - `run_003`: JobBERT + `ATSW-v1` (Hybrid IC + Alg 1 + Alg 3 + Alg 4, zero training) -> `nDCG@10 = 0.8084` (`p_rand = 0.0297` vs Flat-0.5), `PR-AUC = 0.4205`, `@0.25 FPR = 0.16`, `ECE = 0.0913`
  - `run_004`: Frozen `all-MiniLM-L6-v2` (whole-document cosine) -> `nDCG@10 = 0.8387`, `PR-AUC = 0.5417`
  - `run_005`: `MiniLM + ATSW-5D` (5-fold job-grouped CV logit) -> `nDCG@10 = 0.8515` (`+0.0129`, `p = 0.156`)
- Synthesized the 2023–2026 peer-reviewed literature blueprint into `literature/survey.md` (strictly filtering out blog/unknown URLs; keeping verified ACL/EMNLP/WWW/SIGIR/CIKM/ECIR/RecSys/CLEF references).
- Queued local Apple Silicon MPS inner loops (`H1a` TaxoBell Gaussian Box Embeddings, `H1b` 8-D Orthogonal ATSW + Eligibility Deltas, `H3-local` F1/F2/F3 Neuro-Symbolic Fusion) and prepared the single-GPU Colab Pro L4 3-experiment notebook (`H2-colab`).

## 2026-12-03 — Outer Loop #4: Brutal adversarial audit (protocol `ade02e9`)
- Locked protocol `experiments/BA_brutal_audit/protocol.md` before computing any audit number.
- Reproduction gate: 13/13 sealed-test nDCG@10 values recomputed exactly from saved predictions.
- Ran A1 (floors, full pool), A2 (label cues, 40-pair disagreement), A3 (verified SOTA matrix, ESCO PageRank baseline), A4 (per-job deltas, leakage, winner's curse), A5 (Platt/temperature/isotonic + Murphy), A6 (DA + reverse direction), A7 (MPS latency of exact architectures), A8 (within-job shortcut correlations), A9 (CheckEval structure, 100-link manual audit).
- Direction: PIVOT. The symbolic-fusion claims do not survive; the distillation result does. Next work needs human labels (TalentCLEF) and saved CE weights.
- Blocked: TalentCLEF TaskA data and Colab checkpoints are not on disk (downloads need user approval).

## 2026-12-03 — TC: TalentCLEF 2026 Task A dev human-label check
- User approved the download. Zenodo record 19652670, `TaskA.zip` v0.3.0, MD5 verified; data kept outside the repo.
- Overview paper (arXiv 2606.31692) confirms expert annotation of synthetic candidate–job pairs; official metric MAP.
- Protocol committed first (`d3e4fba`), results second (`eb22992`). Components: BM25, MiniLM, ESCO exact, ATSW v1 (Workbook-2 config, production sim60 linker re-run on TalentCLEF text), PPR, and two equal-weight RRF fusions. Nothing fitted on TalentCLEF.
- Outcome: ATSW 0.604 MAP vs MiniLM 0.842 (10/10 jobs worse); fusing ATSW into MiniLM hurts 9/10 (p = 0.004). Details in findings §6.
- Deliverables updated: BRUTAL_AUDIT_REPORT (A2, verdict, claims table), SOTA matrix, roadmap item 5, dashboard figure f8.
- Environment note: ATSW imports need pyarrow; the `Masters-Labeling` venv has torch, sentence-transformers and pyarrow.
