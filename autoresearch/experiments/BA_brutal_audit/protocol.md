# Protocol — BA: Brutal Adversarial Audit of the Neuro-Symbolic Matching Stack

- **Date locked:** 2026-12-03 (before any audit metric below was computed)
- **Brief:** `autoresearch/CLAUDE_BRUTAL_AUDIT_AUTORESEARCH_KICKOFF.md` (commit `66b5f67`)
- **Stance:** adversarial. The goal is to find what breaks, not to confirm prior results.
- **Seed:** `295` everywhere. Randomization tests: paired sign-flip, `B = 10,000`.

## 0. Inputs (read-only)

| Input | Use |
|---|---|
| `colab_l4_results/exp2_neural_10k_oof_and_test.npz` | Per-pair Dev OOF and Test scores for MiniLM, BGE-ZS, MB-gold, MB-2.5k, BGE-LoRA, BGE-2.5k, MB-10k, BGE-10k |
| `colab_l4_results/exp1_symbolic_features_dev_test.npz` | 12-D symbolic features (col 7 = `atsw_v1_score`; cols 8-11 = metadata deltas / `kw_match_flag`) |
| `colab_l4_results/rum_checkeval_distilled_10k.jsonl` | 10k teacher records (`teacher_margin`, 4 criterion log-odds) |
| bundle `workbook2_all_labels.jsonl`, `workbook2_jobbert_sim60_all_pairs.jsonl`, `jobs_docs.jsonl`, `profs_docs.jsonl` | Labels, skill links, raw text |

Row order of the npz arrays = file order of `workbook2_all_labels.jsonl` filtered by `split in {train, validation}` (Dev) or `split == test` (Test), as in the Colab notebook Cell 2.

**Reproduction gate (must pass before any audit claim):** recomputed Test nDCG@10 for every base model and for the locked `NeuroSymbolic_2CE_ATSW` (StandardScaler + LogReg C=0.01 on the 6 locked features, fit on full Dev) must match `exp3b_sealed_test_report.json` to ±0.002. If not, the discrepancy is itself a finding and is reported first.

## 1. Sealed-test rule

The Test split was unsealed once at `afa37a7`. In this audit it is **forensic only**: no hyper-parameter, feature, threshold, calibrator family or model is chosen by looking at Test. Every new method (calibrators, filters, graph propagation) is selected on Dev nested CV; Test numbers for new methods are reported as *descriptive, post-hoc, non-confirmatory*.

## 2. Pre-registered audit questions and predictions

| ID | Question | Method | Prediction (written before running) |
|---|---|---|---|
| A1.1 | How much of nDCG@10 is the small-pool floor? | Monte-Carlo random ranking (`10,000` shuffles/job) over the identical evaluable job set; floor and normalized gain `(s - floor)/(1 - floor)` for nDCG@10, nDCG@3, P@1, MRR, MAP, R-Prec, bpref, AUROC | Dev random nDCG@10 floor ≥ 0.55; Test floor ≥ 0.45 |
| A1.2 | Is "@10" binding? | Pool-size distribution per split | Dev pools ≤ 10 for every job, so nDCG@10 is full-list nDCG |
| A1.3 | Full-pool retrieval reality | Rank all 1,297 bundle profiles per labeled job with MiniLM and BM25 (the only encoders available without the trained weights); unjudged = non-relevant; Recall@{10,50,100} of judged positives | Stage-1 Recall@50 of judged positives < 0.5 for both |
| A2.1 | Label provenance | Workbook 2 label spec + `label_source` field | Labels are majority/unanimous LLM-panel votes, not human |
| A2.2 | ModernBERT vs ATSW disagreement | 40 Dev pairs with largest within-job rank disagreement; tabulate CV length, keyword match, role match, label; manual read of 10 | MB10k "wins" are dominated by header/keyword match |
| A2.3 | Spurious-feature agreement | Correlation of gold label with CV length, `kw_match_flag`, role-title overlap | Gold correlates with `kw_match_flag` at ρ ≥ 0.2 |
| A3.1 | SOTA comparison | Verified citations only (Semantic Scholar / arXiv / DBLP / ACL Anthology) | Cited industrial systems share no benchmark with us; matrix is qualitative |
| A3.2 | Graph baseline | Training-free skill-graph propagation (personalized PageRank over ESCO DAG from linked skills) + 5-fold Dev LogReg fusion with MB10k | Ties ATSW standalone; adds nothing to MB10k |
| A4.1 | Per-job help/hurt/tie | ΔnDCG@10 (fusion − MB10k) per job, Dev OOF and Test | On Test, help ≈ hurt in count; mean gain driven by < 5 jobs |
| A4.2 | ATSW Dev→Test drop | Link counts, positive rate, `label_source` mix, pool size between splits | Drop explained by the pool-size floor change (5.5 → 12) more than by linking errors |
| A4.3 | MonoGBDT drop | Winner's-curse estimate (Dev rank vs Test rank across 13 systems) | Dev selection optimism ≈ 0.01-0.03 |
| A4.4 | Profile leakage | Test pairs whose CV appears in Dev training pairs vs unseen CVs | Trained CEs score seen-CV pairs better |
| A5 | Calibration | Nested-CV Platt, temperature, isotonic on MB10k alone; Murphy decomposition; reliability diagrams | Platt on MB10k alone reaches Test ECE ≤ 0.07, i.e. the ATSW calibration "win" is a scale effect |
| A6.1 | Reverse direction | Candidate→job ranking for profiles with ≥ 2 labeled jobs | Descriptive only (underpowered) |
| A6.2 | Deferred Acceptance | Job-proposing DA (capacity 1) on Dev OOF scores; fill rate, matched-pair precision, gold blocking pairs | nDCG gains translate into ≤ half the relative gain in matched-pair precision |
| A7 | Latency | Exact architectures from the saved `config.json` files, random weights, MPS + CPU, `K ∈ {20, 50, 100}`, max_len 512/1536; MiniLM bi-encoder | 2CE+ATSW p95 at K=100 > 1 s on MPS; SingleCE+ATSW Pareto-dominates 2CE+ATSW on Test |
| A8 | Shortcuts | Within-job Spearman of every score with CV length, linked-skill count, `kw_match_flag`, `delta_exp`, `delta_eng`; keyword-stuffing counterfactual on ATSW features | CEs track CV length more than gold does |
| A9.1 | CheckEval criteria | Distributions, inter-criterion correlation, margin construction | Q1 and Q3 nearly collinear; margin dominated by one criterion |
| A9.2 | sim60 false links | Manual audit of 100 random links (correct / partial / wrong) | False-link rate ≥ 20% |
| A10 | Mock review | 3 reviewers, ratings, fatal flaws, roadmap | — |

## 3. What would change the conclusions

- If the reproduction gate fails, every prior Test number is suspect and the report leads with that.
- If normalized gain erases the ATSW lift on Dev (CI crosses 0), "ATSW adds signal atop CEs" is downgraded to "not demonstrated".
- If Platt-scaled MB10k matches fusion ECE/Brier, ATSW's calibration claim is withdrawn.

## 4. Out of reach this cycle (recorded, not silently dropped)

- TalentCLEF 2026 human-label transfer: raw TaskA files are not on disk and the trained cross-encoder weights were not saved locally (only tokenizer/config). Needs a user-approved download of the Zenodo record and of the Colab checkpoints.
- Full 720-candidate Djinni benchmark with the trained CEs: same weight problem.
- LoRA/quantization ablations and causal probing: need GPU + weights.
