# Brutal Adversarial Deep-Research & SOTA Audit Kickoff — Claude + `AI-research-SKILLs`

> **Purpose:** Hand this document directly to **Claude Code** inside `<WORKSPACE_ROOT>/Project/sprint-matching-integration` to launch a **ruthless, zero-sycophancy, publication-referee-grade audit** of our Neuro-Symbolic Person-Job Matching system (`ATSW` + `TaxoBell` + `BERT-LS` + 10k KV-Cached RUM `CheckEval` Distillation + `ModernBERT`/`BGE-m3` Fusion) using the Orchestra `AI-research-SKILLs` toolkit (`https://github.com/orchestra-research/AI-research-SKILLs`).
>
> **Core Mandate:** Do **NOT** validate or cheerlead our existing results. Assume the stance of a **skeptical KDD / RecSys / SIGIR / ACL Industry Senior Area Chair** who wants to find every hidden methodological flaw, inflated metric, leakage risk, calibration illusion, serving bottleneck, and gap against production industry SOTA (LinkedIn **LiRank**, **LiGNN**, **LinkSAGE**, **360Brew**, **ConFit v2/v3**, **DPGNN**, **TalentCLEF**, **Rank-DistiLLM**) — and then run concrete diagnostic experiments to prove what holds up and what breaks.

---

## 1. Exact Skills to Activate from `orchestra-research/AI-research-SKILLs`

All skills from `orchestra-research/AI-research-SKILLs` are already installed locally in `~/.claude/skills/` (symlinked to `~/.orchestra/skills/`). Activate them strictly according to the tiers below.

### Tier 1 — Mandatory Orchestration, Adversarial Ideation, Critique & Plotting (Load First)
| Priority | Skill Name (`SKILL.md`) | Repo Path | Exact Role in This Audit |
|---:|---|---|---|
| 1 | `autoresearch` | `0-autoresearch-skill/` | Master two-loop orchestrator. Read `autoresearch/research-state.yaml` & `findings.md`, enforce **protocol-before-results git commits**, maintain `research-log.md`, set up `/loop 20m` continuity, and render HTML/PDF reports in `autoresearch/to_human/`. |
| 2 | `brainstorming-research-ideas` | `21-research-ideation/brainstorming-research-ideas/` | Structured diverge-converge interrogation of our gaps vs. LinkedIn `LiRank`/`LiGNN` and `ConFit v2` — convert every discovered weakness into a testable hypothesis. |
| 3 | `creative-thinking-for-research` | `21-research-ideation/creative-thinking-for-research/` | Assumption-inversion & constraint-manipulation audit (challenge label circularity, pool-size inflation, one-sided vs. two-sided matching, and linear vs. neural/graph fusion). |
| 4 | `ml-paper-writing` | `20-ml-paper-writing/ml-paper-writing/` | Apply its **adversarial peer-review checklist** (NeurIPS/KDD/RecSys/ACL bar), verify every external SOTA claim via Semantic Scholar / arXiv / CrossRef (zero hallucinated citations!), and score exact venue readiness. |
| 5 | `academic-plotting` | `academic-plotting/` | Generate publication-grade diagnostic figures: reliability diagrams, Murphy calibration decomposition, per-job ΔnDCG@10 waterfalls, random-floor vs. model comparisons, latency-vs-nDCG Pareto frontiers, and full-pool retrieval curves. |

### Tier 2 — Domain-Specific Technical Audit & Stress-Test Skills (Load Per Audit Track)
| Skill Name | Repo Path | Exact Audit Track |
|---|---|---|
| `knowledge-distillation` | `19-emerging-techniques/knowledge-distillation/` | **Audit 2 & 9:** Scrutinize CheckEval teacher→student distillation (`Qwen2.5-7B` → `ModernBERT`/`BGE-m3`): temperature scaling, forward BCE vs. reverse KLD / RankNet, teacher-bias leakage, and 4-bit quantization noise. |
| `sentence-transformers` & `faiss` | `15-rag/sentence-transformers/`, `15-rag/faiss/` | **Audit 1 & 7:** Build and benchmark a **realistic full-corpus two-stage retrieval pipeline** (`Stage-1 FAISS` over `720–10,000+` candidates → `Stage-2 Cross-Encoder + ATSW`) to expose and eliminate small-pool `nDCG@10` inflation. |
| `long-context` | `19-emerging-techniques/long-context/` | **Audit 7 & 8:** Stress-test truncation/position sensitivity (`512` vs `1024` vs `2048` tokens), lost-in-the-middle effects on long CVs, and CV-length/verbosity bias. |
| `ml-training-recipes` | `ml-training-recipes/` | **Audit 3 & 4:** Audit our training recipes (InfoNCE + `0.3` BCE vs. LambdaRank/ListNet, regularization, overfitting of `MonoGBDT` `0.9197 → 0.8804`, and inductive heterogeneous GNN prototyping). |
| `peft-fine-tuning` & `quantizing-models-bitsandbytes` | `peft/`, `10-optimization/bitsandbytes/` | **Audit 9:** Evaluate LoRA rank/module bottlenecks in `BGE-m3` (`0.8777` Test vs. `ModernBERT` `0.8975`) and whether 4-bit `nf4` quantization distorted `Qwen2.5-7B` CheckEval margins. |
| `serving-llms-vllm` or `sglang` | `12-inference-serving/vllm/`, `12-inference-serving/sglang/` | **Audit 7:** Compare realistic production serving cost, latency (`p50`/`p95`/`p99`), and throughput against LinkedIn `LiRank` production SLAs. |
| `pyvene-interventions` or `nnsight-remote-interpretability` | `04-mechanistic-interpretability/pyvene/`, `nnsight/` | **Audit 8 (Optional Causal Probing):** Run counterfactual skill-swap, keyword-stuffing, and name/gender perturbation interventions to verify whether `ModernBERT_Distilled_10k` uses genuine transferable-skill semantics or brittle header/length shortcuts. |

### Tier 3 — Final Synthesis & Advisor Defense
- `presenting-conference-talks` — Only *after* the brutal audit & remediation cycle finishes, to prepare a bulletproof defense deck for our RecSys professor (Dr. Subhankar Dhar, SJSU).

### Explicitly OUT OF SCOPE — Do NOT Load These Skills
Skip robotics (`openpi`, `openvla-oft`, `cosmos-policy`), vision/audio/multimodal (`clip`, `llava`, `whisper`, `audiocraft`, `stable-diffusion`, `segment-anything`), multi-node LLM pretraining (`megatron-core`, `torchtitan`, `deepspeed`, `moe-training`), and reasoning RLHF (`verl`, `slime`, `miles`, `openrlhf`, `grpo-rl-training`).

---

## 2. Exact Ground-Truth Inventory of Our Current System (Read These Files First)

### 2.1 Repository & Artifact Locations
- **Path Convention:** `<WORKSPACE_ROOT>` = `../..` relative to this git repo root (`Project/sprint-matching-integration`). All local files, datasets, `.npz` predictions, and `.venv` runtimes below are directly readable on disk.
- **Active Git Repo & Branch:** `<WORKSPACE_ROOT>/Project/sprint-matching-integration` on branch `dpgnn/coordinator` (HEAD `1705ab3`; protocol commit `afa37a7`).
- **Python Environment (Apple Silicon MPS, PyTorch 2.15, sklearn 1.9, scipy 1.18):**
  - `<WORKSPACE_ROOT>/Project/explainability-fairness-audit/.venv/bin/python`
  - `pyarrow` available via `PYTHONPATH="<WORKSPACE_ROOT>/research/2026-11-30/handoff_review/testdeps"`
  - `ruff`: `<WORKSPACE_ROOT>/Project/masters-project/.venv/bin/ruff --config backend/ruff.toml`
- **Core Code Modules to Inspect:**
  - Symbolic ATSW & Substitutability: `experiments/atsw/{taxonomy.py, djinni_corpus_stats.py, substitutability.py, contracts.py, fusion.py, screening_adapter.py, ablations.py, extract_pairs.py}`
  - Evaluation Metrics & Calibration: `experiments/dpgnn_model/metrics.py`
  - TaxoBell & Sealed Test Runner: `autoresearch/src/{taxobell.py, run_sealed_test_once.py, build_colab_l4_bundle.py}`
  - Autoresearch State & Logs: `autoresearch/{research-state.yaml, findings.md, data/trajectory.jsonl, experiments/H3_sealed_test_protocol.md, to_human/progress_report_02.html, to_human/HIMANSHU_295A_CONTRIBUTION_HANDOFF.md}`
- **Saved Experimental Data & Results Artifacts:**
  - Colab 10k results & predictions: `<WORKSPACE_ROOT>/research/2026-12-03/colab_l4_results/{exp1_symbolic_features_dev_test.npz, exp2_neural_10k_oof_and_test.npz, exp3a_10k_dev_report.json, exp3b_sealed_test_report.json, rum_checkeval_distilled_10k.jsonl}`
  - Colab input bundle (contains `workbook2_all_labels.jsonl`, `workbook2_jobbert_sim60_all_pairs.jsonl`, `jobs_docs.jsonl`, `profs_docs.jsonl`, `excluded_unlabeled_job_ids.json`, ESCO v1.2.1): `<WORKSPACE_ROOT>/research/2026-12-03/colab_l4_blueprint/colab_l4_neuro_symbolic_bundle.zip`
  - Substitutability index (`124,277` train+val Djinni jobs): `<WORKSPACE_ROOT>/research/2026-12-02/atsw/substitutability_oov/`
  - Workbook 2 context (team baselines, TalentCLEF 2026, Djinni 240×720 two-sided benchmark, Deferred Acceptance allocation): `<WORKSPACE_ROOT>/research/2026-12-03/report_templates/Project_Workbook_2.txt`

### 2.2 Complete Current Metrics Under Scrutiny (Zero Spin)
- **Dataset:** Djinni Recruitment Dataset + ESCO v1.2.1 (`14,495` DAG nodes) ONLY.
  - Unsupervised stats / RUM pool: `124,277` train+val jobs (strictly excluding `13,802` test + `3,818` historical = `17,620` jobs).
  - Labeled Workbook-2 Dev: `1,269` pairs (`232` jobs, `164` evaluable with mixed pos/neg, `303` positives — avg **5.5 pairs/job**).
  - Labeled Workbook-2 Sealed Test *(already unsealed ONCE at `afa37a7` → treat as historical/forensic ONLY!)*: `479` pairs (`40` unseen jobs, `33` evaluable, `145` positives — avg **12.0 pairs/job**).
- **Exp 1A (TaxoBell Held-Out ESCO IT Leaves: `155` unseen leaves vs `2,834` parents):**
  - MiniLM Cosine: `MRR 0.2373`, `Hit@1 13.5%`, `Hit@5 30.3%`, `Hit@10 41.3%`, `Mean Rank 109.1`.
  - Hard-Neg KL-InfoNCE TaxoBell (`d=64`): `MRR 0.4390` (`+85%`), `Hit@1 31.0%`, `Hit@5 61.3%`, `Hit@10 72.3%`, `Mean Rank 24.9` (`4.4×`).
- **Exp 1B (Dev `1,258` JobBERT-`sim60` pairs, `162` jobs, zero text encoder):**
  - `Exact JobBERT`: `0.7957`; `Flat-0.5`: `0.7881` (`95%` FPR, `ECE 0.284`); `ATSW_v1`: `0.8084` (`p_rand=0.0297` vs Flat-0.5, `16%` FPR, `ECE 0.091`).
- **Exp 2 & 3 (Dev `164` jobs 5×5 Nested CV vs. Sealed Test `33` evaluable unseen jobs):**

| System | Dev nDCG@10 | Dev PR-AUC | Dev ECE ↓ | Test nDCG@10 | Test bpref | Test PR-AUC | Test Brier ↓ | Test ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BGE-reranker-v2-m3` Zero-Shot (`568M`) | `0.7846` | `0.3898` | `0.1546` | `0.7721` | `0.5488` | `0.5077` | `0.2062` | `0.1615` |
| `ATSW_v1` Standalone *(pure symbolic)* | `0.8085` | `0.4193` | `0.0921` | `0.7507` | `0.5119` | `0.3902` | `0.2414` | `0.1717` |
| `ModernBERT_GoldOnly` (`0` dist) | `0.8244` | `0.4728` | `0.2009` | `0.7934` | `0.5956` | `0.4148` | `0.2837` | `0.2671` |
| `BGE_m3_LoRA` (`0` dist) | `0.8409` | `0.4425` | `0.1181` | `0.8582` | `0.6909` | `0.5416` | `0.1790` | `0.0806` |
| `Frozen_MiniLM` *(structured headers)* | `0.8531` | `0.5258` | `0.3092` | `0.7891` | `0.5879` | `0.6175` | `0.2636` | `0.3020` |
| `ModernBERT_Distilled_2.5k` | `0.8668` | `0.5869` | `0.1768` | `0.8258` | `0.6297` | `0.5764` | `0.2232` | `0.2064` |
| `BGE_m3_Distilled_2.5k_LoRA` | `0.8588` | `0.5596` | `0.0824` | `0.8616` | `0.6836` | `0.6635` | `0.1514` | `0.0549` |
| `BGE_m3_Distilled_10k_LoRA` | `0.9021` | `0.6303` | `0.0812` | `0.8777` | `0.7636` | `0.6271` | `0.1651` | `0.1070` |
| `ModernBERT_Distilled_10k` (`0.8882` 0-gold!) | `0.9053` | `0.6389` | `0.1437` | `0.8975` | `0.7490` | **`0.7103`** | `0.1843` | `0.1772` |
| `Neural_2CE_Only` (`MB10k + BGE10k`) | `0.9279` | `0.6961` | `0.0307` | `0.8971` | `0.7565` | `0.6864` | **`0.1408`** | `0.0751` |
| `SingleCE_Full12D_MonoGBDT` | `0.9197` | `0.6687` | **`0.0131`** | `0.8804` | `0.7195` | `0.6674` | `0.1430` | **`0.0529`** |
| `SingleCE_ATSW_LogReg` *(0 meta)* | `0.9172` | `0.6503` | `0.0400` | **`0.9195`** | **`0.7942`** | `0.6618` | `0.1472` | `0.0669` |
| `NeuroSymbolic_2CE_ATSW` *(Locked Winner)* | **`0.9409`** | **`0.7173`** | `0.0407` | **`0.9102`** | **`0.7904`** | `0.6748` | `0.1439` | `0.0719` |

- **Pre-registered Test Tests (`m=2`):** `H3-2` vs. `BGE-m3` ZS PASSED (`+0.1381`, `p_holm=0.0002`); `H3-1` vs. `ModernBERT_10k` directionally positive (`+0.0127`, `bpref +0.0414`, `2.5×` lower ECE, `p_holm=0.474` underpowered at `N=33`).

---

## 3. The 10-Point Brutal Scrutiny & SOTA Red-Team Audit Agenda

Execute **every single audit track below systematically** using `autoresearch` inner/outer loops. Do not skip uncomfortable findings — surface every flaw with exact numbers, plots, and citations.

### Audit 1 — Metric Floor, Pool-Size Inflation & Full-Corpus Retrieval Reality Check
- **Skeptical Question:** On Workbook-2 Dev (`~5.5` pairs/job) and Test (`~12.0` pairs/job), what is the **exact Monte Carlo random-ranking floor** for `nDCG@10`, `nDCG@3`, `P@1`, `P@3`, `MRR`, `MAP`, `R-Precision`, and `bpref`? How much of our `0.91–0.94` headline number is simply the small-pool ceiling?
- **Required Experiments:**
  1. Compute exact **random-ranking expected floor** and **normalized gain over random** `(score - random_floor) / (1.0 - random_floor)` for every model on Dev and Test, plus strict top-of-list metrics (`P@1`, `MRR`, `nDCG@3`, `MAP`, `AUROC`, `PR-AUC`, `ECE`, `MCE`).
  2. Build a **realistic large-pool evaluation** (`720` candidates/job on the Djinni 240×720 benchmark from Workbook 2 `Sec. 6.6.3`, and/or a `1,000`-candidate Stage-1 FAISS retrieval + Stage-2 rerank benchmark) to measure true **end-to-end Recall@50 / nDCG@10** without small-pool inflation.

### Audit 2 — Label Circularity & LLM-Judge Confounding Audit (CRITICAL!)
- **Skeptical Question:** Both our Workbook-2 gold labels (LLM panel) and our `10,000` distillation targets (`Qwen2.5-7B-Instruct` CheckEval) originate from LLMs. Are we measuring **genuine hiring relevance** or **LLM-to-LLM stylistic agreement**?
- **Required Experiments:**
  1. **Zero-shot human-gold transfer test:** Check if we can score **human-annotated TalentCLEF 2026 Task A** (`10` jobs × `472` expert-judged resumes — already referenced in Workbook 2 `Sec. 6.2`) using `ATSW_v1`, `TaxoBell`, and (if checkpoints/Colab available) distilled `ModernBERT`/`BGE-m3`, comparing directly against Workbook 2's published baselines (`BM25 MAP 0.848`, `bge-base nDCG@10 0.958`, `BM25+bge MAP 0.860`).
  2. **Disagreement case study:** Sample `30–50` Dev/Test pairs where `ModernBERT_Distilled_10k` and `ATSW_v1` strongly disagree (top-ranked by one, bottom-ranked by the other) and inspect the actual job descriptions, CVs, extracted skills, and labels to diagnose whether `ModernBERT_10k` is exploiting spurious cues or truly capturing semantic fit!
  3. **Criteria-level correlation audit:** Check which of the 4 CheckEval criteria (`Q1` core skills, `Q2` transferable skills, `Q3` experience, `Q4` domain) correlate most strongly with Workbook-2 employer labels vs. spurious features (CV length, English header, primary keyword match).

### Audit 3 — Brutal SOTA Comparison Against Industry & Academic Systems
Search Semantic Scholar / arXiv / KDD / RecSys / SIGIR / ACL literature (using `ml-paper-writing`'s verified citation workflow — **zero hallucinated papers!**) and build a **brutally honest head-to-head comparison matrix** against:
1. **LinkedIn Production Systems:**
   - **LiRank** (Borisyuk et al., KDD 2024): Large-scale ranking with Residual DCNv2, isotonic/joint calibration layers, multi-task learning, and `<50ms` production serving.
   - **LiGNN** (Borisyuk et al., KDD 2024) & **LinkSAGE** (LinkedIn): Inductive heterogeneous temporal GNN over billion-edge member-job-skill graphs supplying embeddings to downstream rankers.
   - **LinkedIn 360Brew** / modern LLM foundation-model recommenders (2025): Decoder-only / multi-task foundation models for job & feed ranking.
2. **Academic Person-Job Matching & RecSys-in-HR SOTA:**
   - **ConFit / ConFit v2** (Yu et al., ACL 2025): Hypothetical Resume Embeddings + Runner-Up Hard-Negative Mining (how does our adaptation compare to full ConFit v2 with HRE?).
   - **DPGNN** (Yang et al., SIGIR 2022) & **InEXIT / APJFNN / JRMPM / SHPJF**: Two-sided reciprocal graph / hierarchical attention matchers.
   - **Rank-DistiLLM** (Schlatt et al., ECIR 2025): Listwise vs. pairwise distillation from LLMs to cross-encoders.
   - **TalentCLEF 2025/2026** & **ESCOX / SkillSpan / JobBERT** (Zhang et al., Decorte et al.): Skill extraction & taxonomy-aware matching SOTA.
3. **Direct GNN Reality Check (Honest Answer to Workbook 2 `Sec. 7.3.2`):**
   - We originally proposed a **heterogeneous GraphSAGE / DPGNN scorer** in Workbook 2. Run a clean local PyTorch/MPS experiment testing whether an **inductive heterogeneous GNN (GraphSAGE / LightGCN / R-GCN)** over our `14,495`-node ESCO + Djinni bipartite skill graph beats, ties, or complements `ATSW_v1` + `TaxoBell` + `ModernBERT_10k`!

### Audit 4 — Forensic Error & Generalization Failure Dissection
- **Skeptical Questions:**
  1. Why did `ATSW_v1` standalone drop **`-0.0578`** from Dev (`0.8085`) to Sealed Test (`0.7507`)?
  2. Why did `SingleCE_Full12D_MonoGBDT` drop **`-0.0393`** from Dev (`0.9197`) to Sealed Test (`0.8804`) while `SingleCE_ATSW_LogReg` *rose* (`0.9172 → 0.9195`)?
  3. Why did `BGE_m3_Distilled_10k_LoRA` (`568M`) trail `ModernBERT_Distilled_10k` (`149M`) on Test (`0.8777` vs. `0.8975`) despite beating it on `bpref` (`0.7636` vs. `0.7490`) and `ECE` (`0.1070` vs. `0.1772`)?
  4. On how many of the `33` Sealed Test jobs and `164` Dev jobs did `ATSW` **help vs. hurt vs. tie**? Produce a per-job ΔnDCG@10 waterfall plot and inspect the **5 worst regressions** where `ATSW` hurt `ModernBERT_10k` (tracing exact `JobBERT sim60` linking errors!).

### Audit 5 — Calibration Deep-Dive (Murphy Decomposition: Reliability vs. Resolution)
- **Skeptical Question:** `ModernBERT_Distilled_10k` had the **highest Test PR-AUC (`0.7103`)** yet poor `ECE (0.1772)` and `Brier (0.1843)`. When fused with `ATSW_v1`, `ECE` dropped `2.5×` (`0.0669`) and `Brier` dropped `0.1843 → 0.1472`. **Wait:** Could simple **1-parameter Temperature / Platt Scaling** on `ModernBERT_Distilled_10k` *alone* achieve the exact same `ECE` and `Brier` without `ATSW`?!
- **Required Experiment:** Run strict nested-CV **Platt scaling, Temperature scaling, and Isotonic calibration** (à la `LiRank`'s calibration layer!) on `ModernBERT_Distilled_10k` alone vs. `SingleCE_ATSW_LogReg` vs. `NeuroSymbolic_2CE_ATSW`, and compute the exact **Murphy Brier decomposition** (`Brier = Uncertainty - Resolution + Reliability`) + Reliability Diagrams!

### Audit 6 — Two-Sided Reciprocity & Downstream Deferred Acceptance Coupling
- **Skeptical Question:** Our team's platform is a **two-sided market** cleared by **Deferred Acceptance** (Workbook 2 `Sec. 6.6.4`, `7.3.3`). Yet all our new experiments only evaluated **Employer → Candidate**!
- **Required Experiments:**
  1. Evaluate **Candidate → Job** (reverse direction) ranking behavior where applicable, and examine score asymmetry.
  2. Feed calibrated scores from `BM25`, `MiniLM`, `ATSW_v1`, `ModernBERT_Distilled_10k`, and `NeuroSymbolic` into our team's **Deferred Acceptance allocation simulator** (measure: `fill rate`, `blocking pairs`, `offer Gini`, `mean matched relevance`, and **precision of allocated matches** — does our `+0.13` nDCG gain actually translate into better *allocations*, or does Deferred Acceptance saturate?).

### Audit 7 — Production Serving Latency, Cost & Two-Stage Pareto Frontier
- **Skeptical Question:** LinkedIn `LiRank` serves `<50ms` p99 at scale. Dual cross-encoders (`ModernBERT` + `BGE-m3`) cannot score 10,000 candidates per job online.
- **Required Analysis & Benchmark:**
  1. Benchmark actual inference latency (`ms/pair`, `p50/p95/p99` for reranking `K = 20, 50, 100` candidates) on MPS/CPU/L4 estimates for: `BM25`, `MiniLM` bi-encoder, `ATSW_v1`, `ModernBERT-base`, `BGE-m3`, and `2-CE + ATSW`.
  2. Plot the **Latency vs. Quality (`nDCG@10` / `PR-AUC`) Pareto Frontier** and evaluate whether **Single-CE (`ModernBERT_10k + ATSW_v1`, `0.9195` Test!)** strictly Pareto-dominates `2-CE + ATSW` (`0.9102` Test at ~`5×` the compute!).
  3. Assess distilling our `ModernBERT_10k` cross-encoder into a **fast Stage-1 bi-encoder or ColBERT late-interaction model** (`GTE-ModernColBERT-v1`) for true production viability.

### Audit 8 — Counterfactual Robustness, Shortcut Reliance & Fairness Stress-Tests
- **Required Stress-Tests (on Dev pairs):**
  1. **Header-shortcut ablation:** Remember Zero-shot MiniLM jumped `0.8387 → 0.8531` just from prepending `Role | Keyword | Exp | Eng`! How much of `ModernBERT_10k`'s `0.9053` relies on those 4 structured header fields vs. the actual JD + CV body text? (Measure score sensitivity / correlation with `kw_match_flag`, `delta_exp`, `delta_eng`, and CV character length!)
  2. **Verbosity & keyword-stuffing attack:** Check Spearman correlation of every model's scores with CV length (`len(CV)`) and skill-count (`len(skills)`). Does `ATSW`'s transversal-hub guard (`rho_hub`) actually resist keyword stuffing better than pure neural cross-encoders?
  3. **Fairness / counterfactual perturbation plan:** Document exact demographic/name perturbation tests (Wilson & Caliskan 2024/2026) and NYC Local Law 144 impact-ratio checks connecting directly to Uday's fairness audit service.

### Audit 9 — Distillation & Upstream Skill-Linking Bottleneck Audit
- **Required Checks:**
  1. **CheckEval Q1–Q4 ablation:** In `rum_checkeval_distilled_10k.jsonl`, check per-criterion score distributions, inter-criterion correlations, and whether `Q2` (transferable skills, mean `+2.09`) vs. `Q1` (mandatory skills, mean `-11.71`) is well-calibrated or biased.
  2. **JobBERT `sim60` noise audit:** Quantify the exact false-link rate in `workbook2_jobbert_sim60_all_pairs.jsonl` (e.g., `"drive the planning process" → "urban planning"`), and test whether a simple `TaxoBell` / `IC` / contextual-coherence link filter fixes `ATSW_v1`'s `0.8085 → 0.7507` drop!

### Audit 10 — Brutal Mock Venue Review & Actionable Remediation Roadmap
Using `ml-paper-writing`, write a **ruthless simulated peer review** from **3 distinct reviewers** (1 Industry RecSys Engineer from LinkedIn/Indeed, 1 IR Evaluation & Statistics Reviewer, 1 NLP/Knowledge-Graph Reviewer) targeting **ACM RecSys / KDD Applied Data Science / ACL Industry / EMNLP Industry**:
- Give an honest rating (`1–10` / `Reject → Accept`), list the **Top 5 Fatal Rejection Reasons**, separate **Claimed vs. Proven**, and deliver a **prioritized fix roadmap** ranked by Impact × Feasibility before final thesis defense / paper submission.

---

## 4. Non-Negotiable Scientific & Engineering Guardrails

1. **NEVER tune or re-select hyperparameters on the already-exposed `479`-pair Workbook-2 Sealed Test (`split == "test"`).** Use it strictly for forensic error dissection (Audits 1, 4, 5). Any *new* method or fix must be evaluated on Dev 5×5 CV, TalentCLEF human labels, or a fresh untouched benchmark split!
2. **Protocol-before-results git discipline:** Commit `research(protocol): ...` BEFORE running any new experiment; never combine protocol + results in one commit. Never `git push` to remote.
3. **Never modify frozen baselines:** Do NOT edit `services/screening_worker/engine.py` (frozen `omega = 0.5` screening study baseline).
4. **Zero absolute home-directory path leaks** in committed code/docs, zero fabricated citations (verify every paper via Semantic Scholar / arXiv / CrossRef), and zero sycophancy — if a finding is weak, inflated, or fragile, say so bluntly.

---

## 5. Exact Kickoff Prompt to Paste into Claude Code

Copy-paste the block below directly into Claude Code at `<WORKSPACE_ROOT>/Project/sprint-matching-integration`:

```text
Activate the `0-autoresearch-skill` (`autoresearch`) workflow right now and set up your `/loop 20m` continuity loop first.

Read `autoresearch/CLAUDE_BRUTAL_AUDIT_AUTORESEARCH_KICKOFF.md`, `autoresearch/research-state.yaml`, and `autoresearch/findings.md` in full.

Your mission is NOT to praise our system — I am still skeptical and want a BRUTAL, zero-sycophancy, Senior-Area-Chair-grade technical audit and SOTA comparison of our Neuro-Symbolic Person-Job Matching component (`ATSW` + `TaxoBell` + `BERT-LS` + 10k KV-Cached CheckEval Distillation + `ModernBERT`/`BGE-m3` Fusion).

Load and route through the exact Tier-1 and Tier-2 skills listed in Section 1 of the kickoff doc (`autoresearch`, `brainstorming-research-ideas`, `creative-thinking-for-research`, `ml-paper-writing`, `academic-plotting`, `knowledge-distillation`, `sentence-transformers`, `faiss`, `long-context`, `ml-training-recipes`).

Systematically execute Audits 1 through 10 in Section 3:
1. Expose random-ranking floors on our small 5–12 item pools + test full-pool retrieval (720–1,000+ candidates).
2. Stress-test LLM-judge label circularity (human-gold TalentCLEF transfer + 40-pair disagreement inspection).
3. Build a verified, brutally honest SOTA comparison against LinkedIn LiRank, LiGNN, LinkSAGE, 360Brew, ConFit v2, DPGNN, and Rank-DistiLLM — and test whether an inductive heterogeneous GNN over ESCO+Djinni beats or complements ATSW.
4. Forensically dissect why ATSW_v1 dropped 0.8085 -> 0.7507 on Test, why MonoGBDT dropped 0.9197 -> 0.8804, and inspect the 5 worst per-job regressions.
5. Run Murphy Brier calibration decomposition & test Platt/Temperature scaling on ModernBERT_10k alone vs. ATSW fusion.
6. Test two-sided reciprocity & downstream Deferred Acceptance allocation impact.
7. Benchmark realistic serving latency (p50/p95) & plot the Latency vs. Quality Pareto frontier.
8. Audit shortcut reliance (structured headers, CV length/verbosity bias, keyword stuffing, fairness perturbation plan).
9. Audit CheckEval Q1–Q4 bias & JobBERT sim60 false-link noise.
10. Deliver a ruthless 3-reviewer mock KDD/RecSys/ACL Industry peer review + prioritized remediation roadmap.

Follow all guardrails in Section 4 (never tune on the already-exposed Sealed Test, commit protocols before experiments, never push to remote, never touch `services/screening_worker/engine.py`, verify every citation).

Produce your deliverables inside `autoresearch/to_human/`:
- `BRUTAL_AUDIT_REPORT.md`
- `SOTA_COMPARISON_MATRIX.md`
- `audit_dashboard.html` (with publication-grade matplotlib/SVG plots)
- `REMEDIATION_ROADMAP.md`
```
