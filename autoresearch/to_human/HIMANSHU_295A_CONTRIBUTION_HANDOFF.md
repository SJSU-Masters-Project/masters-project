# Individual Contribution & Progress Handoff — CMPE 295A Report

- **Project:** *Beyond Keyword Matching: An Agentic, Auditable System for Candidate-Job Matching and Hiring*
- **Author:** Himanshu Jain
- **Advisor:** Subhankar Dhar, Ph.D. (San José State University, MS Software Engineering)
- **Owned Subsystems (Workbook 2 Scope):** Matching Engine & Baselines (`Sec. 7.3.2`), ESCO Skill Graph & Transferable-Skill Modeling (`Sec. 7.3.4`), Neuro-Symbolic Scoring & Calibration, and Explanation Grounding
- **Date:** December 3, 2026
- **Report Template Alignment:** Written to plug directly into **SJSU 295A Chapters 1–2** (*Project Overview, Proposed Areas of Study & Academic Contribution, Current State of the Art, Project Architecture & Subsystems*) or **IEEE `report.tex` Sections I, II, III, IV, V, and VII**, at journal-submission depth.

---

## 1. Executive Summary & Academic Contribution (Maps to Ch. 1 / IEEE Sec. I)

### 1.1 Problem Context & Gap Left by Workbook 2
In Project Workbook 2 (`Sec. 6.6–6.7`), our team established two empirical gaps on real labor-market data (Djinni + ESCO v1.2.1):
1. **Naive taxonomy grounding fails on real resumes:** Exact ESCO skill overlap was the weakest matcher on both TalentCLEF (`MAP 0.519` vs. `0.848` BM25) and Djinni (`nDCG@10 0.314` vs. `0.516` MiniLM), while flat sibling-transfer heuristics (`Flat-0.5` / `Flat-0.7`) actually *degraded* exact skill coverage (`0.7957 → 0.7881` on fine-grained Djinni pairs), exploded false-positive skill transfer to `95%` (`@0.25` FPR), and miscalibrated scores (`ECE = 0.284`).
2. **Off-the-shelf neural rerankers fail under long-document cold-start shift:** Even a state-of-the-art 568M-parameter multilingual reranker (`BGE-reranker-v2-m3`) suffers severe domain and length shift when applied zero-shot to full Job Description + CV pairs (`nDCG@10 = 0.7846` Dev / `0.7721` Sealed Test — worse than our zero-training symbolic skill matcher on Dev), while supervised fine-tuning on scarce labeled pairs (`1,269` Dev pairs) stalls at `0.8244` (`ModernBERT-base`) / `0.8409` (`BGE-m3` LoRA).

### 1.2 Core Academic Contributions
This component introduces and rigorously validates an **Auditable Neuro-Symbolic Person-Job Matching Engine** strictly over **Djinni + ESCO v1.2.1** (zero external job/resume corpora):

1. **Asymmetric Transferable Skill Weighting (`ATSW`) & Corpus-Calibrated Substitutability:** Replaces symmetric flat transfer with directional Information-Content (`IC_hyb`) Tversky–FaITH taxonomy scoring, transversal-hub and prerequisite-reversal guards (Algorithm 4), an ESCO + Out-of-Vocabulary (`OOV`) tech lexicon, and a `124,277`-job Djinni disjunctive (`OR`) vs. conjunctive (`AND`) substitutability index achieving **`100%` separation** between true substitutes (`PyTorch/TensorFlow`, `React/Vue`, `AWS/GCP`, `PostgreSQL/MySQL`) and complements (`Docker/Python`, `SQL/Git`, `React/TypeScript`).
2. **Hard-Negative Gaussian Box Taxonomy Placement (`TaxoBell`) & Contextual Substitution (`BERT-LS`):** Adapts `TaxoBell` (WWW 2026) with cosine-hard non-ancestor negatives and KL-InfoNCE (`d = 64`) to place unseen IT skills into the ESCO DAG, boosting held-out parent retrieval **MRR by `+85%` relative (`0.2373 → 0.4390`)**, `Hit@5` from `30.3% → 61.3%`, and Mean Rank by **`4.4×` (`109.1 → 24.9`)**, paired with `BERT-LS` (`p = 0.3` embedding dropout) contextual substitution via `JobBERT`.
3. **KV-Prefix-Cached RUM + CheckEval 1-Token Distillation (`0 → 2.5k → 10k` Scaling):** Mines `10,000` strictly non-leaking unlabeled Djinni pairs via Runner-Up Hard-Negative Mining (`ConFit v2`) and extracts 4-criterion atomic `Yes/No` teacher log-odds (`CheckEval`, EMNLP 2025) from 4-bit `Qwen2.5-7B-Instruct` using exact BPE-aligned KV-prefix caching (`6×` speedup, `0` distribution drift). Distilling these soft margins into long-context cross-encoders yields dramatic, cross-architecture monotonic scaling:
   - **`ModernBERT-base` (`149M`):** `0.8882` Dev `nDCG@10` **zero-shot (0 gold labels!)**; `0.8244 → 0.8668 → 0.9053` Dev (`+0.0809`, `p = 0.0001`) and `0.7934 → 0.8258 → 0.8975` on the untouched Sealed Test (`+0.1041`, `p = 0.0014`, `PR-AUC +71%` relative).
   - **`BGE-reranker-v2-m3` LoRA (`568M`):** `0.7846` (ZS) `→ 0.8409` (`0`) `→ 0.8588` (`2.5k`) `→ 0.9021` (`10k`) Dev (`+0.0612` vs. Gold LoRA, `p = 0.0001`), and `0.7721 → 0.8777` Sealed Test (`+0.1056`, `p = 0.0099`).
4. **Principled, Calibrated Neuro-Symbolic Fusion (Zero Metadata):** Combining our distilled cross-encoders with pure zero-training `ATSW_v1` via ultra-regularized L2 Logistic Fusion (`C = 0.01`, zero demographic/experience/English metadata) achieves:
   - **Dev (`164` evaluable jobs, 5×5 nested CV):** **`nDCG@10 = 0.9409`**, **`PR-AUC = 0.7173`**, **`Brier = 0.1084`**, **`ECE = 0.0407`** — a statistically significant **`+0.0131`** over the 2-CE neural-only ensemble (`0.9279`, `p = 0.0221`) and **`+0.0356`** over `ModernBERT_Distilled_10k` alone (`p = 0.0001`). Even a single cross-encoder + pure `ATSW_v1` improves significantly (`0.9053 → 0.9172`, `p = 0.0374`, `3.6×` lower ECE).
   - **Single-Shot Pre-Registered Sealed Test (`479` pairs, `40` unseen jobs, `33` evaluable):** Locked `NeuroSymbolic_2CE_ATSW` achieves **`nDCG@10 = 0.9102`**, **`bpref = 0.7904`**, **`ECE = 0.0719`**, decisively passing pre-registered `H3-2` vs. `BGE-m3` Zero-Shot (`+0.1381`, **`p_holm = 0.0002`**) and replicating Dev's exact `+0.0131` ATSW lift over 2-CE neural-only (`0.8971 → 0.9102`), while single-encoder `ModernBERT_10k + ATSW_v1` hits the highest overall test **`nDCG@10 = 0.9195`** (`+0.0220`) and **`bpref = 0.7942`** (`+0.0452`).

### 1.3 Proposed Areas of Study, Boundaries & Honest Limitations
- **Scope Boundary:** Strictly confined to the **Djinni Recruitment Dataset** (`124,277` train+val postings for unsupervised corpus statistics & RUM distillation; `1,269` Dev pairs across `232` jobs; `479` sealed Test pairs across `40` unseen jobs; zero job-ID overlap) and the **ESCO v1.2.1** taxonomy (`13,939` skills + `556` skill groups = `14,495` DAG nodes). No external commercial/proprietary hiring logs are used.
- **Label Provenance Disclosure:** Fine-grained pair relevance labels (`Workbook-2` dev/test splits) come from our validated multi-judge LLM-panel protocol rather than live employer hire logs; consequently, all claims are framed as **offline benchmark validation** ahead of live user/fairness evaluation.
- **Statistical Power Honesty:** Prior to unsealing Test, Sakai (SIGIR 2016) power analysis established a minimum detectable difference of `MDE ≈ 0.025` on Dev (`N = 164`) vs. `MDE ≈ 0.064` on Sealed Test (`N = 33` evaluable jobs). Consistent with this bound, incremental ATSW gains (`+0.013`) reached significance on Dev (`p = 0.0221`) and replicated in effect size on Test (`+0.0127` / `+0.0131`, `2.5×` lower ECE) while remaining underpowered for confirmatory `H3-1` (`p_holm = 0.474`).

---

## 2. Updated State of the Art / Related Works (Maps to Ch. 1.3 / IEEE Sec. VII)

This section extends Workbook 2's literature review (`Sec. 1.1`) with the 2023–2026 methods directly informing our neuro-symbolic architecture:

1. **Asymmetric Taxonomy Similarity & Self-Supervised Box Embeddings:** Classical intrinsic Information Content (Sánchez et al., 2011) and Feature-based / IC taxonomy metrics such as FaITH (Pirró & Euzenat, 2010) quantify conceptual similarity in DAGs, but symmetric metrics conflate specialization (`PyTorch → Deep Learning`, high transfer) with over-generalization (`Deep Learning → PyTorch`, low transfer). Standard point embeddings struggle to encode antisymmetric `"is-a"` containment; **TaxoBell** (Mishra et al., WWW 2026) resolves gradient instability in box embeddings by modeling taxonomy nodes as diagonal multivariate Gaussians trained via asymmetric KL-divergence energy, enabling reliable placement of unseen OOV skills.
2. **Contextual Lexical Substitution for Domain Skills:** Static distributional embeddings suffer from the **complement-vs.-substitute conflation problem** (e.g., `Docker` and `Python` co-occur heavily in job descriptions yet are complements, whereas `PyTorch` and `TensorFlow` are substitutes). **BERT-LS** (Zhou et al., ACL 2019) addresses this by applying target-word embedding dropout (`p = 0.3`) inside a masked language model (`JobBERT`) to score contextual substitutability without hard masking.
3. **Long-Context Cross-Encoders & Cold-Start Person-Job Matching:** Earlier 512-token bi-encoders truncate full technical CVs and job descriptions, while general-purpose multilingual rerankers like **BGE-M3** (Chen et al., Findings of ACL 2024) exhibit sharp degradation when transferred zero-shot from short-query web search to long asymmetric JD–CV pairs. **ModernBERT** (Warner et al., ACL 2025) introduces native 8,192-token alternating local/global attention with RoPE, while **ConFit v2** (Yu et al., Findings of ACL 2025) demonstrates that **Runner-Up Hard-Negative Mining (RUM)** — sampling near-miss candidates in the `3%–4%` similarity band rather than easy random negatives — is critical for learning fine-grained resume-job discrimination under label scarcity.
4. **Checklist LLM Distillation & Rigorous IR Evaluation:** **Rank-DistiLLM** (Schlatt et al., ECIR 2025, Best Short Paper) shows that distilling LLM ranking signals closes the effectiveness gap between fast cross-encoders and billion-parameter LLMs. To avoid noisy Likert scoring from LLM teachers, **CheckEval** (Lee et al., EMNLP 2025) decomposes evaluation into atomic binary (`Yes/No`) checklist questions whose 1-token log-odds yield calibrated, low-variance supervision. For statistical validity on small-to-medium IR test collections, **Smucker et al.** (CIKM 2007) recommend paired randomization tests (`B = 10,000`) with Holm–Bonferroni family-wise error control, and **Sakai** (SIGIR 2016) provides exact sample-size and MDE power bounds.

---

## 3. Subsystem Architecture & Methodology (Maps to Ch. 2 / Workbook 2 Sec. 7.3.2 & 7.3.4)

### 3.1 Architecture Overview & Team Integration Interfaces

```mermaid
flowchart LR
    U["Uday: Extraction Service\n(JobBERT + ESCO/OOV Linking)"] --> A
    D["Raw JD + CV Text\n(Structured Role/Exp/Eng Header)"] --> B1
    D --> B2

    subgraph H["Himanshu: Auditable Neuro-Symbolic Matching & Explanation Engine"]
        direction TB
        A["Branch A: Symbolic ATSW Engine\nESCO v1.2.1 DAG (14,495 nodes) + OOV Lexicon\nHybrid IC + Directional Tversky-FaITH\n124k-Job OR/AND Substitutability Index\nHard-Neg TaxoBell (d=64) + BERT-LS (p=0.3)"]
        B1["Branch B1: ModernBERT-base (149M)\n10k KV-Cached RUM CheckEval Distilled\n+ 5-Fold InfoNCE/BCE Gold Fine-Tuned"]
        B2["Branch B2: BGE-reranker-v2-m3 LoRA (568M)\n10k KV-Cached RUM CheckEval Distilled\n+ 5-Fold InfoNCE/BCE Gold Fine-Tuned"]
        F["Branch C: Calibrated Neuro-Symbolic Fusion\nStandardScaler + L2 LogReg (C=0.01, 0 Metadata)\nInputs: [mb10k, z_mb, bge10k, z_bge, atsw_v1, z_atsw]"]
        E["Faithful Skill-Graph Explanation Generator\nExact / Containment / Substitute / Deficit + Quotes"]
        A --> F
        B1 --> F
        B2 --> F
        A --> E
    end

    F -->|"Calibrated P(match) + Rank"| ES["Eshan: Deferred Acceptance\nTwo-Sided Allocation Engine"]
    E -->|"Auditable Skill Trails"| ES
    F -->|"Scores & Explanations"| N["Nitish: Screening Interviewer\n& Evaluation Harness"]
    F -->|"Selection Rates & Parity"| UA["Uday: Construction-Stage\nFairness Audit"]
```

### 3.2 Branch A — Symbolic Asymmetric Transferable-Skill Engine (`experiments/atsw/`, `autoresearch/src/taxobell.py`)
1. **Leakage-Free ESCO v1.2.1 DAG + OOV Lexicon:** Constructed a verified `14,495`-node DAG (`13,939` skills + `556` skill groups + `VIRTUAL_ROOT`, verified `0` cycles and `0` IC monotonicity violations) extended with `OOV_TECH_LEXICON` (high-frequency modern tools absent from ESCO, never overriding canonical ESCO URIs).
2. **Directional Asymmetric Transfer (`w_tax`) & Algorithm 4 Guards:** Combines intrinsic Sánchez IC with corpus Djinni IC (`IC_hyb`, weight `0.5`) inside a directional Tversky–FaITH formulation so narrow-to-broad transfer (`child → parent`, e.g., `PyTorch → Deep Learning`) receives high credit while broad-to-narrow transfer (`parent → child`) is penalized. Algorithm 4 enforces transversal-skill hub exclusion (preventing generic soft skills from inflating technical scores) and prerequisite-reversal checks.
3. **124,277-Job Djinni Substitutability Index (`S_sub`):** Scanned `124,277` train+val Djinni job descriptions (strictly excluding `13,802` test + `3,818` historical = `17,620` jobs; zero resumes scanned) for disjunctive (`"React or Vue"`) vs. conjunctive (`"Docker and Python"`) patterns with `balanced_second_order` (`sqrt(inc * sym)`) smoothing and `min_corpus_count` filtering (`tau_sub = 0.15`).
4. **Hard-Negative `TaxoBell` Gaussian Box Embeddings:** Maps each ESCO/OOV node embedding (`all-MiniLM-L6-v2`) to a diagonal Gaussian box $(\mu_u, \sigma_u) \in \mathbb{R}^{64}$ optimized with asymmetric containment $D_{\mathrm{KL}}(P_{\text{child}} \,\|\, P_{\text{parent}})$, disjunctive proximity, conjunctive repulsion, and **50% top-30 cosine-hard non-ancestor parent negatives** inside KL-InfoNCE ($\tau = 0.25$).
5. **Contextual `BERT-LS` Cloze (`p = 0.3`):** Scores directed candidate-to-required skill substitutions in real dev job sentences using `jjzha/jobbert-base-cased` target-word embedding dropout (`p = 0.3`), producing an orthogonal residual coverage channel without masking away target semantics.

### 3.3 Branch B — Long-Context Neural Rankers via KV-Cached RUM + CheckEval Distillation
1. **Strict Non-Leaking RUM Pair Mining (`10,000` Pairs):** Sampled `9,000` eligible unlabeled Djinni jobs (excluding all `17,620` test/historical jobs) and `25,000` CVs, embedded via `all-MiniLM-L6-v2`, and mined `10,000` unique pairs (`1/3` top-0.5% pseudo-positives, `1/3` RUM `3%–4%` hard negatives, `1/3` random negatives).
2. **Exact BPE-Aligned KV-Prefix-Cached CheckEval 1-Token Teacher:** Evaluated 4 atomic criteria per pair using 4-bit `Qwen2.5-7B-Instruct` by extracting exact 1-token log-odds $\ell_k = \text{logit}(\text{"Yes"}) - \text{logit}(\text{"No"})$ across: (i) mandatory core skills, (ii) substitutable transferable skills, (iii) experience/seniority alignment, and (iv) engineering domain fit. Splitting the prompt at the punctuation boundary (`Question:` | ` Does...`) enabled single-prefill KV-cache reuse across all 4 questions (`6×` speedup with `0` token-ID mismatch and identical distribution: `27.7%` uncached vs. `27.1%` KV-cached positive rate, matching Djinni's `~24%` empirical positive rate).
3. **Calibrated Soft-Label Distillation & Gold Fine-Tuning:** Mapped teacher margins to smooth soft targets $\tilde{y} = \sigma(\bar{\ell} / 3.0)$ and trained with soft BCE + within-batch pairwise ranking BCE using **FP32 master weights + `bf16` autocast** (avoiding `bfloat16` AdamW step-rounding underflow), cosine warmup, and gradient accumulation, followed by 5-fold job-grouped listwise InfoNCE + `0.3` BCE calibration fine-tuning (`ModernBERT-base` `149M`, `max_len=1024`; `BGE-reranker-v2-m3` LoRA `r=16`, `568M`).

### 3.4 Branch C — Calibrated Neuro-Symbolic Fusion & Faithful Explanations
Using strict 5×5 nested job-grouped CV on Dev, we compared linear convex blending (`F1`), shallow monotonic GBDT (`F2`, `max_depth=3`, `+1/-1` monotonicity constraints), and L2-regularized Logistic Fusion (`StandardScaler → LogisticRegression(C=0.01)`). The ultra-regularized linear fusion over `[mb10k, z_mb10k, bge10k, z_bge10k, atsw_v1, z_atsw_v1]` (standardized learned weights: `mb10k=0.521, z_mb=0.305, bge10k=0.503, z_bge=0.340, atsw_v1=0.125, z_atsw=0.178`) achieved the highest Dev ranking (`0.9409`), lowest generalization variance on unseen Sealed Test jobs (`0.9102`), well-calibrated probabilities (`ECE 0.041` Dev / `0.072` Test) suitable for Eshan's Deferred Acceptance preferences, and full skill-graph audit trails.

---

## 4. Experimental Progress, Ablations & Final Results

### 4.1 Exp 1A — Held-Out ESCO Taxonomy Placement (`155` Unseen IT Leaves vs. `2,834` Parents)

| Method | MRR | Hit@1 | Hit@5 | Hit@10 | Mean Rank ↓ |
|---|---:|---:|---:|---:|---:|
| Euclidean `all-MiniLM-L6-v2` Cosine | `0.2373` | `13.5%` | `30.3%` | `41.3%` | `109.1` |
| `TaxoBell` (Random Negatives, `H1a`) | `0.2394` | `14.2%` | `40.0%` | `51.6%` | `51.4` |
| **`TaxoBell` (50% Cosine-Hard Negs + KL-InfoNCE, `H1a.2`)** | **`0.4390` (+85% rel)** | **`31.0%` (2.3×)** | **`61.3%` (2.0×)** | **`72.3%`** | **`24.9` (4.4×)** |

### 4.2 Exp 1B — Symbolic ATSW & Substitutability Separation (Strictly Dev, Zero Text Encoder)
- **Corpus Substitutability Separation (`124,277` Djinni postings):** `100%` separation between canonical substitutes (`PostgreSQL/MySQL`, `PyTorch/TensorFlow`, `React/Vue`, `React/Angular`, `AWS/GCP`: `S_sub = 0.243–0.307`) and complements (`Docker/Python`, `SQL/Git`, `Python/Linux`, `React/TypeScript`: `S_sub = 0.096–0.163`).
- **9-Method Dev Ablation (`1,258` JobBERT-`sim60` pairs, `162` jobs):**
  - `Exact JobBERT`: `nDCG@10 = 0.7957`
  - `Flat-0.5`: `0.7881` *(degrades exact coverage)*, `@0.25 FPR = 0.95`, `ECE = 0.2836`
  - `Flat-0.7`: `0.7872`, `@0.25 FPR = 0.96`, `ECE = 0.4468`
  - `Learned-4DOF`: `0.8018` (`PR-AUC 0.4303`, `ECE 0.0469`) — **independently recovered directional asymmetry** across 5 folds: `child→parent = 0.90 >> sibling = 0.14 > parent→child = 0.04 ≈ occ = 0.04`.
  - **`ATSW_v1` (`tau_sub = 0.15`, zero training):** **`0.8084`** (`+0.0203` vs. `Flat-0.5`, `p_rand = 0.0297`), **`6×` lower FPR (`0.16`)**, **`3.1×` lower ECE (`0.0913`)**.
  - **11-D Symbolic (`ATSW + TaxoBell + Eligibility Deltas`, zero text encoder):** `nDCG@10 = 0.8237`, `PR-AUC = 0.5036`, `ECE = 0.0363`.

### 4.3 Exp 2 — Cross-Architecture `0 → 2.5k → 10k` CheckEval Distillation Scaling

| Architecture | Distilled Pairs | Dev Zero-Shot *(0 Gold)* | Dev 5-Fold nDCG@10 (`164` jobs) | Dev PR-AUC | Sealed Test nDCG@10 (`33` jobs) | Sealed Test bpref | Sealed Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ModernBERT-base` (`149M`) | `0` (`GoldOnly`) | ~`0.65` | `0.8244` | `0.4728` | `0.7934` | `0.5956` | `0.4148` |
| `ModernBERT-base` (`149M`) | `2,500` | `0.8497` | `0.8668` (`p=0.0147`) | `0.5869` | `0.8258` | `0.6297` | `0.5764` |
| **`ModernBERT-base` (`149M`)** | **`10,000`** | **`0.8882`** | **`0.9053` (`p=0.0001`)** | **`0.6389`** | **`0.8975` (`p=0.0014`)** | **`0.7490`** | **`0.7103`** |
| `BGE-reranker-v2-m3` (`568M`) | Zero-Shot | `0.7846` | `0.7846` | `0.3898` | `0.7721` | `0.5488` | `0.5077` |
| `BGE-reranker-v2-m3` LoRA | `0` (Gold) | — | `0.8409` | `0.4425` | `0.8582` | `0.6909` | `0.5416` |
| `BGE-reranker-v2-m3` LoRA | `2,500` | — | `0.8588` | `0.5596` | `0.8616` | `0.6836` | `0.6635` |
| **`BGE-reranker-v2-m3` LoRA** | **`10,000`** | — | **`0.9021` (`p=0.0001`)** | **`0.6303`** | **`0.8777` (`p=0.0099`)** | **`0.7636`** | **`0.6271`** |

### 4.4 Exp 3A & 3B — Complete Dev (`164` Jobs) & Single-Shot Sealed Test (`33` Evaluable Unseen Jobs)

| System | Dev nDCG@10 | Dev PR-AUC | Dev ECE ↓ | Test nDCG@10 | Test bpref | Test PR-AUC | Test Brier ↓ | Test ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BGE-reranker-v2-m3` Zero-Shot | `0.7846` | `0.3898` | `0.1546` | `0.7721` | `0.5488` | `0.5077` | `0.2062` | `0.1615` |
| `ATSW_v1` Standalone *(pure symbolic)* | `0.8085` | `0.4193` | `0.0921` | `0.7507` | `0.5119` | `0.3902` | `0.2414` | `0.1717` |
| `Frozen_MiniLM` *(structured headers)* | `0.8531` | `0.5258` | `0.3092` | `0.7891` | `0.5879` | `0.6175` | `0.2636` | `0.3020` |
| `BGE_m3_Distilled_10k_LoRA` | `0.9021` | `0.6303` | `0.0812` | `0.8777` | `0.7636` | `0.6271` | `0.1651` | `0.1070` |
| `ModernBERT_Distilled_10k` | `0.9053` | `0.6389` | `0.1437` | `0.8975` | `0.7490` | **`0.7103`** | `0.1843` | `0.1772` |
| `Neural_2CE_Only_LogReg` *(MB10k + BGE10k)* | `0.9279` | `0.6961` | `0.0307` | `0.8971` | `0.7565` | `0.6864` | **`0.1408`** | `0.0751` |
| `SingleCE_Full12D_MonoGBDT` | `0.9197` | `0.6687` | **`0.0131`** | `0.8804` | `0.7195` | `0.6674` | `0.1430` | **`0.0529`** |
| **`SingleCE_ATSW_LogReg` *(MB10k + ATSW, 0 meta)*** | `0.9172` | `0.6503` | `0.0400` | **`0.9195`** | **`0.7942`** | `0.6618` | `0.1472` | `0.0669` |
| **`NeuroSymbolic_2CE_ATSW` *(Locked Primary Winner)*** | **`0.9409`** | **`0.7173`** | `0.0407` | **`0.9102`** | **`0.7904`** | `0.6748` | `0.1439` | `0.0719` |

### 4.5 Pre-Registered Confirmatory Significance Verdict (`m = 2`, Holm–Bonferroni, Commit `afa37a7`)
- **`H3-2` (`NeuroSymbolic_2CE_ATSW` vs. `BGE-reranker-v2-m3` Zero-Shot): PASSED DECISIVELY** — `+0.1381` nDCG@10 (`0.9102` vs. `0.7721`), `+0.2416` bpref, `Brier 0.2062 → 0.1439`, `ECE 0.1615 → 0.0719`, **`p = 0.0001`, `p_holm = 0.0002`** (well below $\alpha_2 = 0.050$).
- **`H3-1` (`NeuroSymbolic_2CE_ATSW` vs. `ModernBERT_Distilled_10k`): Directionally Positive, Underpowered at `N = 33`** — `+0.0127` nDCG@10 (`0.9102` vs. `0.8975`), `+0.0414` bpref (`0.7904` vs. `0.7490`), `2.5×` lower calibration error (`ECE 0.1772 → 0.0719`), and exact replication of Dev's `+0.0131` ATSW lift over `Neural_2CE_Only` (`0.8971 → 0.9102`); `p_holm = 0.474`, matching our pre-registered Sakai power bound (`MDE ≈ 0.064` at `N = 33`, whereas on Dev `N = 164` ATSW achieved `p = 0.0221` over 2-CE and `p = 0.0374` over single-CE).
- **Generalization Takeaway (Linear vs. Tree Fusion):** Ultra-regularized L2 linear fusion (`SingleCE_ATSW_LogReg = 0.9195` Test, `NeuroSymbolic_2CE_ATSW = 0.9102` Test) generalized cleanly to unseen jobs, whereas the 15-feature `MonoGBDT` slightly overfit on `1,269` Dev rows (`0.9197 → 0.8804`) while maintaining top calibration (`ECE = 0.0529`).

---

## 5. Engineering Artifacts, Verification & Reproducibility Map

All code lives on branch `dpgnn/coordinator` inside `Project/sprint-matching-integration/` (strictly zero edits to the frozen `omega = 0.5` screening study baseline `services/screening_worker/engine.py`):

- **Symbolic ATSW & Substitutability Package:** `experiments/atsw/{taxonomy.py, djinni_corpus_stats.py, substitutability.py, contracts.py, fusion.py, screening_adapter.py, ablations.py, extract_pairs.py}`
- **TaxoBell, Colab L4 Blueprint & Sealed Test Evaluator:** `autoresearch/src/{taxobell.py, build_colab_l4_bundle.py, run_sealed_test_once.py}`
- **Protocol, Trajectory & Visual Reports:** `autoresearch/experiments/H3_sealed_test_protocol.md`, `autoresearch/findings.md`, `autoresearch/data/trajectory.jsonl`, `autoresearch/to_human/progress_report_02.html`
- **Verification:** `194 / 194` unit & integration tests passing (`experiments/atsw`, `dpgnn_model`, `dpgnn_data`, `dpgnn_labels`), `ruff` clean (`backend/ruff.toml`), deterministic seeds (`SEED = 295`), zero test/historical job leakage asserted programmatically before every run.

---

## 6. Verified References (Ready for BibTeX / IEEE `IEEEmybib.bib`)

1. **S. Mishra, S. Srinivasan, S. Bedathur, and T. Chakraborty**, "TaxoBell: Gaussian Box Embeddings for Self-Supervised Taxonomy Expansion," in *Proc. ACM Web Conference (WWW)*, 2026 (arXiv:2601.09633).
2. **B. Warner, A. Chaffin, B. Clavié, O. Weller, O. Hallström, et al.**, "Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference," in *Proc. 63rd Annual Meeting of the Association for Computational Linguistics (ACL)*, 2025.
3. **Y. Lee, J. Kim, J. Kim, H. Cho, J. Kang, P. Kang, and N. Kim**, "CheckEval: A Reliable LLM-as-a-Judge Framework for Evaluating Text Generation Using Checklists," in *Proc. Conf. on Empirical Methods in Natural Language Processing (EMNLP)*, 2025.
4. **X. Yu, R. Xu, C. Xue, J. Zhang, X. Ma, and Z. Yu**, "ConFit v2: Improving Resume-Job Matching using Hypothetical Resume Embedding and Runner-Up Hard-Negative Mining," in *Findings of the Association for Computational Linguistics: ACL 2025*, 2025.
5. **F. Schlatt, M. Fröbe, H. Scells, S. Zhuang, B. Koopman, G. Zuccon, B. Stein, M. Potthast, and M. Hagen**, "Rank-DistiLLM: Closing the Effectiveness Gap Between Cross-Encoders and LLMs for Passage Re-Ranking," in *Proc. 47th European Conference on Information Retrieval (ECIR)*, 2025 (Best Short Paper).
6. **J. Chen, S. Xiao, P. Zhang, K. Luo, D. Lian, and Z. Liu**, "M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation," in *Findings of the Association for Computational Linguistics: ACL 2024*, 2024.
7. **W. Zhou, T. Ge, K. Xu, F. Wei, and M. Zhou**, "BERT-based Lexical Substitution," in *Proc. 57th Annual Meeting of the Association for Computational Linguistics (ACL)*, 2019.
8. **D. Sánchez, M. Batet, and D. Isern**, "Ontology-based information content computation," *Knowledge-Based Systems*, vol. 24, no. 2, pp. 297–303, 2011.
9. **G. Pirró and J. Euzenat**, "A Feature and Information Theoretic Framework for Semantic Similarity and Relatedness," in *Proc. ISWC*, 2010.
10. **M. D. Smucker, J. Allan, and B. Carterette**, "A comparison of statistical significance tests for information retrieval evaluation," in *Proc. ACM CIKM*, 2007.
11. **T. Sakai**, "Statistical Significance, Power, and Sample Sizes: A Systematic Review of SIGIR and TOIS, 2006–2015," in *Proc. ACM SIGIR*, 2016.
