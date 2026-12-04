# Pre-Registered Sealed Test Protocol — H3 (Single-Shot Evaluation)

- **Date locked:** 2026-12-03
- **Sealed test status prior to execution:** UNTOUCHED (`479` pairs, `40` unseen Djinni jobs, `145` employer positives; strict zero job-ID overlap with Dev and unlabeled DAPT/RUM distillation pools).
- **Random seed:** `295`
- **Resampling:** Smucker et al. (CIKM 2007) two-sided paired randomization test (`B = 10,000` permutations) with Holm–Bonferroni correction over strictly `m = 2` confirmatory hypotheses.

## 1. Locked Dev-Selected Winning Configuration (Zero Test Tuning)

Selected strictly on 5×5 nested job-grouped CV across `1,269` Dev pairs (`164` evaluable jobs):

- **Primary Winning Neuro-Symbolic System (`NeuroSymbolic_2CE_ATSW`):**
  - Pipeline: `StandardScaler() -> LogisticRegression(C=0.01, max_iter=1000)` (median nested-CV `C = 0.01`, chosen in 4/5 outer folds).
  - Features (`6-D`, zero demographic or experience/English metadata):
    1. `mb10k`: 5-fold ensemble test score of `ModernBERT-base` distilled on `10,000` RUM CheckEval 1-token pairs + Gold fine-tuning.
    2. `z_mb10k`: Per-job z-scored `mb10k`.
    3. `bge10k`: 5-fold ensemble test score of `BGE-reranker-v2-m3` LoRA (`r=16`) distilled on `10,000` RUM CheckEval 1-token pairs + Gold fine-tuning.
    4. `z_bge10k`: Per-job z-scored `bge10k`.
    5. `atsw_v1`: Zero-training Asymmetric Transferable Skill Weighting score (`tau_sub = 0.15`, ESCO v1.2.1 DAG + `124,277`-job Djinni ESCO+OOV substitutability index).
    6. `z_atsw_v1`: Per-job z-scored `atsw_v1`.
  - Dev 5×5 nested-CV performance: `nDCG@10 = 0.9409`, `PR-AUC = 0.7173`, `Brier = 0.1084`, `ECE = 0.0407` (`p = 0.0221` vs. 2-CE neural-only `0.9279`; `p = 0.0001` vs. `ModernBERT_Distilled_10k` `0.9053`).

## 2. Pre-Registered Confirmatory Hypotheses (`m = 2`, Holm–Bonferroni)

1. **`H3-1` ($\alpha_1 = 0.025$):** `NeuroSymbolic_2CE_ATSW` achieves higher condensed `nDCG@10` on the `40` unseen Sealed Test jobs than the strongest single fine-tuned cross-encoder (`ModernBERT_Distilled_10k`).
2. **`H3-2` ($\alpha_2 = 0.050$):** `NeuroSymbolic_2CE_ATSW` achieves higher condensed `nDCG@10` on the `40` unseen Sealed Test jobs than the off-the-shelf multilingual reranker (`BGE-reranker-v2-m3` Zero-Shot).

## 3. Pre-Registered Descriptive Secondary Benchmarks (Non-Confirmatory)

Reported transparently alongside the primary test (with `nDCG@10`, `bpref`, `PR-AUC`, `Brier`, and `ECE`) without claiming confirmatory significance:
- `BGE_m3_ZeroShot`
- `ATSW_v1_standalone`
- `ModernBERT_GoldOnly` (`0` distilled pairs)
- `BGE_m3_LoRA` (`0` distilled pairs)
- `Frozen_MiniLM`
- `ModernBERT_Distilled_2.5k` & `BGE_m3_Distilled_2.5k_LoRA` (`2,500` distilled pairs)
- `ModernBERT_Distilled_10k` & `BGE_m3_Distilled_10k_LoRA` (`10,000` distilled pairs)
- `SingleCE_ATSW_LogReg`: `ModernBERT_Distilled_10k + ATSW_v1` (`C = 0.05`, 0 metadata; `0.9172` Dev)
- `SingleCE_Full12D_MonoGBDT`: `HistGradientBoostingClassifier(max_depth=3, max_iter=80, lr=0.05, l2=10.0, min_leaf=20, monotonic_cst=MONO_CST)` (`0.9197` Dev, `0.0131` ECE)
- `Neural_2CE_Only_LogReg`: `ModernBERT_Distilled_10k + BGE_m3_Distilled_10k_LoRA` (`C = 0.01`; `0.9279` Dev)
