# Step 3b Protocol — Student Capacity Scaling: `ModernBERT-large` (`395M`) vs. `ModernBERT-base` (`149M`) on Identical Listwise Slates

- **Date locked:** 2026-12-04
- **Single Controlled Experimental Change:** Student encoder `answerdotai/ModernBERT-base` (`149M`) → **`answerdotai/ModernBERT-large` (`395M`)** (`lr = 2e-5` with gradient checkpointing for L4 VRAM safety).
- **Held Strictly Constant (Zero Mining Time):**
  - Exact same `listwise_1250x8_checkeval.jsonl` slates from Step 3a (`1,250` text-hash-deduped unlabeled Djinni jobs × `8` candidates/job = `10,000` pairs scored by 4-bit `Qwen2.5-7B-Instruct`).
  - Exact same ListNet KL-Divergence + `0.5` within-job pairwise soft ranking + `0.25` soft BCE distillation objective (`3` epochs, `T_list=2.5`, `T_bce=3.0`, `grad_accum=2`, FP32 master + `bf16` autocast).
  - Exact same raw no-header text format and 5-fold Dev Gold fine-tuning (`epochs=6`, `lr=2e-5`, `max_len=1024`, `grad_accum=4`, listwise InfoNCE + `0.3` BCE) + Dev OOF Platt calibrator.
  - Exact same TalentCLEF 2026 `dev/en` evaluation (`10` queries × `472` résumés, MD5 `431ec3b693ae1ba24fe04793f9c1f750`). Zero tuning on TalentCLEF; zero touch of already-exposed Workbook-2 Test.

## Pre-Registered Falsifiable Predictions
- **P1 (Zero-Shot Human-Label Capacity Gain):** `MB_Large_Listwise_ZS` (`395M`, 0 gold labels) beats `MB_Base_Listwise_ZS` (`0.8210` MAP) on TalentCLEF `dev/en`.
- **P2 (Human-Label RRF Peak):** `RRF(MiniLM, MB_Large_Listwise_ZS)` beats `RRF(MiniLM, MB_Base_Listwise_ZS)` (`0.8662` MAP).
- **P3 (Djinni Dev Scaling):** `MB_Large_Listwise_FullDev` 5-fold OOF beats `MB_Base_Listwise_FullDev` (`0.9064` full-nDCG, `0.8601` MAP).
- **P4 (Low Verbosity Bias):** `MB_Large_Listwise_ZS` keeps TalentCLEF CV-length Spearman `< 0.15`.
