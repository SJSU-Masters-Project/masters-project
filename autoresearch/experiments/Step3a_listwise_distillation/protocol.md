# Step 3a Protocol — Within-Job Listwise Distillation (`Rank-DistiLLM`) vs. Pointwise Distillation (Controlled Single-Variable Run)

- **Date locked:** 2026-12-04
- **Motivation (Direct from Step 1):** In Step 1, pointwise CheckEval distillation (`MB10k_ZeroShot`) scored `0.7439` MAP on human-labeled TalentCLEF `dev/en`, whereas adding just `1,269` pairs of within-job listwise InfoNCE (`MB10k_FullDev`) jumped TalentCLEF by **`+0.0772` MAP (`8/1` queries → `0.8210`)** and `RRF(MiniLM, MB10k_FullDev)` set a new high (`0.8593` MAP). Additionally, dropping Djinni structured headers improved Dev OOF from `0.9124 → 0.9234`.
- **Single Controlled Experimental Change:** Replace pointwise shuffled-pair distillation (`3,333` jobs × `3` pairs, BCE) with **within-job listwise slate distillation** (`1,250` text-hash-deduped unlabeled Djinni jobs × `8` candidates per job = `10,000` pairs: `2` top-0.5% pseudo-pos, `4` RUM `2%–5%` hard negatives, `2` random negatives) trained with **Within-Job Listwise KL-Divergence (ListNet / Rank-DistiLLM) + Within-Job Pairwise MarginMSE**.
- **Held Strictly Constant (Same as Step 1):**
  - Teacher: 4-bit `Qwen2.5-7B-Instruct` (4-criterion 1-token CheckEval `Yes−No` log-odds, exact BPE-aligned KV-prefix cache).
  - Student: `ModernBERT-base` (`149M`), FP32 master weights + `bf16` autocast.
  - Pair budget: `10,000` teacher-scored pairs (`1,250 × 8`).
  - Gold fine-tuning: 5-fold Dev OOF + Full-Dev (`epochs=6`, `lr=3e-5`, `max_len=1024`, `grad_accum=4`, listwise InfoNCE + `0.3` BCE), using **raw no-header text** throughout (eliminating Step 1's header mismatch).
  - Text-hash deduplication against all labeled Dev & Test job descriptions.

## Pre-Registered Falsifiable Predictions
- **P1 (Zero-Shot Human-Label Jump):** `MB10k_Listwise_ZeroShot` (0 gold labels) beats pointwise `MB10k_ZeroShot` (`0.7439` MAP) on TalentCLEF `dev/en` by `≥ +0.04` MAP (`≥ 7/10` queries).
- **P2 (Full-Dev Human-Label Jump):** `MB10k_Listwise_FullDev` beats pointwise `MB10k_FullDev` (`0.8210` MAP) on TalentCLEF `dev/en`, and `RRF(MiniLM, MB10k_Listwise_FullDev)` beats `0.8593` MAP.
- **P3 (Djinni Dev Gain):** `MB10k_Listwise_FullDev` 5-fold OOF beats Step 1's no-header pointwise OOF (`0.9234`, floor-norm `0.7700`, `MAP 0.8882`).
- **P4 (Length-Bias Reduction):** Within-job listwise training reduces CV-length Spearman correlation on TalentCLEF relative to pointwise `MB10k_FullDev` (`+0.320`).

## Saved Artifacts (Reused in Step 3b/3c)
- `listwise_1250x8_checkeval.jsonl` (`1,250` slates × `8` candidates = `10,000` pairs) saved to Google Drive so **Step 3c (`ModernBERT-large`)** reuses the exact same slates in 0 mining time!
- `mb_base_listwise_zeroshot_bf16.zip` & `mb_base_listwise_fulldev_bf16.zip` (`model.safetensors` + Platt calibrator).
- `step3a_listwise_results.zip` (JSON reports + `[10 × 472]` TalentCLEF score matrices + Dev OOF logits).
