# Step 1 Protocol — ModernBERT-10k Unchanged Weight Recovery, Header Ablation & TalentCLEF Human-Label Check

- **Date locked:** 2026-12-03
- **Addresses Brutal Audit Roadmap Items:** `#5` (TalentCLEF human-label transfer for distilled CE), `#8` (save `model.safetensors` checkpoints), `#3` (Platt calibration on `ModernBERT_10k`), `#9` (text-hash deduplication of distillation pool), and `A8` (header-shortcut ablation).
- **Controlled Change Discipline:** Recipe is **UNCHANGED** from `ModernBERT_Distilled_10k` (2 epochs soft BCE + 0.5 pairwise soft ranking BCE, `T=3.0`, `lr=3e-5`, `max_len=768`, FP32 master + `bf16` autocast; followed by `epochs=6`, `lr=3e-5`, `max_len=1024`, `grad_accum=4`, InfoNCE + `0.3` BCE), with **only** text-hash deduplication against all labeled Test/Dev job descriptions applied to `rum_checkeval_distilled_10k.jsonl`.

## 1. Saved Artifacts
1. `modernbert_10k_zeroshot/` (`bf16` `model.safetensors` + tokenizer + config) — distilled purely on text-hash-deduped `10k` CheckEval pairs (zero gold labels, zero Djinni headers).
2. `modernbert_10k_fulldev/` (`bf16` `model.safetensors` + tokenizer + config + Dev OOF Platt calibrator) — fine-tuned on all `1,269` Dev pairs.
3. `step1_results_and_scores.zip` — Dev 5-fold OOF scores (with headers vs. body-only header-drop ablation), Platt calibration metrics, and full `[10 × 472]` TalentCLEF 2026 `dev/en` score matrices for future `ATSW v2` fusion.

## 2. Single-Shot TalentCLEF 2026 `dev/en` Evaluation (Human Expert Labels)
- **Data:** Zenodo record `19652670`, `TaskA.zip` v0.3.0 (MD5 `431ec3b693ae1ba24fe04793f9c1f750`), `development/en` (`10` queries × `472` résumés = `4,720` pairs, `472` binary expert judgements, random MAP floor `0.111`). Zero tuning on TalentCLEF.
- **Systems Evaluated:**
  - `MB10k_ZeroShot`: distilled checkpoint before any Djinni gold fine-tuning (raw query + raw résumé text).
  - `MB10k_FullDev`: distilled + Djinni gold fine-tuned checkpoint (raw query + raw résumé text).
  - Reference baselines (exact same code as `TC_talentclef_human_labels/code/run_talentclef.py`): `BM25`, `MiniLM`, `RRF(BM25, MiniLM)`.
  - Parameter-free fusion checks: `RRF(BM25, MB10k_ZeroShot)`, `RRF(BM25, MB10k_FullDev)`, `RRF(MiniLM, MB10k_ZeroShot)`.
- **Metrics:** Official `MAP` (primary), floor-normalized `MAP`, `nDCG@10`, `P@10`, `R@100`, `95%` query-bootstrap CI (`B=10,000`, `SEED=295`), exact `2^10` sign-flip paired tests.

## 3. Pre-Registered Falsifiable Predictions
- **P1 (Header/Domain Transfer):** On mostly non-IT TalentCLEF `dev/en` (which lacks Djinni structured headers), `MB10k_ZeroShot` (trained purely on raw JD+CV text) achieves MAP ≥ `MB10k_FullDev` (or within `0.02` MAP).
- **P2 (Human-Label Generalization):** At least one of `{MB10k_ZeroShot, MB10k_FullDev}` beats `BM25` (`0.795` MAP) on TalentCLEF `dev/en` (positive on ≥ `7/10` queries), testing whether Djinni-IT CheckEval distillation transfers to non-IT human judgements.
- **P3 (Lexical Complementarity):** `RRF(BM25, best_MB10k)` improves MAP over `best_MB10k` alone on TalentCLEF `dev/en`.
- **P4 (Djinni Dev Header-Shortcut Check):** Stripping the `Role | Keyword | Exp | Eng` header from Djinni Dev inputs drops `ModernBERT_Distilled_10k` OOF full-list nDCG by `< 0.05` (proving the model primarily uses full JD+CV text rather than header shortcuts alone).

## 4. Guardrails
- Never evaluate or tune on the already-exposed `479`-pair Workbook-2 Test split during this run (Dev OOF + TalentCLEF `dev/en` only).
- Verify MD5 of `TaskA.zip` (`431ec3b693ae1ba24fe04793f9c1f750`) before scoring.
- Never commit TalentCLEF raw texts or model weights into git.
