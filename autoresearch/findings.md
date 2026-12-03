# Findings — Skill-Aware Person-Job Matching & Asymmetric Transferable-Skill Modeling

## 1. Current Understanding (Paper Backbone)
- **Finding 1 — Hard-Negative KL-InfoNCE TaxoBell Crushes Euclidean Taxonomy Placement (`H1a.2` PASSED by 4×):**
  - On `155` strictly held-out unseen ESCO IT leaf skills ranked against all `2,834` candidate ESCO parents:
    - Euclidean `MiniLM` cosine: `MRR = 0.2373`, `Hit@1 = 13.5%`, `Hit@5 = 30.3%`, `Hit@10 = 41.3%`, `Mean Rank = 109.1`.
    - Random-negative TaxoBell (`H1a`): cut Mean Rank in half (`51.4`) and lifted `Hit@5` `+9.7 pts`, but stalled on `MRR` (`0.2394`, `+0.0021`) because uniform negatives failed to separate confusable sibling parents.
    - **Hard-Negative KL-InfoNCE TaxoBell (`H1a.2`, 50% top-30 cosine-hard non-ancestor parents, `tau=0.25`, 45s on MPS):** **`MRR = 0.4390` (`+0.2017`, +85% relative!)**, **`Hit@1 = 31.0%` (2.3×)**, **`Hit@5 = 61.3%` (2.0×)**, **`Hit@10 = 72.3%` (+31.0 pts)**, **`Mean Rank = 24.9` (4.4× improvement!)**.
- **Finding 2 — Flat Transfer (`ω = 0.5 / 0.7`) Degrades Screening While Zero-Training ATSW Fixes Calibration:**
  - On `1,258` real JobBERT `sim60` dev pairs (`162` jobs), `Flat-0.5` degrades exact JobBERT coverage (`0.7957 -> 0.7881`) and explodes `@0.25` FPR to `95%` (`ECE = 0.284`).
  - `ATSW-v1` (Hybrid IC + Alg 1 + Alg 3 + Alg 4) achieves `nDCG@10 = 0.8084` (`p_rand = 0.0297` vs Flat-0.5), `6×` lower `@0.25` FPR (`0.16`), and `3.1×` lower `ECE` (`0.091`).
  - `Learned-4DOF` independently confirms directional asymmetry across 5 folds: `child->parent = 0.90 >> sibling = 0.14 > parent->child = 0.04 ≈ occ = 0.04`.
  - Expanding ATSW into a **7-D orthogonal skill vector** (`H1b`, zero text encoder, zero metadata) lifts symbolic ranking to **`nDCG@10 = 0.8167`** (`ECE = 0.0436`); adding Djinni structured eligibility deltas (`Delta_exp, Delta_eng, kw_match`) reaches **`nDCG@10 = 0.8237`, `PR-AUC = 0.5036`, `ECE = 0.0363`** with zero text encoder.
- **Finding 3 — Non-Linear Monotonic Fusion Unlocks Statistically Significant Pure-Skill Lift Over MiniLM (`H3-local`):**
  - Linear convex fusion (`F1`, `+0.0092`, `p = 0.391`) and zero-init residual gate (`F3`, `+0.0066`, `p = 0.570`) underperform because linear blending dilutes confident text matches.
  - **Shallow Monotonic GBDT (`F2`, `max_depth=3`, `+1` coverages / `-1` deficits, strict 5×5 nested job-grouped CV)** conditionally activates orthogonal ATSW skills on ambiguous mid-score pairs:
    - **`F2(MiniLM + Pure 7-D Orthogonal Skills, zero metadata)`**: **`nDCG@10 = 0.8659` (`+0.0273` over MiniLM `0.8387`, `p_rand = 0.0168`)**, `Brier = 0.1447`, `ECE = 0.0241` (**10× lower calibration error** than raw MiniLM!).
    - **`F2(Full Neuro-Symbolic: MiniLM + BM25 + 7-D Skills + 4-D Deltas)`**: **`nDCG@10 = 0.8705` (`+0.0318`, `p_rand = 0.0214`)**, **best `PR-AUC = 0.5987` (`+0.0570`)**, **best `Brier = 0.1319`**.
    - *Honest isolation check:* Against `F2(MiniLM + BM25 + 4-D Deltas without ATSW)` (`nDCG@10 = 0.8723`, `PR-AUC = 0.5975`, `Brier = 0.1334`), adding current noisy JobBERT-`sim60` ATSW slightly improves `PR-AUC` (`+0.0012`) and `Brier` (`-0.0015`) while tying `nDCG@10` (`p = 0.88`).

## 2. Outer-Loop Synthesis & Next Direction (**DEEPEN + GPU PHASE**)
- **Why pure skills beat MiniLM alone (`+0.0273, p=0.017`) yet tied once BM25+Meta were added:** Current JobBERT `sim60` skill linking still has false links (`"drive the planning process" -> "urban planning"`) and lacks contextual BERT-LS Cloze (`Exp 1C`) and long-context cross-encoder backbones (`Exp 2`: `ModernBERT-base` 8K DAPT + 4-bit CheckEval 1-token distillation + `BGE-reranker-v2-m3` LoRA).
- **Next concrete step:** Run `Colab_L4_NeuroSymbolic_Blueprint.ipynb` (`colab_l4_neuro_symbolic_bundle.zip`, 14.9 MiB) on Colab Pro L4 to execute Exp 1C + Exp 2 + Exp 3A on Dev, verify Dev lift, and then flip `RUN_SEALED_TEST_ONCE = True` for the ONE pre-registered sealed-test confirmation (`479` pairs, `40` unseen jobs, `m=2`).

## 3. Lessons and Constraints (Do Not Repeat)
- **Random negatives fail Hit@1/MRR in Gaussian Box taxonomy placement** — always pair KL-InfoNCE with 50% cosine-hard non-ancestor negatives (`+0.202 MRR` jump!).
- **Linear fusion dilutes strong text rankers** — always use shallow monotonic non-linear gating (`max_depth=3`, `+1/-1` constraints) inside nested job-grouped CV.
- Never touch `split == "test"` (`479` pairs) until Colab Exp 3A Dev nested CV locks the final winning configuration.
