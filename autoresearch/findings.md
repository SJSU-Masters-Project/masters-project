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


---

## 4. Outer Loop #2 & #3 — Colab L4 10k CheckEval Distillation & Single-Shot Sealed Test (2026-12-03)

- **Finding 4 — Cross-Architecture `0 → 2.5k → 10k` RUM + CheckEval 1-Token Distillation Scaling (`H2a` PASSED DECISIVELY):**
  - Off-the-shelf web-search reranker `BGE-reranker-v2-m3` (`568M`) suffers severe JD+CV length/domain shift (`0.7846` Dev / `0.7721` Sealed Test), scoring worse than zero-training symbolic `ATSW_v1` on Dev (`0.8085`).
  - Mining `10,000` unlabeled Djinni pairs via Ranked-Uncertainty Sampling (`1/3` top-0.5% pseudo-positives, `1/3` RUM top 3%–4% hard negatives, `1/3` random negatives; strictly excluding sealed test & historical jobs) and extracting 4-criterion `Yes/No` 1-token log-odds via 4-bit `Qwen2.5-7B-Instruct` with exact BPE-aligned KV-prefix caching (`6×` speedup; uncached vs cached distribution identical: positive rate `27.7%` vs `27.1%`) drove massive monotonic scaling on **both** architectures:
    - **`ModernBERT-base` (`149M`):**
      - Zero-shot (0 gold labels!): `0.8497` at `2.5k` → **`0.8882` at `10k`** (`+0.1036` above off-the-shelf `BGE-reranker-v2-m3`!).
      - Dev 5-fold OOF (`164` jobs): `0.8244` (`0`) → `0.8668` (`2.5k`, `p=0.0147`) → **`0.9053` (`10k`, `+0.0809`, `p=0.0001`; `2.5k→10k` `+0.0385`, `p=0.0067`)**; `PR-AUC 0.4728 → 0.6389`.
      - Untouched Sealed Test (`33` evaluable unseen jobs): `0.7934` (`0`) → `0.8258` (`2.5k`) → **`0.8975` (`10k`, `+0.1041`, `p=0.0014`)**; `bpref 0.5956 → 0.7490`; `PR-AUC 0.4148 → 0.7103` (`+71%` rel).
    - **`BGE-reranker-v2-m3` LoRA (`568M`, `r=16`):**
      - Dev 5-fold OOF: `0.7846` (ZS) → `0.8409` (`0`) → `0.8588` (`2.5k`) → **`0.9021` (`10k`, `+0.0612` vs Gold LoRA `p=0.0001`, `+0.1175` vs ZS)**.
      - Untouched Sealed Test: `0.7721` (ZS) → `0.8582` (`0`) → `0.8616` (`2.5k`) → **`0.8777` (`10k`, `+0.1056` vs ZS, `p=0.0099`)**; `bpref 0.5488 → 0.7636`.
- **Finding 5 — Pure Symbolic `ATSW_v1` Adds Statistically Significant Lift & 2.5–11× Better Calibration Even Atop `0.90+` Cross-Encoders (`H3-dev` PASSED):**
  - On Dev (`164` jobs, zero metadata):
    - `SingleCE_ATSW_LogReg (MB10k + ATSW_v1)`: `0.9053 → 0.9172` (**`+0.0119`, `p = 0.0374`**), `ECE 0.1437 → 0.0400` (`3.6×` better).
    - `F2_MonoGBDT (MB10k + Full12D)`: `0.9053 → 0.9197` (`+0.0143`, `p = 0.0576`), `PR-AUC 0.6687`, **`ECE = 0.0131` (`11×` better calibration!)**.
    - **`NeuroSymbolic_2CE_ATSW (LogReg C=0.01 over MB10k + BGE10k + ATSW_v1, zero metadata)`**: **`nDCG@10 = 0.9409`** (**`+0.0131`** over `Neural_2CE_Only` `0.9279`, **`p = 0.0221`**; **`+0.0356`** over `MB10k` alone, **`p = 0.0001`**), **`PR-AUC = 0.7173`**, **`Brier = 0.1084`**, **`ECE = 0.0407`**.
- **Finding 6 — Single-Shot Pre-Registered Sealed Test Verdict (`479` Pairs, `40` Unseen Jobs, `33` Evaluable; Commit `afa37a7`):**
  - **`H3-2` PASSED DECISIVELY (`p = 0.0001`, `p_holm = 0.0002`):** Locked `NeuroSymbolic_2CE_ATSW` achieved **`nDCG@10 = 0.9102`** vs. off-the-shelf `BGE-reranker-v2-m3` Zero-Shot **`0.7721`** (**`+0.1381` nDCG@10**, `+0.2416` bpref, `Brier 0.2062 → 0.1439`, `ECE 0.1615 → 0.0719`).
  - **`H3-1` Directionally Positive, Underpowered at `N = 33` (`p_holm = 0.474`):** Locked `NeuroSymbolic_2CE_ATSW` (`0.9102`, `bpref 0.7904`, `ECE 0.0719`) outperformed both `ModernBERT_Distilled_10k` (`0.8975`, `bpref 0.7490`, `ECE 0.1772`; **`+0.0127` nDCG@10, `+0.0414` bpref, `2.5×` lower ECE**) and `Neural_2CE_Only` (`0.8971 → 0.9102`, **exact same `+0.0131` ATSW effect size** as Dev's `+0.0131`!). As predicted *a priori* by our Sakai (SIGIR 2016) power bound (`MDE ≈ 0.064` at `N=33` vs `0.025` at `N=164`), a `+0.013` incremental effect cannot reach significance at `N = 33`.
  - **Generalization Lesson (Linear vs Tree Fusion):** Ultra-regularized linear Neuro-Symbolic fusion generalized cleanly (`SingleCE_ATSW_LogReg` hit **`0.9195` nDCG@10** and **`0.7942` bpref** — #1 overall on Sealed Test, `+0.0220` over `MB10k` alone!), whereas 15-feature `MonoGBDT` slightly overfit on `1,269` Dev rows (`0.9197` Dev → `0.8804` Test, though preserving best calibration `ECE = 0.0529`).
- **Critical Engineering Lessons Logged:**
  - Always train HuggingFace cross-encoders with **FP32 master weights + `torch.amp.autocast("cuda", dtype=torch.bfloat16)`** — pure `bf16` weights round AdamW `lr=2e-5` updates to zero (`0.7783` frozen vs `0.8244` FP32 master).
  - Always scale LLM `Yes−No` teacher log-odds (`±15`) via temperature-scaled soft probabilities (`sigmoid(margin / 3.0)`) + pairwise soft ranking BCE rather than raw unscaled MSE (`loss=262`).
  - For KV-prefix-cached multi-question CheckEval scoring, align the split right after a punctuation boundary (`Question:` | ` Does...`) and assert exact token-ID + logit equivalence on batch 0.

---

## 5. Outer Loop #4 — Brutal Adversarial Audit (2026-12-03, protocol `ade02e9`; supersedes parts of §1–4)

Full report: `to_human/BRUTAL_AUDIT_REPORT.md`. Reproduction gate passed (13/13 Test values exact).

- **Holds:** 10k CheckEval distillation is the real result (Test floor-normalized nDCG 0.496 → 0.750 for ModernBERT). H3-2 holds.
- **Floors:** Dev pools ≤ 6 candidates (nDCG@10 = full-list nDCG); random floor 0.667 Dev / 0.590 Test. Always report floor-normalized gain and CIs.
- **ATSW-on-top-of-CE does not replicate:** Test 9 help / 10 hurt vs 2CE (p = 0.53); mean carried by 3 jobs (−0.016 without them). On Dev it changes rankings in only 19/164 jobs. The earlier "exact same +0.0131 effect" wording is withdrawn.
- **Calibration claim withdrawn:** MB10k + Platt (fit on Dev) has Test Brier 0.138 / ECE 0.062, better than both ATSW fusions.
- **ATSW is the most shortcut-prone component:** within-job ρ with linked-skill count 0.55 (gold 0.24), with CV length 0.31 (gold 0.18). It ignores role; its errors are skill-dense wrong-role CVs.
- **Linker:** 29% of 92 spot-checked sim60 links are wrong (CI 21–39%), 27% partial.
- **Teacher:** CheckEval margin = mean of the 4 log-odds (r = 1.000); criteria correlate 0.73–0.92; Q2 says yes 72% of the time.
- **Graph:** training-free ESCO PageRank ties ATSW on Test (0.757 vs 0.751) and adds about as much to MB10k.
- **DA:** ranking gains carry into DA matched precision (Dev: MB10k 0.534 → 2CE+ATSW 0.582; oracle 0.664). Not saturated.
- **Leakage checks:** 148 CVs shared by Dev and Test (no evidence the CEs exploit it); 1 Test JD text duplicated in the distillation pool under another ID.
- **Full pool (1,297 labeled-pool CVs, Stage-1 only):** prediction refuted, since MiniLM keeps 77% / 88% of judged positives in its top 50 (Dev / Test). But nDCG@10 with unjudged = non-relevant falls to 0.31 / 0.55, and only 12% / 44% of MiniLM's top 10 are judged. Headline numbers describe reranking a pre-filtered shortlist.
- **Latency (MPS, fp16, 1,536 tokens as trained, K = 100):** MB10k 10.0 s p50, 2CE 27.5 s p50; MiniLM bi-encoder over the full pool 4.4 ms. MB10k+ATSW Pareto-dominates 2CE+ATSW on Test.

### Lessons and constraints added
- Never claim calibration gains for a fusion without a Platt/isotonic baseline on the strongest single model.
- Never call Dev nDCG "@10" when pools are ≤ 6; always give the random floor.
- Save CE weights and per-pair fused predictions from every Colab run; four audit tracks were blocked without them.
- Exclude by text hash, not only by ID, when building unlabeled pools.

### Open questions (next direction: PIVOT to human labels)
- ~~Does anything here hold on human labels (TalentCLEF 2026 Task A dev)?~~ Answered for the non-CE components in §6; the distilled CEs remain untested on human labels.
- Does a linker fix + role/seniority features make ATSW add signal on Test-like pools?
- Does listwise distillation beat pointwise 1-token BCE on the same teacher data?

## 6. TalentCLEF 2026 Task A dev/en: first human-label check (2026-12-03)

Protocol `d3e4fba` before results `eb22992`; `experiments/TC_talentclef_human_labels/`. 10 jobs, each ranking the full pool of 472 synthetic résumés judged by expert annotators; random MAP 0.111.

- **MAP:** RRF(BM25, MiniLM) 0.851 · MiniLM 0.842 · RRF(MiniLM, ATSW) 0.800 · BM25 0.795 · ATSW v1 0.604 · ESCO exact 0.547 · PPR 0.499.
- **ATSW is a weak standalone ranker on human labels:** it loses to MiniLM on 10/10 jobs (p = 0.002) and to BM25 on 9/10 (p = 0.012).
- **ATSW does not add to a neural ranker here:** equal-weight RRF with MiniLM lowers MAP on 9/10 jobs (−0.042, p = 0.004); RRF with BM25 does not (+0.009, p = 0.58).
- **Taxonomy transfer helps a little over exact matching** (+0.056, 7/3, n.s.), and on this data ATSW beats the PPR graph baseline (+0.105, n.s.). The A3 "PPR ties ATSW" result was Workbook-2-specific.
- **Shortcut replicated on human labels:** ATSW's within-job Spearman with linked-skill count is 0.21; the human labels' is −0.02.
- **Predictions:** P2 and P4 confirmed (P4 more strongly than predicted); P1 refuted (MiniLM ≥ BM25, BM25 0.795 < 0.80); P5 refuted; P3 half (direction right, margin 0.056 > 0.05).

### Lessons and constraints added
- The symbolic side's Workbook-2 gains do not survive the move to human labels, a full pool and non-IT jobs. Any further ATSW claim must be made on TalentCLEF-style data, not on Workbook 2 alone.
- MiniLM is a strong full-pool first stage on TalentCLEF (MAP 0.842, R@100 0.91); a two-stage design with MiniLM retrieval is viable.

### Open questions
- Do the distilled 10k CEs keep their lead on human labels? (Blocked: weights not saved.)
- Is ATSW's TalentCLEF weakness the linker (29% wrong links), the off-domain substitutability index, or the max-alignment scoring itself? A linker-precision check on TalentCLEF texts would separate the first from the rest.
