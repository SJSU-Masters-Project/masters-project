# Brutal audit report — Neuro-Symbolic Person-Job Matching

**Date:** 2026-12-03 · **Protocol:** `experiments/BA_brutal_audit/protocol.md` (commit `ade02e9`, locked before any number below) · **Code:** `experiments/BA_brutal_audit/code/` · **Raw results:** `experiments/BA_brutal_audit/results/` · **Figures:** `audit_dashboard.html`

## Verdict in one paragraph

The pipeline is real and reproducible: all 13 sealed-test nDCG@10 values recompute exactly from the saved predictions. Distilling the 10k CheckEval teacher into ModernBERT is a large, robust effect (Test 0.793 → 0.898, p = 0.0014; it survives floor normalization on both splits). **Almost everything claimed for the symbolic side fails under scrutiny.** Dev pools hold at most 6 candidates, so a random ranker already scores 0.667 nDCG@10 (Test: 0.590). ATSW's Test lift over the neural-only fusion comes from 3 of 33 jobs (9 help, 10 hurt; without the top 3 the mean is −0.016). ATSW's "2.5× better calibration" is matched or beaten by one Platt scaler on ModernBERT alone. ATSW rests on a linker whose links were wrong 29% of the time in a 92-link spot check, and its scores track linked-skill count more than twice as strongly as the labels do. A 40-line training-free PageRank over ESCO ties ATSW on Test. Every Workbook-2 label is an LLM-panel vote. On the one human-labelled set in reach (TalentCLEF 2026 Task A dev, 10 jobs × 472 résumés, expert judgements), ATSW v1 reaches MAP 0.604 against 0.842 for a frozen MiniLM, loses to MiniLM on all 10 jobs, and fusing it into MiniLM lowers MAP on 9 of 10 jobs (p = 0.004).

## Claimed vs proven

| Claim (from findings.md / handoff) | Status after audit | Evidence |
|---|---|---|
| 10k CheckEval distillation lifts ModernBERT and BGE-m3 | **Proven** (on LLM labels) | Floor-normalized Test gain: MB gold-only 0.496 → MB 10k 0.750 |
| 2CE+ATSW beats BGE-m3 zero-shot (H3-2) | **Proven**, but a weak claim: the zero-shot baseline is below MiniLM, and only modestly above a title/keyword heuristic on Dev | §A1, §A2 |
| ATSW adds signal atop 0.90+ cross-encoders | **Dev only.** Dev +0.013 (p = 0.005), but rankings change in just 19/164 jobs. Test: 9 help / 10 hurt, p = 0.53 | §A4 |
| "Exact same +0.0131 ATSW effect on Dev and Test" | **Misleading.** Same mean, different distribution; the Test mean comes from 3 jobs | §A4 |
| ATSW gives 2.5–11× better calibration | **Withdrawn.** Platt on MB10k alone: Test Brier 0.138 / ECE 0.062 vs 2CE+ATSW 0.144 / 0.072 | §A5 |
| MB10k+ATSW 0.9195 is "#1 on Test" | **Descriptive only.** CI [0.881, 0.953] overlaps MB10k's [0.851, 0.939]; vs MB10k p = 0.145 (8 help / 8 hurt) | §A4 |
| ATSW Dev→Test drop (0.809 → 0.751) shows brittleness | **Mostly a floor artifact.** The floor drops 0.077; floor-normalized ATSW goes 0.425 → 0.392 | §A1 |
| MonoGBDT overfit (0.920 → 0.880) | **Plausible.** Floor-normalized 0.759 → 0.708, while every distilled CE rises after normalization | §A4 |
| TaxoBell MRR 0.439 on held-out ESCO leaves | Not re-audited (taxonomy placement, separate from matching) | — |
| Results measure hiring relevance | **Not shown for the CEs.** Workbook-2 labels are LLM-panel votes. On TalentCLEF human labels the symbolic side fails (ATSW 0.604 vs MiniLM 0.842 MAP); the distilled CEs could not be run there (weights not saved) | §A2 |

---

## A1 — Floors, pool size, full-pool reality

**Pools (A1.2).** Dev: 164 evaluable jobs, 5.6 candidates on average, **max 6**, 0 jobs with more than 10. "nDCG@10" on Dev is full-list nDCG. Test: 33 evaluable jobs, 9–13 candidates (31 jobs above 10).

**Random floors (A1.1; 4,000 shuffles per job over the same evaluable jobs).**

| Metric | Dev floor | Test floor |
|---|---:|---:|
| nDCG@10 | **0.667** | **0.590** |
| nDCG@3 | 0.464 | 0.389 |
| P@1 | 0.333 | 0.368 |
| MRR | 0.565 | 0.561 |
| MAP | 0.535 | 0.489 |
| bpref | 0.303 | 0.295 |

**Floor-normalized nDCG@10** `(s − floor)/(1 − floor)` with 95% job-bootstrap CIs:

| System | Dev nDCG@10 [CI] | Dev norm. | Test nDCG@10 [CI] | Test norm. | Test P@1 |
|---|---|---:|---|---:|---:|
| Title/keyword heuristic (no learning) | 0.752 | 0.255 | 0.709 | 0.290 | 0.364 |
| BGE-m3 zero-shot | 0.785 [0.752, 0.818] | 0.353 | 0.772 [0.704, 0.838] | 0.444 | 0.576 |
| ATSW v1 | 0.809 [0.776, 0.840] | 0.425 | 0.751 [0.684, 0.813] | 0.392 | 0.576 |
| MiniLM | 0.853 [0.823, 0.883] | 0.559 | 0.789 [0.721, 0.853] | 0.486 | 0.727 |
| MB 10k | 0.905 [0.879, 0.931] | 0.716 | 0.898 [0.851, 0.939] | 0.750 | 0.788 |
| BGE 10k | 0.902 [0.876, 0.928] | 0.706 | 0.878 [0.821, 0.927] | 0.702 | 0.788 |
| MB10k + ATSW | 0.918* [0.892, 0.942] | 0.753 | 0.920 [0.881, 0.953] | 0.804 | 0.879 |
| 2CE | 0.927* [0.902, 0.949] | 0.780 | 0.897 [0.853, 0.937] | 0.749 | 0.788 |
| 2CE + ATSW (locked) | 0.940* [0.916, 0.960] | 0.819 | 0.910 [0.870, 0.946] | 0.781 | 0.848 |

\* Dev fusion rows are a fixed-C 5-fold OOF re-run with my own fold seed; they differ from the reported nested-CV values by ≤ 0.002. Test rows match the report exactly.

Reading: the distilled CEs sit far above the floor, but the top five systems overlap within their Test CIs. ATSW (0.751) is close to a title/keyword heuristic with no learning (0.709) on Test.

**Full pool (A1.3).** All 1,297 bundle profiles ranked per evaluable job; unjudged = non-relevant (pessimistic: some unjudged CVs are surely relevant). Cross-encoders could not be run (no weights), so this is Stage-1 only.

| Retriever | Dev R@10 | Dev R@50 | Dev R@100 | Dev nDCG@10 | Dev median rank of positives | Test R@10 | Test R@50 | Test R@100 | Test nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniLM | 0.410 | 0.767 | 0.911 | 0.306 | 38 | 0.635 | 0.882 | 0.928 | 0.552 |
| BM25 | 0.533 | 0.743 | 0.802 | 0.393 | 78 | 0.343 | 0.623 | 0.716 | 0.316 |
| Random | 0.011 | 0.030 | 0.077 | 0.004 | 647 | 0.011 | 0.043 | 0.081 | 0.016 |

**My pre-registered prediction (Recall@50 < 0.5) is refuted:** MiniLM keeps 77% (Dev) / 88% (Test) of judged positives in its top 50. Two caveats cut the other way. (1) This pool is only the 1,297 CVs that already appear in labeled pairs, so it is far easier than the real Djinni corpus. (2) With unjudged CVs counted as non-relevant, full-pool nDCG@10 drops to 0.31 (Dev) / 0.55 (Test) for MiniLM, against 0.85 / 0.79 on the labeled pools; only 12% (Dev) / 44% (Test) of MiniLM's top 10 have labels at all. The headline numbers describe reranking a pre-filtered shortlist, not end-to-end matching. A two-stage MiniLM→CE pipeline looks viable at K = 50–100, but judging it needs pooled labels on the newly surfaced CVs (roadmap item 10).

## A2 — Label circularity and shortcut agreement

- **Provenance.** All 1,748 labels carry `label_source ∈ {workbook2_majority, workbook2_unanimous}` (majority-only: 21% of Dev, 23% of Test). Per the kickoff brief these are LLM-panel votes. Workbook 2 §3.1 planned rubric-based **human** labels (one labeler on all pairs, a second on 100 for agreement) and reported test metrics on human labels only; the metrics here do not follow that plan. The distillation teacher (Qwen2.5-7B) is also an LLM, so teacher, student and judge share biases, and part of the +0.10 distillation gain may be LLM-to-LLM agreement.
- **Surface cues in the labels.** When job and CV share the Djinni "Primary Keyword", the positive rate is 32% vs 14% (Dev) and 48% vs 14% (Test); keyword equality alone has AUROC 0.63 / 0.70. A no-learning ranker on title overlap + keyword equality reaches 0.752 Dev / 0.709 Test nDCG@10. The labels reward category match strongly, so a large share of every system's score is category matching, not skill reasoning.
- **Disagreement study (40 Dev pairs with maximal MB10k-vs-ATSW rank disagreement).** MB10k is right on 29, ATSW on 11. Manual read of the top 14: ATSW's misses are skill-dense CVs from the wrong role (QA engineer, business analyst, UI/UX designer, front-end dev) ranked first for back-end, Node, Angular or Azure jobs; ATSW counts linked skills and never looks at role. MB10k's misses are over-qualified seniors (Senior/Lead .NET for an intern job, Senior Java for a junior job) that the labels mark negative; MB10k follows title/keyword match and under-weights seniority. Neither side has an explicit seniority-fit signal. Two of ATSW's "wins" are CVs where the linker found zero skills, i.e. luck. File: `results/disagreement_40.json`.
- **Human-gold transfer (TalentCLEF 2026 Task A dev/en, run after the audit; `experiments/TC_talentclef_human_labels/` (protocol `d3e4fba`, results `eb22992`)).** 10 job queries each rank the full pool of 472 synthetic résumés; the overview paper says the pairs were annotated by expert annotators. Random MAP floor 0.111. MAP: RRF(BM25, MiniLM) 0.851, MiniLM 0.842, RRF(MiniLM, ATSW) 0.800, BM25 0.795, **ATSW v1 0.604**, ESCO exact 0.547, PPR 0.499. ATSW loses to MiniLM on 10/10 queries (p = 0.002) and to BM25 on 9/10 (p = 0.012); fusing ATSW into MiniLM lowers MAP on 9/10 (−0.042, p = 0.004), while fusing BM25 does not (+0.009, p = 0.58). ATSW beats exact ESCO overlap by +0.056 (7/3, n.s.). As on Workbook 2, ATSW tracks the number of linked skills (within-query Spearman 0.21) while the human labels do not (−0.02). Caveats: 10 queries, mostly non-IT jobs (ATSW's substitutability index is Djinni-IT), equal-weight RRF rather than the learned fusion, and the distilled CEs could not be run.

## A3 — SOTA comparison and graph baseline

See `SOTA_COMPARISON_MATRIX.md`. In short: no LinkedIn system (LiRank, LiGNN, LinkSAGE, 360Brew) shares data, labels or task with us, so any numeric comparison would be invalid. The fair academic comparisons (ConFit v2 trained on our data; TalentCLEF human labels) have not been run. The kickoff brief mis-cites DPGNN as SIGIR 2022; it is RecSys 2022.

**Graph reality check (A3.2, exploratory).** Training-free personalized PageRank (α = 0.15) over the undirected ESCO skill graph (13,939 nodes, 6,460 edges); score = cosine of the job's and CV's PPR vectors:

| | Dev | Test |
|---|---:|---:|
| PPR standalone | 0.751 | **0.757** |
| ATSW v1 standalone | 0.809 | 0.751 |
| MB10k + PPR (LogReg, 5-fold) | 0.914 (+0.008 vs MB10k, p = 0.089) | 0.912 (+0.015, p = 0.28) |
| MB10k + ATSW | 0.918 (+0.013, p = 0.020) | 0.920 (+0.022, p = 0.145) |

ATSW beats naive graph propagation on Dev, ties it on Test, and adds about as much on top of MB10k. A learned inductive GNN was **not** trained: with 1,269 labeled Dev pairs and no interaction graph, it would mostly re-learn this propagation.

## A4 — Forensics

**Per-job help/hurt/tie (ΔnDCG@10).**

| Comparison | Dev (164): help/hurt/tie, mean, p | Test (33): help/hurt/tie, mean, p |
|---|---|---|
| 2CE+ATSW vs 2CE | 14/5/145, +0.013, p = 0.005 | 9/10/14, +0.013, p = 0.53 |
| MB10k+ATSW vs MB10k | 14/8/142, +0.013, p = 0.020 | 8/8/17, +0.022, p = 0.145 |
| 2CE+ATSW vs MB10k | 33/8/123, +0.034, p = 0.0001 | 10/11/12, +0.013, p = 0.47 |
| MB10k+ATSW vs 2CE+ATSW | 5/26/133, −0.022, p = 0.0008 | 6/11/16, +0.009, p = 0.27 |

- ATSW leaves the ranking unchanged for ~88% of Dev jobs. On Test the top 5 jobs account for 97% of the positive gain; without the top 3 the mean is **−0.016**.
- Dev and Test disagree on which fusion wins (Dev prefers 2CE+ATSW over MB10k+ATSW at p = 0.0008; Test leans the other way, n.s.). Across all 12 systems the Dev→Test rank correlation is still 0.91, so the coarse ordering generalizes; the fine ordering among fusions does not.
- **Worst Test regressions, MB10k+ATSW vs MB10k:** Java Developer (−0.094, 3 of 13 positive), Front End (Angular) (−0.062), Middle DevOps (AWS) (−0.030), Middle Project Manager (−0.019), Junior DevOps (−0.012). The pattern matches A2: role-agnostic skill credit pulls in adjacent-role CVs.
- **ATSW Dev→Test drop.** The random floor falls 0.077 between splits; ATSW falls 0.058. Floor-normalized, ATSW goes 0.425 → 0.392: a modest drop driven mostly by the larger Test pools.
- **MonoGBDT.** From the reported values: floor-normalized 0.759 (Dev) → 0.708 (Test), while MB10k rises 0.716 → 0.750. That is consistent with overfitting 15 features on 1,269 rows. Its per-pair predictions were not saved, so no further dissection.
- **Profile overlap (new finding).** 148 CVs appear in both Dev and Test; 180 of 479 Test pairs use a CV the models were fine-tuned on with other jobs. The CV's Dev label is weakly predictive (AUROC 0.59; Test positive rate 0.44 if the CV was a Dev positive vs 0.27 for unseen CVs). The trained CEs do **not** exploit it: MB10k AUROC is 0.837 on seen-CV pairs vs 0.895 on unseen. Leakage risk recorded; no evidence of benefit.
- **Duplicate JD (new finding).** One Test job's description text (and two Dev ones) appears in the 10k distillation pool under a different job ID; exclusion was by ID only. The effect is likely negligible (1 of 40 jobs), but the stated exclusion guarantee is false.

## A5 — Calibration (Murphy decomposition, 10 bins; calibrators fit on Dev only)

| System | Test Brier | Reliability ↓ | Resolution ↑ | Test ECE | Dev ECE (OOF) |
|---|---:|---:|---:|---:|---:|
| MB10k raw sigmoid | 0.184 | 0.045 | 0.069 | 0.177 | 0.144 |
| **MB10k + Platt** | **0.138** | 0.011 | 0.083 | **0.062** | 0.021 |
| MB10k + temperature | **0.135** | **0.008** | **0.084** | 0.076 | 0.071 |
| MB10k + isotonic | 0.137 | 0.009 | 0.083 | 0.066 | 0.029 |
| MB10k + ATSW | 0.147 | 0.008 | 0.070 | 0.067 | 0.028 |
| 2CE | 0.141 | 0.009 | 0.078 | 0.075 | 0.048 |
| 2CE + ATSW | 0.144 | 0.009 | 0.074 | 0.072 | 0.046 |

Uncertainty is 0.211 for all. **A one- or two-parameter calibrator on MB10k alone matches or beats both ATSW fusions on Test Brier, reliability and resolution.** The "2.5× lower ECE" compared an uncalibrated sigmoid of raw logits against a logistic-regression output. ATSW's calibration claim should be dropped.

## A6 — Two-sidedness and Deferred Acceptance

Job-proposing DA, capacity 1 per job and per candidate, preferences = model scores, labeled pairs only.

| System | Dev matched precision | Dev gold blocking pairs | Test matched precision | Test gold blocking pairs |
|---|---:|---:|---:|---:|
| Random | 0.198 | 184 | 0.375 | 58 |
| ATSW v1 | 0.409 | 84 | 0.475 | 44 |
| MB10k | 0.534 | 36 | 0.650 | 21 |
| 2CE | 0.560 | 31 | 0.650 | 18 |
| MB10k + ATSW | 0.565 | 27 | **0.725** | **9** |
| 2CE + ATSW | **0.582** | **25** | 0.700 | 12 |
| Gold oracle | 0.664 | 0 | 0.800 | 0 |

Ranking gains carry into allocation roughly in proportion; DA does not saturate. Fill rate is 100% for every system, so it says nothing here. Caveat: the labeled market is tiny (Test: 40 jobs, so one match = 0.025).

**Reverse direction (candidate → job, P@1 over candidates with mixed labels):** Dev (78 candidates): random 0.476, MB10k 0.679, **ATSW 0.718**, MiniLM 0.718, 2CE+ATSW 0.782. Test (22): MB10k 0.909, ATSW 0.727. The reverse direction on Dev is the one place ATSW beats MB10k, with small n.

## A7 — Serving latency

Exact saved architectures (`config.json`), random weights, fp16, Apple MPS, batch 16, synthetic tokens at full length. p50 / p95 in ms per query:

| Model | Params | K=20, 512 tok | K=50, 512 | K=100, 512 | K=20, 1536 | K=50, 1536 | K=100, 1536 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ModernBERT-base CE (MB10k) | 150M | 558 / 624 | 1394 / 1434 | 2789 / 2857 | 1999 / 2291 | 4998 / 5166 | 9964 / 10258 |
| BGE-reranker-v2-m3 CE (BGE10k) | 568M | 1008 / 1133 | 2501 / 2569 | 5006 / 5145 | 3421 / 3937 | 8648 / 8866 | 17524 / 17986 |
| 2CE + ATSW (sum, sequential) | 718M | 1566 / 1758 | 3895 / 4002 | 7795 / 8002 | 5421 / 6228 | 13646 / 14033 | 27488 / 28244 |
| MiniLM bi-encoder: encode query + dot with all 1,297 cached CVs | 23M | 4.4 / 4.6 | | | | | |
| BM25, pure Python, full 1,297 pool | — | 15.5 / 15.6 | | | | | |

The models were trained and evaluated at 1,536 tokens, so the right-hand columns are the honest serving cost: **10.0 s (MB10k) and 27.5 s (2CE) p50 per query at K = 100** on this machine. My prediction (2CE+ATSW p95 > 1 s at K = 100) holds by a wide margin.

Production budgets for this kind of reranking are tens of milliseconds. Every cross-encoder setting here is one to two orders of magnitude over that on this hardware; a datacenter GPU would be several times faster and still over budget at K = 100. **MB10k + ATSW Pareto-dominates 2CE + ATSW**: higher Test nDCG (0.920 vs 0.910) for the ModernBERT cost alone, while 2CE adds BGE-m3's cost on top. ATSW itself was not timed; it is a lookup over pre-linked skills, but the JobBERT extraction + linking it depends on is not free.

## A8 — Shortcuts (within-job Spearman with surface cues)

| Cue | GOLD label | BGE ZS | MiniLM | MB10k | BGE10k | ATSW | MB10k+ATSW | 2CE+ATSW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CV length (Dev) | 0.18 | −0.01 | 0.02 | 0.23 | 0.22 | **0.31** | 0.26 | 0.25 |
| CV length (Test) | 0.10 | −0.08 | −0.01 | 0.21 | 0.19 | **0.26** | 0.22 | 0.24 |
| Linked-skill count (Dev) | 0.24 | 0.07 | 0.16 | 0.33 | 0.26 | **0.55** | 0.38 | 0.35 |
| Title overlap (Dev) | 0.29 | **0.62** | 0.48 | 0.38 | 0.40 | 0.18 | 0.38 | 0.39 |
| Primary keyword equal (Dev) | 0.24 | **0.64** | 0.38 | 0.38 | 0.45 | 0.10 | 0.35 | 0.39 |
| Δ experience (Dev) | 0.24 | 0.06 | 0.09 | 0.24 | 0.32 | 0.16 | 0.24 | 0.30 |

- **ATSW is the most length- and skill-count-biased system** (0.55 vs gold 0.24): it rewards CVs that mention more linkable phrases, and the `rho_hub` guard does not neutralize this. ATSW is therefore the most keyword-stuffable component, the opposite of the brief's hypothesis. A text-level stuffing attack was not run (needs the extraction pipeline and CE weights).
- **The distilled CEs track CV length about twice as strongly as the labels on Test** (0.21 vs 0.10).
- **Zero-shot BGE-m3 is a title matcher** (0.62 vs gold 0.29). Fine-tuning moves every CE toward the label's level of title reliance.
- **Header ablation** for the fine-tuned CEs needs the weights; not run.
- **Fairness plan (not executed):** name-swap counterfactuals following Wilson & Caliskan (AIES 2024) injected into CV headers (Djinni CVs are anonymized), and NYC Local Law 144 impact ratios on top-k shortlists via Uday's audit service, once weights are recovered.

## A9 — Teacher and linker

**CheckEval teacher (10,000 RUM pairs).**
- Mean log-odds: Q1 core −11.7, Q2 transferable **+2.1**, Q3 experience −9.1, Q4 domain −8.3. Q2 says "yes" for 72% of pairs, Q1 for 20%. "Transferable skills: yes" is close to a constant: a lenient criterion, not a calibrated one.
- Inter-criterion correlation 0.73–0.92 (Q1–Q4: 0.92). **The teacher margin is exactly the mean of the four log-odds (r = 1.000)**, so the checklist behaves as one score with four noisy views.
- All criteria rise with CV length (Spearman 0.20–0.40; Q2 0.40). The teacher's length bias reaches the students (A8).
- 3,314 unique JDs and 8,066 unique CVs across 10k pairs.

**JobBERT sim60 linker (100 random unique links; single annotator = Claude, so indicative, not human):** of 92 judgeable links, 40 correct (43%), 25 partial or too generic (27%), **27 wrong (29%, Wilson 95% CI 21–39%)**. Examples: "Assembler" → *assemble machines*; "driving innovation" → *teach driving theory*; "app" → *iOS*; "BaaS communication" → *business communication*; "Rigging" (3D) → *rigging terminology* (construction); "finding the best roles" → *adapt to acting roles*. Eight job-side links store no verbatim quote, so job-side precision cannot be audited from the bundle. Whether a link filter would recover ATSW was not tested (needs re-running extraction).

---

## A10 — Mock review (target: RecSys / KDD ADS / ACL-EMNLP Industry)

**Reviewer 1 — industry RecSys engineer. Score 3/10 (reject).**
The evaluation reranks 6–12 pre-selected candidates against LLM labels. There is no retrieval stage, no behavioral signal, and a two-cross-encoder stack that takes seconds per query on a GPU. The calibration contribution is a solved problem (Platt beats it). The distillation result is interesting but remains LLM-to-LLM agreement until shown on human or outcome labels. I would want a two-stage system over the full Djinni corpus, human or outcome labels, and latency under a stated budget.

**Reviewer 2 — IR evaluation and statistics. Score 3/10 (reject).**
"nDCG@10" on 6-item pools is full-list nDCG with a 0.667 random floor; floors and normalized gains must be reported. The headline incremental claim (ATSW atop CEs) is significant on Dev but 9-vs-10 on Test, with the mean carried by three queries. Dev fusion variants were selected on the same 164 queries used to report them. The pre-registration and exact reproducibility are better than most submissions, but the confirmatory test that matters (H3-1) failed and the text still reads as if it succeeded.

**Reviewer 3 — NLP / knowledge graphs. Score 4/10 (weak reject).**
The asymmetric-transfer idea is reasonable and TaxoBell's held-out-leaf result is the strongest symbolic piece. But ATSW sits on a linker that is wrong roughly 3 times in 10, is the most length-biased component, and is matched on Test by plain PageRank over ESCO. The 4-criterion teacher is effectively one factor. I would want linker precision measured by humans, a fixed linker, and ATSW ablations on human-labeled TalentCLEF.

**Top 5 fatal rejection reasons**
1. No human or behavioral labels: LLM teacher, LLM-panel labels (circularity).
2. Tiny pools with a 0.59–0.67 random floor, reported as nDCG@10 without floors.
3. The incremental symbolic claim does not replicate on Test (9 help / 10 hurt).
4. Calibration and interpretability benefits are matched by trivial baselines (Platt, PPR) or undermined by a 29%-wrong linker.
5. No retrieval stage, and serving costs one to two orders of magnitude over production budgets.

**Venue readiness:** not ready for RecSys / KDD ADS / ACL Industry main tracks. After roadmap items 1–5 (floors, rescoped claims, calibration fix, TalentCLEF human labels), a workshop paper on "LLM-checklist distillation for cold-start reranking, with an honest negative result on symbolic fusion" is realistic.

## What this audit could not do (and why)

| Item | Blocker |
|---|---|
| Stage-2 CE on the full pool; header ablation; stuffing and fairness tests on CEs | Colab checkpoints not saved (only `config.json` + tokenizer) |
| Learned inductive GNN | No interaction graph; replaced by training-free PPR |
| LoRA-rank and 4-bit teacher ablations | Need GPU + weights |
| Re-running ATSW with a filtered linker | Needs the extraction pipeline re-run on Dev |

## Sources

[LiRank](https://arxiv.org/abs/2402.06859) · [LiGNN](https://arxiv.org/abs/2402.11139) · [LinkSAGE](https://arxiv.org/abs/2402.13430) · [360Brew](https://arxiv.org/abs/2501.16450) · [ConFit v2](https://aclanthology.org/2025.findings-acl.661) · [DPGNN](https://arxiv.org/abs/2208.08612) · [Rank-DistiLLM](https://arxiv.org/abs/2405.07920) · [CheckEval](https://aclanthology.org/2025.emnlp-main.796) · [SkillSpan](https://aclanthology.org/2022.naacl-main.366) · [Wilson & Caliskan](https://ojs.aaai.org/index.php/AIES/article/view/31748) · [Sakai 2016](https://static.aminer.org/pdf/20170130/pdfs/sigir/wsby64dh28ioeolu9rzgt5dvmsjmahi3.pdf)
