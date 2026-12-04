# Remediation roadmap (ranked by impact × feasibility)

Scores: impact 1–5 (how much it changes what we can claim), feasibility 1–5 (5 = hours on a laptop). Priority = impact × feasibility. Evidence references point to `BRUTAL_AUDIT_REPORT.md`.

| # | Fix | Why (evidence) | Impact | Feas. | Priority | Effort |
|---:|---|---|---:|---:|---:|---|
| 1 | **Report every headline floor-normalized, with CIs.** Give `(s − floor)/(1 − floor)`, P@1, MAP and 95% job-bootstrap CIs next to nDCG@10; stop writing "@10" for Dev (pools ≤ 6) | A1: random floor 0.667 Dev / 0.590 Test; Dev nDCG@10 is full-list nDCG | 5 | 5 | **25** | 1 h |
| 2 | **Re-scope the ATSW claim** to "small Dev-significant lift that did not replicate on 33 Test jobs (9 help / 10 hurt)". Drop the "same +0.013 effect replicated" wording | A4: Test gain turns negative without the top 3 jobs (−0.016); 2CE+ATSW vs 2CE p = 0.53 | 5 | 5 | **25** | 30 min |
| 3 | **Withdraw the ATSW calibration claim; use Platt/isotonic on the CE** as the calibration layer | A5: MB10k + Platt Test Brier 0.138 / ECE 0.062 beats MB10k+ATSW 0.147 / 0.067 and 2CE+ATSW 0.144 / 0.072 | 4 | 5 | **20** | 1 h |
| 4 | **Default to the single CE (MB10k + ATSW)**; retire the 2-CE stack for serving | A7: equal or better Test nDCG at about a third of the compute; Dev favors 2CE, Test favors 1CE, so there is no evidence the second CE pays for itself | 3 | 5 | **15** | — |
| 5 | **TalentCLEF 2026 Task A dev (human labels): half done.** Non-CE components ran 2026-12-03: ATSW v1 MAP 0.604 vs MiniLM 0.842, and ATSW lowers MiniLM's MAP when fused (9/10 queries). Remaining: run the 10k CEs once the Colab checkpoints are recovered (item 8) | A2 + TC: every Workbook-2 label comes from an LLM panel; TalentCLEF is the only human-label check in reach | 5 | 3 | **15** | Colab |
| 6 | **Fix the skill linker before more ATSW work** (now backed by human labels: on TalentCLEF ATSW tracks linked-skill count, Spearman 0.21, while labels show −0.02): context check on quote↔ESCO label (TaxoBell/IC filter or CE verification), measure precision on 200 human-checked links, re-run ATSW on Dev | A9.2: 29% wrong links (CI 21–39%), 27% more too generic; ATSW correlates 0.55 with linked-skill count vs gold 0.24 | 4 | 3 | **12** | 2 days |
| 7 | **Add role and seniority features to the symbolic side** | A2.2: ATSW ranks QA/BA/designer CVs first for developer jobs; labels penalize over-qualified seniors, which neither side models explicitly | 3 | 4 | **12** | 1 day |
| 8 | **Save model weights and per-pair fused predictions in every Colab run** | Four audit tracks were blocked by missing weights | 4 | 3 | **12** | next Colab run |
| 9 | **Dedupe distillation pools by text hash, not only job ID** | A4: one Test JD text appears in the 10k distillation pool under another job ID | 2 | 5 | **10** | 1 h |
| 10 | **Build a real two-stage benchmark**: Stage-1 retriever over all profiles, Stage-2 CE on the top 50–100, judged by pooling several systems' top-k and labeling the new pairs | A1.3: labeled pools are pre-filtered and tiny | 5 | 2 | **10** | 1 week incl. labeling |
| 11 | **Listwise distillation (Rank-DistiLLM ADR-MSE)** instead of pointwise 1-token BCE; test whether the 4-question checklist beats one question | A9.1: answers correlate 0.73–0.92 and the margin is their mean | 3 | 3 | 9 | Colab |
| 12 | **ConFit v2 trained on our Dev** as the academic baseline reviewers will ask for | SOTA matrix | 3 | 3 | 9 | 2 days |
| 13 | **Fairness counterfactuals** (Wilson & Caliskan name swaps; NYC LL144 impact ratio) with Uday's audit service, once CE weights are recovered | A8 | 3 | 3 | 9 | 2 days |
| 14 | **Power the Test claim**: pre-register a fresh sealed set of ≥ 120 jobs before claiming any incremental fusion effect | A4: N = 33 cannot resolve +0.013 | 4 | 2 | 8 | labeling |

## Do not do

- Do not tune anything else on the 479-pair Test split; this audit has now looked at it too.
- Do not add more fusion variants on the same 164 Dev jobs; the remaining differences are below what 164 jobs resolve once floors are accounted for.
- Do not present PR-AUC/ECE differences between systems without CIs.

## Suggested order

1. Day 1: items 1, 2, 3, 4, 9 (writing and bookkeeping).
2. Days 2–4: items 8 and 5 (recover checkpoints on Colab, TalentCLEF dev run).
3. Days 4–6: items 6 and 7, re-run on Dev only.
4. Week 2: item 10 benchmark design; item 12 ConFit v2 baseline.
