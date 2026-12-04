# SOTA comparison matrix (verified citations only)

Every paper below was checked on 2026-12-03 against arXiv, the ACL Anthology, or the AAAI OJS. No row borrows a number we did not run ourselves: **none of these systems shares a benchmark with ours**, so there is no head-to-head metric column. Any slide that puts our 0.91 next to a LinkedIn number is comparing different tasks, different labels, and pools 100–10,000× larger.

## 1. Systems

| System | Venue (verified) | Task and scale | Labels | What it has that we lack | Fair comparison possible? |
|---|---|---|---|---|---|
| **LiRank** (Borisyuk et al.) | KDD 2024; arXiv 2402.06859 | Production ranking for Feed, Jobs, Ads at LinkedIn; reports +1.76% qualified job applications online | Implicit engagement at billions scale | Residual DCN, calibration, multi-task, quantized serving, online A/B | No: different labels, no public data |
| **LiGNN** (Borisyuk et al.) | KDD 2024 (per arXiv 2402.11139 template and later citations) | Temporal heterogeneous GNN embeddings for downstream rankers; ~1% job-application hear-back lift | Engagement graph | Inductive graph learning, cold-start densification | No |
| **LinkSAGE** (Liu et al.) | arXiv 2402.13430 (KDD'24 submission; proceedings entry not confirmed) | GNN over the job-marketplace graph (billions of nodes) feeding job matching | Engagement | Member–skill–title–company graph | No |
| **360Brew** (LinkedIn) | arXiv 2501.16450 (preprint, v4 Aug 2025) | ~150B decoder-only model for 30+ ranking tasks via text prompts | First-party engagement | One LLM replaces feature engineering | No |
| **ConFit v2** (Yu et al.) | Findings of ACL 2025, pp. 12775–12790; arXiv 2502.12361 | Bi-encoder resume–job matching with hypothetical resume embedding + runner-up hard negatives | Real recruiter outcomes | Full-corpus bi-encoder, both ranking directions | **Partly**: public code; can be trained on our Dev and run on our 1,297-profile pool. Not done |
| **DPGNN** (Yang et al.) | **RecSys 2022** (the kickoff brief says SIGIR 2022; that is wrong); arXiv 2208.08612 | Dual-perspective GNN for two-way person-job fit | Two-sided interaction logs | Models both sides' preferences | Partly: public code, but needs interaction logs Djinni lacks |
| **Rank-DistiLLM** (Schlatt et al.) | ECIR 2025; arXiv 2405.07920 | LLM→cross-encoder distillation; matches the teacher at up to 173× speed | LLM rankings | Listwise ADR-MSE loss, deep rankings, hard negatives | Method only: our distillation is pointwise 1-token BCE, which is the setting Rank-DistiLLM shows to under-perform |
| **CheckEval** (Lee et al.) | EMNLP 2025 main; arXiv 2403.18771 | Boolean-checklist LLM-as-judge for text generation | Human ratings | Validated against humans across 12 judges | Our use is off-label: a 4-question HR checklist never validated against human hiring judgments; its 4 answers correlate 0.73–0.92 |
| **SkillSpan** (Zhang et al.) | NAACL 2022, pp. 4962–4984; arXiv 2204.12811 | Span-level skill extraction (14.5K sentences) | Expert spans | Measured extraction quality | Our linker (sim60) was never measured; our 92-link spot check finds 29% wrong |
| **TalentCLEF 2026 Task A** | CLEF 2026 lab (Workbook 2 ref. [22]) | Job→resume ranking, 10 dev queries × 472 synthetic resumes | **Human expert** | Human labels | **Yes, run for the non-CE components** (`autoresearch/experiments/TC_talentclef_human_labels/` (protocol `d3e4fba`, results `eb22992`)): MiniLM MAP 0.842, BM25 0.795, ATSW v1 0.604. CEs still need recovered weights |
| **Wilson & Caliskan** | AIES 2024, 7(1):1578–1590; arXiv 2407.20371 | Name-swap bias audit of embedding retrievers for resume screening | Controlled counterfactuals | Fairness protocol | Protocol directly reusable for A8 |
| **Sakai** | SIGIR 2016 | Systematic review of significance, power and sample sizes in IR | — | Power analysis practice | Already used for our MDE argument |

Not verified this cycle and therefore **not cited**: InEXIT, APJFNN, JRMPM, SHPJF, GTE-ModernColBERT-v1, TalentCLEF 2025 numbers. Add them only after a lookup.

## 2. Where we stand

| Axis | Industry SOTA | Us | Gap |
|---|---|---|---|
| Label source | Behavioral outcomes (applies, hires, hear-backs) | LLM-panel majority/unanimous votes; Workbook 2's own plan required human labels for reported test metrics | Fundamental |
| Evaluation pool | Full corpus, online A/B | 5.6 (Dev) / 12.0 (Test) candidates per job; random floor 0.667 / 0.590 | Fundamental |
| Retrieval stage | ANN over learned embeddings | None in the evaluated pipeline (see report §A1.3) | Large |
| Latency | Quantized production serving | ModernBERT-base fp16 on MPS: 2.8 s p50 for 100 candidates at 512 tokens | 50–100× |
| Calibration | Dedicated calibration layer | Platt on MB10k alone already beats our fusions on Test Brier | We re-derived a solved problem |
| Two-sidedness | DPGNN / LinkSAGE model both sides | One-sided scores fed to DA; reverse direction measured on 22 Test profiles | Large |
| Interpretability | Limited | ATSW skill credit is inspectable, but 29% of its links are wrong | Our one edge, and it is compromised |

## 3. Comparisons worth running next

1. **TalentCLEF 2026 Task A dev (human labels)**: done for MiniLM, BM25, ESCO exact, ATSW and PPR (ATSW ranks below MiniLM and BM25, above exact ESCO overlap and PPR). Still to do: the 10k cross-encoders once the checkpoints are recovered.
2. **ConFit v2 trained on our Dev**, evaluated on our pools and on TalentCLEF, both directions.
3. **Listwise distillation (ADR-MSE)** vs our pointwise 1-token BCE on the same 10k teacher data.

Sources: [LiRank](https://arxiv.org/abs/2402.06859) · [LiGNN](https://arxiv.org/abs/2402.11139) · [LinkSAGE](https://arxiv.org/abs/2402.13430) · [360Brew](https://arxiv.org/abs/2501.16450) · [ConFit v2](https://aclanthology.org/2025.findings-acl.661) · [DPGNN](https://arxiv.org/abs/2208.08612) · [Rank-DistiLLM](https://arxiv.org/abs/2405.07920) · [CheckEval](https://aclanthology.org/2025.emnlp-main.796) · [SkillSpan](https://aclanthology.org/2022.naacl-main.366) · [Wilson & Caliskan](https://ojs.aaai.org/index.php/AIES/article/view/31748) · [Sakai 2016 PDF (mirror)](https://static.aminer.org/pdf/20170130/pdfs/sigir/wsby64dh28ioeolu9rzgt5dvmsjmahi3.pdf)
