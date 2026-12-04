# TC: TalentCLEF 2026 Task A dev — human-label check (pre-registered)

Written and committed before any TalentCLEF score was computed. Brutal-audit roadmap item 5 / audit A2.

## Why

Every label in this project comes from an LLM panel (Workbook 2). TalentCLEF 2026 Task A is the only human-labelled job→résumé ranking set in reach: the overview paper (Gasco et al., CLEF 2026, arXiv 2606.31692) states the synthetic candidate–job pairs were "manually annotated by expert annotators". This run asks whether the components we can still execute keep their ordering when the labels come from people instead of an LLM panel.

## Data

- Zenodo record 19652670, `TaskA.zip` v0.3.0, MD5 `431ec3b693ae1ba24fe04793f9c1f750` (verified), CC-BY-4.0. Stored outside the repo; nothing from it is committed.
- Split: `development/en` only. 10 job queries, 472 résumés, 472 binary qrels (420 distinct relevant résumés; 8–112 relevant per query). Test qrels are not released.
- Every query ranks the **full 472-résumé pool** (no pre-filtered pools, unlike Workbook 2).

## Systems (no parameter is fitted on TalentCLEF)

| ID | System | Notes |
|---|---|---|
| S0 | Random | Monte-Carlo MAP / nDCG@10 floor, 10,000 permutations, seed 295 |
| S1 | BM25 | Hand-written, k1 = 1.2, b = 0.75, lowercase `\w+` tokens, same code as audit A1.3 |
| S2 | MiniLM | `all-MiniLM-L6-v2` cosine, default 256-token truncation, same as audit A1.3 |
| S3 | ESCO exact coverage | Share of job ESCO skills also linked in the résumé (JobBERT taggers → MiniLM ESCO linker, sim > 0.6, the production sim60 linker) |
| S4 | ATSW v1 | `score_candidate_job_max_alignment`, `ATSWConfig(tau_sub=0.15)`, hybrid ESCO+Djinni taxonomy, Djinni substitutability index: exactly the Workbook-2 configuration |
| S5 | PPR graph cosine | Audit graph baseline (α = 0.15, 20 iterations, undirected ESCO broader/narrower) over the same links |
| S6 | RRF(MiniLM, ATSW) | Reciprocal rank fusion, k = 60, parameter-free stand-in for "ATSW added to a neural ranker" |
| S7 | RRF(BM25, MiniLM) | Same fusion without the symbolic side, as the control for S6 |

The distilled cross-encoders (ModernBERT/BGE-m3 10k) cannot run: their weights were not saved. They are out of scope.

## Metrics

Primary: **MAP** (the official Task A metric). Secondary: nDCG@10, P@10, R@100. Ties broken by résumé id. 95% CIs from a query bootstrap (B = 10,000, seed 295). Paired comparisons use the exact sign-flip test over all 2^10 sign patterns of per-query MAP differences. With N = 10 queries, only large differences can be resolved; every comparison is reported, significant or not.

## Pre-registered predictions

- **P1.** BM25 MAP ≥ 0.80 and BM25 ≥ MiniLM (synthetic résumés reuse the job's skill vocabulary; an earlier WSCR run on this split measured a lexical comparator at MAP 0.848).
- **P2.** ATSW v1 MAP < both BM25 and MiniLM.
- **P3.** ATSW v1 ≥ ESCO exact coverage, by less than 0.05 MAP (the Djinni substitutability index covers IT skills; most TalentCLEF jobs are not IT).
- **P4.** RRF(MiniLM, ATSW) does not beat MiniLM at p < 0.05, and does not beat RRF(BM25, MiniLM).
- **P5.** PPR graph cosine is within 0.05 MAP of ATSW v1 (it tied ATSW on Workbook 2).

## Exploratory (labelled as such in results)

- Within-query Spearman of each system's score with résumé length (words) and with number of linked skills, against the same correlation for the human labels (shortcut check, mirrors A8).
- Linker coverage: mean linked ESCO skills per job and per résumé; share of résumés with zero links.

## Guardrails

No hyperparameter is chosen on this data. If a pipeline step fails, the fix is limited to I/O and is recorded. No Workbook-2 sealed-test data is touched. `services/screening_worker/engine.py` is neither edited nor imported; only classes from `services/screening_worker/models.py` are imported.
