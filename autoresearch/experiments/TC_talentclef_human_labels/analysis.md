# TC analysis: TalentCLEF 2026 Task A dev/en (human labels)

Protocol: `protocol.md` (commit `d3e4fba`, before any score). Results: `results/talentclef_dev_en_results.json`. Code: `code/run_talentclef.py`.

Setting: 10 job queries, each ranking the full pool of 472 synthetic résumés; 472 binary expert judgements. Random MAP floor 0.111 (nDCG@10 floor 0.100), far below the Workbook-2 floors (0.667 / 0.590), so this is a real retrieval test. N = 10 queries: CIs are wide and only large gaps resolve.

## Results (MAP, official metric; 95% query-bootstrap CI)

| System | MAP | 95% CI | Floor-norm. | nDCG@10 | P@10 | R@100 |
|---|---:|---|---:|---:|---:|---:|
| RRF(BM25, MiniLM) | **0.851** | 0.756–0.939 | 0.832 | 0.954 | 0.920 | 0.909 |
| MiniLM | 0.842 | 0.723–0.939 | 0.822 | 0.951 | 0.940 | 0.910 |
| RRF(MiniLM, ATSW) | 0.800 | 0.676–0.899 | 0.775 | 0.883 | 0.850 | 0.878 |
| BM25 | 0.795 | 0.673–0.908 | 0.769 | 0.901 | 0.880 | 0.894 |
| ATSW v1 | 0.604 | 0.461–0.732 | 0.554 | 0.726 | 0.740 | 0.773 |
| ESCO exact coverage | 0.547 | 0.402–0.686 | 0.491 | 0.762 | 0.770 | 0.669 |
| PPR graph cosine | 0.499 | 0.336–0.658 | 0.436 | 0.655 | 0.600 | 0.649 |
| Random | 0.111 | — | 0 | 0.100 | — | — |

## Paired tests (per-query MAP, exact sign-flip over 2^10 patterns)

| Comparison | ΔMAP | help / hurt | p |
|---|---:|---|---:|
| BM25 − MiniLM | −0.047 | 4 / 6 | 0.28 |
| ATSW − BM25 | −0.191 | 1 / 9 | **0.012** |
| ATSW − MiniLM | −0.239 | 0 / 10 | **0.002** |
| ATSW − ESCO exact | +0.056 | 7 / 3 | 0.31 |
| PPR − ATSW | −0.105 | 5 / 5 | 0.12 |
| RRF(MiniLM, ATSW) − MiniLM | −0.042 | 1 / 9 | **0.004** |
| RRF(MiniLM, ATSW) − RRF(BM25, MiniLM) | −0.051 | 2 / 8 | **0.021** |
| RRF(BM25, MiniLM) − MiniLM | +0.009 | 6 / 4 | 0.58 |

## Pre-registered predictions

| ID | Prediction | Outcome |
|---|---|---|
| P1 | BM25 ≥ 0.80 and BM25 ≥ MiniLM | **Refuted.** BM25 0.795; MiniLM is higher (0.842, n.s.) |
| P2 | ATSW < BM25 and < MiniLM | **Confirmed.** ATSW loses to MiniLM on all 10 queries |
| P3 | ATSW ≥ ESCO exact, by < 0.05 | **Half.** Direction holds (+0.056, 7/3, n.s.); margin slightly above 0.05 |
| P4 | RRF(MiniLM, ATSW) does not beat MiniLM or RRF(BM25, MiniLM) | **Confirmed, and stronger:** adding ATSW *hurts* MiniLM (9 of 10 queries, p = 0.004) |
| P5 | PPR within 0.05 of ATSW | **Refuted.** PPR is 0.105 below ATSW here (n.s.); the Workbook-2 tie did not carry over |

## Exploratory (not pre-registered)

Within-query Spearman with résumé length / number of linked ESCO skills: human labels −0.03 / −0.02; BM25 0.30 / 0.18; MiniLM 0.05 / 0.13; ESCO exact 0.05 / 0.11; ATSW 0.11 / 0.21; PPR 0.15 / 0.19. As in audit A8, ATSW tracks how many skills the linker found while the human labels do not. BM25 picks up a length bias.

Linker coverage: 11.1 ESCO skills per job (min 3), 17.2 per résumé, no résumé with zero links. The logged `subst_index_coverage_of_job_links = 1.0` is uninformative: the index's lookup covers every ESCO URI, not only skills with Djinni substitution evidence. Ignore it.

## What this means

1. **On the only human-labelled data in reach, the symbolic side is a weak ranker.** ATSW v1 recovers roughly 55% of the floor-to-ceiling gap against 82% for a frozen MiniLM. It never beats MiniLM on any query.
2. **"ATSW adds to a neural ranker" does not transfer.** With parameter-free fusion, ATSW pulls MiniLM down on 9 of 10 queries, while BM25 does not. This is the opposite of the Workbook-2 Dev claim and agrees with the Workbook-2 Test non-replication (A4).
3. **ATSW's taxonomy transfer is worth a little over exact matching (+0.056 MAP, 7 of 10 queries), not significant at N = 10.** It does beat the PPR graph baseline on this data, so the A3 "PPR ties ATSW" result is Workbook-2-specific.

## Limitations

- 10 queries. Nothing smaller than ~0.05 MAP can be resolved, and even ATSW vs ESCO exact is not significant.
- Synthetic résumés with expert judgements, mostly non-IT jobs (cashier, HVAC, paralegal…). The Djinni substitutability index was built on IT postings, so ATSW runs off-domain; this is a transfer test, not a re-run of Workbook 2.
- RRF with equal weights is not the learned LogReg fusion used on Workbook 2, which gave ATSW a small weight. Fitting one here would mean tuning on 10 queries, which the protocol forbids.
- The distilled cross-encoders, the project's best component, could not be run (weights not saved).
- Protocol deviation (wording only): the protocol listed the BM25 tokenizer as `\w+` and also "same code as audit A1.3". The audit code uses `[a-z0-9+#.]+`, and that is what ran.
- An earlier WSCR lexical comparator measured MAP 0.848 on this split. Our BM25 (0.795) is a different implementation and tokenizer, so the two are not expected to match exactly.
