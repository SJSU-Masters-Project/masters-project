# DPGNN Model, Two-Head Text Comparator, Evaluation & ConFit v2 Adapter

Owned slice for Agent 3 (`experiments/dpgnn_model/**`) on branch `dpgnn/model`.

## Architecture & Objectives

- **Dual-Perspective Graph (`graph.py`)**: Implements Yang et al. (RecSys 2022, §3.2) with four entity roles (`c^a`, `c^p`, `j^a`, `j^p`), strictly built from training-split fully judged pairs:
  - Mutual positive `(cand=1, emp=1)` → `(c^a <-> j^p)` and `(j^a <-> c^p)` in $\mathcal{M}$.
  - Confirmed candidate-only `(cand=1, emp=0)` → `(c^a <-> j^p)` in $\mathcal{A}$ (weighted by $\omega$).
  - Confirmed employer-only `(cand=0, emp=1)` → `(j^a <-> c^p)` in $\mathcal{A}$ (weighted by $\omega$).
  - Unknown-side pairs (`None` in either direction) → excluded from primary graph edge typing (never turned into negatives).
  - Same-entity associations `(c^a <-> c^p)` and `(j^a <-> j^p)` included with configurable weight.
- **Scorer & Cold-Start (`models.py`)**:
  - Two explicit directional dot-product scores: $r_{i\to k} = \mathbf{c}_i^a \cdot \mathbf{j}_k^p$ (`candidate_to_job`) and $s_{k\to i} = \mathbf{j}_k^a \cdot \mathbf{c}_i^p$ (`employer_to_candidate`), plus equal-weight mutual score $\hat{y}_{i,k} = \frac{1}{2}(r_{i\to k} + s_{k\to i})$.
  - Unseen (cold-start) entities use documented `zero` (or `train_mean`) preference slot initialization + learned role-specific projections over frozen document embeddings, with zero training interaction edges.
  - `TwoHeadTextComparator` uses identical frozen features, hidden dimension, directional dot-product heads, split, label budget, and losses without graph propagation or ID embeddings to isolate graph gain.
- **Losses (`losses.py`)**:
  - `paper_quadruple_ssl`: Paper Eq. (7) quadruple ranking loss + $\lambda$ · Eqs. (8–9) active/passive InfoNCE contrastive loss.
  - `directional_bpr_v1`: Separately named sparse-data directional pairwise BPR loss trained on confirmed `(pos, neg)` pairs per direction, strictly masking unknown (`None`) judgments.
  - `hybrid_quadruple_directional_ssl`: Combines both where quadruples and directional pairs are available.
- **Two-Direction Evaluation (`metrics.py`)**:
  - Separate `employer_to_candidate` and `candidate_to_job` tables reporting `nDCG@10`, `recall_of_judged_positives@10/50/100`, `topk_judgment_coverage@10`, `MRR`, explicit query counts (including 0-positive query handling), degree-isolate stratification, and paired bootstrap CIs.
  - Strictly separates `same_shortlist_reranking` from `end_to_end_retrieval`.
- **ConFit v2 Adapter (`confit_adapter.py`)**:
  - Inventories local ConFit artifacts and marks the prior inspected 1-epoch Stage-1 HyRe run (RUHM disabled, seed 42, employer qualification labels only) as `smoke` (`eligible_for_head_to_head_win=False`).
  - Exports common Agent 1 + Agent 2 splits for a matched full HyRe+RUHM ConFit v2 run and ingests ConFit `job_id,cv_id,score` CSVs into the shared scoring contract.

## Commands

```bash
# Run full unit & integrity test suite
python -m pytest -v experiments/dpgnn_model/tests

# Inventory local ConFit v2 artifacts
python -m experiments.dpgnn_model confit-inventory --workspace-root "<workspace-root>"

# Train and evaluate on Agent 1 + Agent 2 shared-contract artifacts
python -m experiments.dpgnn_model train-eval \
  --split-manifest <split_manifest.csv> \
  --labels <directional_labels.jsonl> \
  --profile-embeddings <profile_minilm.npz> \
  --job-embeddings <job_minilm.npz> \
  --retrieval-runs <retrieval_runs.csv> \
  --eval-split validation \
  --model-family dpgnn \
  --model-name dpgnn_full \
  --objective-variant hybrid_quadruple_directional_ssl \
  --seed 295 \
  --out-dir <out-dir>
```
