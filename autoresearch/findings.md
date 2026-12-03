# Findings — Skill-Aware Person-Job Matching & Asymmetric Transferable-Skill Modeling

## 1. Current Understanding (Paper Backbone)
- **Why naive flat transfer fails (`Flat-0.5` / `Flat-0.7`):** On real JobBERT + ESCO extractions (`1,258` Djinni dev pairs, `162` jobs), awarding constant `0.5` or `0.7` credit to non-exact ESCO neighbors *degrades* exact JobBERT coverage (`0.7957 -> 0.7881 / 0.7872`), blows up `@0.25` false positives to `95–96%`, and inflates calibration error (`ECE = 0.284–0.447`).
- **Empirical proof of directional asymmetry:** Across 5 out-of-sample job-grouped CV folds, `Learned-4DOF` independently recovered `exact (1.0) > child->parent (0.90) >> sibling (0.14) > parent->child (0.04) ≈ occupation_related (0.04)`.
- **Substitutes vs. complements cleanly separate without supervision:** On `124,277` disjoint Djinni train+val jobs (strictly excluding test and historical jobs), Algorithm 1 (complement-discounted role inclusion) + Algorithm 3 (syntactic `or`/`/` alternation ratio) achieved 100% separation between canonical tech substitutes (`PostgreSQL/MySQL`, `React/Vue`, `React/Angular`, `AWS/GCP`, `PyTorch/TensorFlow`: `0.24–0.31`) and complements (`Docker/Python`, `SQL/Git`, `Python/Linux`, `React/TypeScript`: `0.10–0.16`).
- **Zero-training ATSW-v1 fixes calibration and lifts JobBERT ranking:** `ATSW-v1` achieved `nDCG@10 = 0.8084` (`+0.0203` over `Flat-0.5`, `p_rand = 0.0297`, `p_holm = 0.238` across 8 simultaneous baselines), cutting `@0.25` FPR by `6x` (`0.95 -> 0.16`) and `ECE` by `3.1x` (`0.284 -> 0.091`).
- **Early neuro-symbolic signal:** Simply fusing `ATSW-5D` with frozen `MiniLM` via 5-fold job-grouped logistic regression lifted `nDCG@10` from `0.8387` to `0.8515` (`+0.0129`, `p = 0.156`) — promising, but underpowered and missing orthogonal deficit/eligibility features (`Gap_core`, `Surplus_narrow`, `Delta_exp`, `Delta_eng`) and stronger long-context neural rankers.

## 2. Patterns and Insights
- **ESCO v1.2.1 has two structural bottlenecks on IT jobs:** (a) severe Sánchez intrinsic IC leaf-compression (`p10 = 0.983` across `14,495` nodes, fixed via Hybrid Djinni-propagated IC to `p10 = 0.749` with 0 monotonicity violations); and (b) modern IT vocabulary lag (`PyTorch`, `React`, `Vue`, `Docker`, `AWS`, `GCP` missing; `TensorFlow` mis-aliased under `computer vision`).
- **JobBERT linker threshold trade-off:** Lowering MiniLM linker cutoff to `0.60` captures `18.4` reqs/job (yielding `ATSW nDCG@10 = 0.8084`) but introduces polysemous noise (`"drive the planning process" -> "urban planning"`); raising to `0.72` drops recall (`10.5` reqs/job) and degrades every method (`ATSW -> 0.7901`). A GISTEmbed contrastive linker + cross-encoder reranker is the principled fix.
- **Statistical power constraint on the 40-job sealed test set:** With `N = 40` unseen test jobs (`479` pairs) and `sigma_Delta ≈ 0.116`, 80% power requires `Delta nDCG@10 >= 0.0527` (`m=1`) or `0.0584` (`m=2`). Therefore ALL model/fusion exploration stays strictly on Dev (`N = 162`, MDE `0.026`), and strictly `m = 2` pre-registered hypotheses touch Sealed Test once.

## 3. Lessons and Constraints (Do Not Repeat)
- Never use `min_valid = 2` vote aggregation when running a single LLM judge (`qwen25-7b`).
- Never generate 1,200-token free-form JSON for large-scale LLM teacher distillation on L4; use **1-token Yes/No CheckEval log-odds** (100x faster, lower variance).
- Never compute complementarity (`Comp_conj`) on candidate resumes (senior resumes accumulate competing stacks across employers).
- Never tune cutoffs or fusion weights outside nested job-grouped CV (Cawley & Talbot, JMLR 2010).
- Never touch `final_labels.csv` `split == "test"` (`479` pairs) until all Dev hypotheses and Colab L4 checkpoints are frozen.

## 4. Open Questions (Active Hypotheses)
- **H1a / H1b:** Do self-supervised **TaxoBell Gaussian Box Embeddings** (`d=64`, trained on ESCO DAG + Djinni disjunctive positives + conjunctive hard negatives) beat Euclidean cosine on held-out ESCO IT placement AND lift symbolic Dev `nDCG@10` / `PR-AUC` when paired with the **8-D Orthogonal ATSW** vector?
- **H3-local:** Does principled fusion (`F1` convex, `F2` shallow monotonic GBDT, `F3` zero-initialized residual gate) over `MiniLM + BM25 + 8-D Orthogonal ATSW + TaxoBell + structured Djinni deltas (Delta_exp, Delta_eng)` achieve statistically significant (`p < 0.05`) gains over `MiniLM` alone on the `162` Dev jobs?
- **H2-colab:** How high do `ModernBERT-base-DAPT` (8K ctx, code-pretrained, CheckEval MarginMSE distilled) and `BGE-reranker-v2-m3` (LoRA) push cold-start `nDCG@10` & `PR-AUC`, and does orthogonal ATSW fusion still add statistically significant lift atop a fine-tuned long-context cross-encoder?
