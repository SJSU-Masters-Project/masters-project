# Protocol: H1a & H1b — TaxoBell Gaussian Box Embeddings + 8-D Orthogonal ATSW

**Locked before execution.** Strict dev-only evaluation (ZERO sealed test access).

## Hypotheses & Falsification Triggers
- **H1a (Intrinsic Held-Out 10% ESCO IT Leaf Placement):**
  - *Mechanism:* An inductive axis-aligned Gaussian Box encoder `f_theta(MiniLM_text) -> (mu, diag(sigma^2))` trained self-supervised on ESCO v1.2.1 multi-parent DAG edges + Djinni disjunctive `"X or Y"` positives + Djinni conjunctive `"X and Y"` hard negatives encodes asymmetric containment (`D_KL(child || parent)`) better than symmetric Euclidean point-vector cosine (`MiniLM`).
  - *Evaluation:* Hold out 10% of ESCO IT/digital skill leaves (fixed seed 295, strictly removed from training edges). Rank all candidate parent concepts in ESCO for each held-out leaf; report `MRR`, `Hit@1`, `Hit@5`, `Hit@10`, and `Mean Rank` for TaxoBell (`-D_KL`) vs. Euclidean MiniLM cosine.
  - *Falsification Trigger:* TaxoBell fails to beat Euclidean MiniLM cosine by `>= +0.05 MRR` on held-out ESCO IT leaves.
  - *Sanity Diagnostic:* Verify conjunctive complements (`Docker/Python`, `SQL/Git`, `Python/Linux`) have strictly higher KL/Bhattacharyya separation than disjunctive substitutes (`PostgreSQL/MySQL`, `React/Vue`, `AWS/GCP`), and verify child→parent containment exceeds parent→child containment.

- **H1b (Downstream Symbolic Cold-Start Ranking with 8-D Orthogonal ATSW on 162 Dev Jobs):**
  - *Mechanism:* Replacing flat/univariate transfer credit with the 8-dimensional orthogonal ATSW feature vector (`Cov_exact`, `Cov_TaxoBell`, `Cov_ATSW_sub`, `Cov_OOV`, `Gap_core`, `Surplus_narrow`, `rho_hub`, `Delta_exp`, `Delta_eng`) captures missing critical requirements, upward specialization, and structured eligibility without conflating exact matches with transfer credit or transversal hubs.
  - *Evaluation:* Strict 5×5 job-grouped nested CV on the 1,258 JobBERT `sim60` dev pairs (`162` evaluable jobs, `230` total jobs). Compare standalone `ATSW-v1` (`0.8084` nDCG@10, `0.4205` PR-AUC), `ATSW + TaxoBell KL`, and `8-D Orthogonal ATSW` (with and without structured `Delta_exp / Delta_eng` so pure skill-only vs skill+metadata lift are reported transparently!).
  - *Falsification Trigger:* Removing TaxoBell KL or conjunctive hard negatives fails to degrade Dev metrics, or 8-D Orthogonal ATSW fails to beat `ATSW-v1` (`0.8084` nDCG@10 / `0.4205` PR-AUC).
