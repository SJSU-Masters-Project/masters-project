# Protocol: H3-local — Principled Neuro-Symbolic Fusion (F1 / F2 / F3) on 162 Dev Jobs

**Locked before execution.** Strict 5×5 job-grouped nested CV on the 1,258 JobBERT `sim60` dev pairs (ZERO sealed test access).

## Hypotheses & Ablation Isolation
We test whether principled neuro-symbolic fusion over orthogonal ATSW + TaxoBell features beats `Frozen MiniLM` alone (`nDCG@10 = 0.8387`, `PR-AUC = 0.5417`) while cleanly separating pure skill transfer from structured Djinni metadata:

1. **Ablation Slice A (Pure Skill Transfer atop Text):** `MiniLM + 7-D Orthogonal Skills (ATSW + TaxoBell)` vs. `MiniLM` alone.
2. **Ablation Slice B (Full Neuro-Symbolic + Structured Eligibility):** `MiniLM + BM25 + 7-D Orthogonal Skills + 4-D Structured Eligibility (Delta_exp, Delta_eng, exp_deficit, kw_match)` vs. `MiniLM` alone AND vs. `MiniLM + BM25 + Structured Eligibility (no ATSW)`.
3. **Fusion Families Compared Inside Identical 5×5 Job-Grouped Nested CV:**
   - **F1 (Per-Job Z-Scored Convex Fusion):** `(1 - lam) * z(s_MiniLM) + lam * z(s_ATSW_TaxoBell)` with `lam` tuned strictly inside inner folds.
   - **F2 (Shallow Monotonic GBDT):** `HistGradientBoostingClassifier(max_depth=3, monotonic_cst=...)` enforcing `+1` on coverages / `MiniLM` / `BM25` / `delta_exp` / `delta_eng` / `kw_match` and `-1` on `gap_core_deficit` / `rho_hub` / `exp_deficit_flag`, L2 leaf regularization tuned in inner folds.
   - **F3 (Zero-Initialized Residual Gated Fusion):** `s = s_text + g(s_text, phi) * MLP_zero(phi)` where the final linear layer is zero-initialized (protecting structurally against negative transfer) and trained with pairwise ranking margin loss + L2 weight decay inside inner folds.

## Evaluation Metrics & Falsification Trigger
- Primary: query-level `nDCG@10` (`162` evaluable dev jobs) + `PR-AUC`, `Brier`, `ECE`.
- Significance: Smucker et al. (CIKM 2007) paired randomization (`B = 10,000`) + Holm–Bonferroni correction across fusion families vs. `Frozen MiniLM`.
- Falsification Trigger: None of F1/F2/F3 beats `Frozen MiniLM` (`0.8387`) in strict 5×5 job-grouped nested CV.
