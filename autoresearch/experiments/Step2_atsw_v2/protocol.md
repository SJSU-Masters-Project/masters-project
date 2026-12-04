# Step 2 Protocol — ATSW v2 (Occupation-Coherence Link Pruning + IC Bidirectional F-Beta + ESCO Occupation Role Gate)

- **Date locked:** 2026-12-04
- **Addresses Brutal Audit Findings:** `A9.2` (`29%` out-of-domain JobBERT `sim60` link errors like `"Assembler" -> assemble machines`), `A8` (ATSW v1 `0.55` skill-count length shortcut on Djinni / `0.21` on TalentCLEF), and `A2.2` (role-agnostic ranking pulling QA/BA/designer CVs above backend developers).
- **Strict Anti-Leakage Discipline:**
  - All design choices and hyperparameters (`beta`, `gamma`, `coh_power`) are developed and selected **strictly on Workbook-2 Dev (`164` evaluable jobs, 5-fold job-grouped CV) ONLY**.
  - **Workbook-2 Sealed Test (`479` pairs)** is NOT touched.
  - **TalentCLEF 2026 `dev/en` (`10` human-labeled queries × `472` résumés)** is NOT touched during development; the single frozen Dev-winning `ATSW v2` configuration is evaluated **ONCE** on TalentCLEF after locking its frozen hyperparameters in git.

## 1. Pure Symbolic ESCO-Native Architecture (`ATSW v2`, Zero Extra Neural Models, Zero Metadata)
1. **ESCO Occupation-Space Projection (`3,039` ESCO v1.2.1 occupations):**
   - Build sparse skill-to-occupation matrix $M$ (`essential_skill = 1.0`, `optional_skill = 0.4`, skill-weighted by `IC_hyb(s)`, column-normalized by occupation degree).
   - Document occupation profile: $\mathbf{o}(D) = \text{unit}(\sum_{s \in D} M_{s,:})$.
   - **Occupation-Coherence Link Weighting:** For every linked skill $s \in D$, compute leave-one-out document coherence $\text{coh}(s, D) = \max(0, \cos(M_{s,:}, \mathbf{o}(D \setminus \{s\})))$. Out-of-domain linker hallucinations (e.g., `"assemble machines"` in a software CV) receive near-zero coherence weight automatically without any neural model.
2. **IC-Weighted Bidirectional $F_\beta$ Alignment (Kills Recall-Only Skill-Count Shortcut):**
   - Weighted Job Coverage (Recall): $R_{\text{IC}}(C \to J) = \frac{\sum_{r \in J} \alpha_r \max_{c \in C} \alpha_c^{\text{pen}} w(c \to r)}{\sum_{r \in J} \alpha_r}$, where $\alpha_s = \text{IC}_{\text{hyb}}(s) \cdot \text{coh}(s, D)^p$.
   - Weighted Candidate Focus (Precision): $P_{\text{IC}}(C \to J) = \frac{\sum_{c \in C} \alpha_c \max_{r \in J} w(c \to r)}{\sum_{c \in C} \alpha_c}$.
   - Harmonic Combination: $F_\beta = \frac{(1 + \beta^2) P_{\text{IC}} R_{\text{IC}}}{\beta^2 P_{\text{IC}} + R_{\text{IC}}}$.
3. **ESCO Occupation Role Gate:**
   - $\text{Occ}_{\cos}(C, J) = \cos(\mathbf{o}(C), \mathbf{o}(J))$.
   - Final pure symbolic score: $\text{ATSW}_{\text{v2}}(C, J) = (1 - \gamma) F_\beta(C, J) + \gamma\,\text{Occ}_{\cos}(C, J)$.

## 2. Dev-Only Grid (Strictly 5-Fold Job-Grouped CV on Workbook-2 Dev)
- `beta` $\in \{0.5, 1.0, 1.5, 2.0\}$
- `gamma` $\in \{0.0, 0.2, 0.35, 0.5\}$
- `coh_power` $\in \{0.0, 0.5, 1.0\}$
- **Selection Criterion on Dev:** Maximize 5-fold CV floor-normalized nDCG subject to slashing within-job skill-count Spearman correlation below `0.25` (down from `0.55` in `ATSW v1`).

## 3. Pre-Registered Predictions
- **P1 (Shortcut Elimination on Dev):** `ATSW v2` cuts within-job skill-count Spearman correlation on Workbook-2 Dev from `0.55` to `< 0.25`.
- **P2 (Dev Standalone Gain):** `ATSW v2` beats `ATSW v1` (`0.8085`, floor-norm `0.425`) on Workbook-2 Dev (`p < 0.05`, Smucker paired randomization `B=10,000`).
- **P3 (Human-Label Transfer — TalentCLEF Once Frozen):** Frozen `ATSW v2` beats `ATSW v1` (`0.604` MAP) on TalentCLEF `dev/en` (`≥ 7/10` queries) AND reduces TalentCLEF skill-count Spearman correlation (`0.21` → `< 0.10`).
- **P4 (Fusion Test — Primary Criterion on TalentCLEF):** Fusing frozen `ATSW v2` into `MiniLM` (`0.842`) and `MB10k_FullDev` (`0.821`) beats `RRF(MiniLM, ATSW v1)` (`0.800`) and either improves or does not significantly hurt `MiniLM` / `MB10k_FullDev`.
