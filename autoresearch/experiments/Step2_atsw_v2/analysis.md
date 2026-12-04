# Step 2 Analysis — ATSW v2 Dev-Only Result (Negative Result -> Clean Pivot to Step 3a)

- **Protocol:** `protocol.md` (commit `e82f9dc`, locked prior to execution).
- **Split Evaluated:** Strictly Workbook-2 Dev (`164` evaluable jobs, 5-fold CV; random floor `0.667`). Zero TalentCLEF or Workbook-2 Test touch.

## 1. Dev Results (`164` Evaluable Jobs)

| System | Full-List nDCG | Floor-Norm | P@1 | MAP | Skill-Count Spearman | `p` vs `ATSW_v1` |
|---|---:|---:|---:|---:|---:|---:|
| `ATSW_v1` *(baseline)* | `0.8085` | `0.4248` | `0.5854` | `0.7171` | `+0.541` *(gold `+0.250`)* | reference |
| `Recall_IC (coh=0.5)` | `0.8089` | `0.4260` | `0.5976` | `0.7207` | `+0.513` | n.s. |
| `Prec_IC (coh=0.0)` | `0.7563` | `0.2682` | — | — | `+0.082` | — |
| `Pure ESCO Occ_cos` | `0.7712` | `0.3129` | `0.5305` | `0.6711` | `+0.398` | `0.0187` (`-0.0373`) |
| Best unconstrained `ATSW_v2 (coh=0.5, beta=2.0, gamma=0.0)` | `0.8077` | `0.4226` | `0.5976` | `0.7207` | `+0.465` | `0.9409` (`-0.0007`) |
| **Nested 5-Fold OOF `ATSW_v2` (`rho <= 0.25`)** | **`0.7763`** | **`0.3282`** | **`0.5000`** | **`0.6802`** | **`+0.238`** | **`0.0376` (`-0.0322`)** |

## 2. Dev Fusion Check (5-Fold OOF, `C = 0.05`)
- `MiniLM` alone: `0.8531` → `+ ATSW_v1`: `0.8713` (`+0.0181`, `p = 0.085`) → **`+ ATSW_v2`: `0.8518` (`-0.0013`, worse)**.
- `MB10k_nohdr` alone: `0.9234` → `+ ATSW_v1`: `0.9286` (`+0.0052`, `p = 0.257`) → **`+ ATSW_v2`: `0.9230` (`-0.0005`, worse)**.

## 3. Verdict & Decision
- **P1 (Cut skill-count Spearman `< 0.25`):** Achieved (`+0.541 → +0.238`), **but** strictly at the expense of ranking quality (`0.8085 → 0.7763`, `p = 0.038` worse).
- **P2 (Beat `ATSW_v1` on Dev):** **Refuted.** Algebraic re-weighting of noisy `JobBERT sim60` links (`29%` wrong links) cannot break past `~0.809` on Dev.
- **Disciplined Stop:** Because `ATSW_v2` failed Dev standalone and Dev fusion, we **do not** spend a TalentCLEF evaluation on it. Real symbolic gains require fixing the upstream skill extractor/linker (Uday's agentic backend), while the highest-leverage immediate score gains live in **Step 3a (Within-Job Listwise Distillation)** motivated directly by Step 1's `+0.0772` TalentCLEF InfoNCE jump.
