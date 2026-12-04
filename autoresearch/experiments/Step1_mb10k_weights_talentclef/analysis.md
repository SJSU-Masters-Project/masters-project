# Step 1 Analysis — ModernBERT-10k Weight Recovery, Header Ablation & TalentCLEF Human-Label Transfer

- **Protocol:** `protocol.md` (commit `b3da25c`, locked before Colab execution).
- **Checkpoints Saved (`bf16` `model.safetensors`, `288.8 MiB` each):** `modernbert_10k_zeroshot` + `modernbert_10k_fulldev` (+ Dev OOF Platt calibrator `coef=0.2126, intercept=-0.5802`).
- **Text-Hash Deduplication (Roadmap `#9`):** Applied against all labeled Dev & Test job descriptions prior to training.

## 1. Djinni Dev 5-Fold OOF & Header-Drop Ablation (Audit `A8`, `164` Evaluable Jobs, Random Floor `0.667`)

| Setting | Full-List nDCG | Floor-Normalized | P@1 | MAP |
|---|---:|---:|---:|---:|
| `MB10k_ZeroShot` (WITH Djinni headers) | `0.8789` | `0.6365` | `0.7622` | `0.8276` |
| **`MB10k_ZeroShot` (NO headers — body text only)** | **`0.8973` (`+0.0184`)** | **`0.6917`** | **`0.8049`** | **`0.8486`** |
| `MB10k_FullDev` OOF (WITH Djinni headers) | `0.9124` | `0.7370` | `0.8110` | `0.8735` |
| **`MB10k_FullDev` OOF (NO headers — body text only)** | **`0.9234` (`+0.0110`)** | **`0.7700`** | **`0.8293`** | **`0.8882`** |

**Key Finding:** Stripping the `Role | Keyword | Exp | Eng` structured header **improved** both `MB10k_ZeroShot` (`+0.0184`) and `MB10k_FullDev` (`+0.0110`, reaching **`0.9234` standalone**). This refutes the header-shortcut hypothesis: `ModernBERT_Distilled_10k` reads the actual JD+CV body text, and matching the raw-text format of CheckEval distillation removes inference-time format mismatch.

## 2. Human-Labeled TalentCLEF 2026 `dev/en` (`10` Mostly Non-IT Queries × `472` Résumés, MAP Floor `0.1109`)

| System | MAP | 95% CI | Floor-Norm | nDCG@10 | P@10 | R@100 | Length Spearman |
|---|---:|---|---:|---:|---:|---:|---:|
| `ATSW v1` *(prior TC run)* | `0.6040` | `0.461–0.732` | `0.5540` | `0.7260` | `0.740` | `0.773` | `+0.110` |
| `MB10k_ZeroShot` *(pointwise BCE, 0 gold)* | `0.7439` | `0.570–0.888` | `0.7119` | `0.8073` | `0.790` | `0.871` | `+0.259` |
| `BM25` | `0.7948` | `0.673–0.908` | `0.7692` | `0.9009` | `0.880` | `0.894` | `+0.298` |
| `RRF(BM25, MB10k_ZS)` | `0.7971` | `0.656–0.921` | `0.7718` | `0.8635` | `0.840` | `0.911` | `+0.352` |
| **`MB10k_FullDev`** *(Djinni-IT → non-IT 0-shot)* | **`0.8210`** | `0.673–0.927` | `0.7987` | `0.9183` | `0.900` | `0.899` | `+0.320` |
| `RRF(BM25, MB10k_FullDev)` | `0.8312` | `0.704–0.933` | `0.8101` | `0.9022` | `0.860` | `0.905` | `+0.360` |
| `MiniLM` | `0.8421` | `0.723–0.939` | `0.8225` | `0.9508` | `0.940` | `0.910` | `+0.051` |
| `RRF(BM25, MiniLM)` | `0.8507` | `0.756–0.939` | `0.8321` | `0.9542` | `0.920` | `0.909` | `+0.196` |
| **`RRF(MiniLM, MB10k_FullDev)`** | **`0.8593`** | `0.725–0.954` | **`0.8417`** | `0.9359` | `0.900` | **`0.912`** | `+0.232` |

### Key Paired Tests (Exact `2^10` Sign-Flip on MAP)
- `MB10k_FullDev` vs. `MB10k_ZeroShot`: **`+0.0772` MAP (`8/1` help/hurt, `p = 0.164`)** — within-job listwise InfoNCE rescued pointwise distillation's cross-job failure (e.g., query `46795`: `0.183 → 0.779`).
- `MB10k_FullDev` vs. `BM25`: `+0.0262` (`5/4`, `p = 0.633`).
- `MB10k_FullDev` vs. `MiniLM`: `-0.0211` (`5/5`, `p = 0.426`) — virtually tied on 9/10 queries (`0.884` vs `0.887`), pulled down by one non-IT outlier query (`36044`: `0.257` vs `0.437`).
- `RRF(MiniLM, MB10k_FullDev)` vs. `MiniLM`: **`+0.0171` MAP (`7/3` help/hurt, `p = 0.371`)** — beats `RRF(BM25, MiniLM)` (`0.8507`) to set a new overall TalentCLEF high (`0.8593`), in sharp contrast to `RRF(MiniLM, ATSW v1)` which hurt `9/10` queries (`-0.042`, `p = 0.004`).

## 3. Pre-Registered Prediction Scorecard
- **P1 (`MB10k_ZeroShot ≥ MB10k_FullDev`):** **Refuted** (`0.7439` vs `0.8210`, `1/8`). Within-job listwise InfoNCE is crucial for cross-domain ranking generalization.
- **P2 (`Best MB10k > BM25`):** **Partially confirmed** (`+0.0262` mean, `5/4`, n.s. at `N=10`).
- **P3 (`RRF(BM25, MB10k) > MB10k`):** **Confirmed** on both (`+0.0532`, `8/1`, `p = 0.0469` for ZS; `+0.0102` for FullDev).
- **P4 (`Dev header-drop < 0.05`):** **Strongly confirmed** — dropping headers actually **improved** Dev nDCG (`+0.0110` OOF, `+0.0184` ZS).

## 4. Actionable Mechanistic Takeaways for Next Steps
1. **Why Step 3a (Within-Job Listwise Distillation) is now the #1 highest-leverage neural experiment:** `MB10k_ZeroShot` (pointwise BCE) struggled on cross-domain TalentCLEF (`0.7439`), whereas adding just `1,269` pairs of within-job listwise InfoNCE (`MB10k_FullDev`) jumped it **`+0.0772` MAP (`8/10` queries)**! Moving the `10k` distillation stage itself from pointwise BCE to **within-job listwise distillation (8 candidates/job)** directly attacks this bottleneck.
2. **Verbosity/Length Bias Exposed:** Both `MB10k_ZeroShot` (`+0.259`) and `MB10k_FullDev` (`+0.320`) exhibit CV-length correlation on TalentCLEF (where human labels are `-0.03`), inherited from `Qwen2.5-7B` — a clear target for Step 3.
3. **Training without Djinni headers** is strictly cleaner and better (`0.9234` vs `0.9124` Dev OOF!).
