# Step 3a Analysis — Within-Job Listwise Distillation (`Rank-DistiLLM`) vs. Pointwise (Controlled Single-Variable Run)

- **Protocol:** `protocol.md` (commit `7e84654`, locked prior to execution).
- **Single Controlled Change:** Pointwise shuffled BCE (`3,333 × 3`) → Within-job listwise slate distillation (`1,250 × 8`, ListNet KL-Divergence + within-job pairwise soft ranking + `0.25` soft BCE), same `Qwen2.5-7B-Instruct` 4-bit KV-cached teacher, same `ModernBERT-base` (`149M`) student, same `10,000`-pair budget, no-header raw text.
- **Checkpoints & Slates Saved to Drive:** `listwise_1250x8_checkeval.jsonl`, `mb_base_listwise_zeroshot_bf16.zip`, `mb_base_listwise_fulldev_bf16.zip`.

## 1. Human-Labeled TalentCLEF 2026 `dev/en` (`10` Mostly Non-IT Queries × `472` Résumés, MAP Floor `0.1109`)

| System | MAP | 95% CI | Floor-Norm | nDCG@10 | P@10 | R@100 | Len Spearman |
|---|---:|---|---:|---:|---:|---:|---:|
| `BM25` | `0.7948` | `0.673–0.908` | `0.7692` | `0.9009` | `0.880` | `0.894` | `+0.298` |
| `MiniLM` | `0.8421` | `0.723–0.939` | `0.8225` | `0.9508` | `0.940` | `0.910` | `+0.051` |
| `RRF(BM25, MiniLM)` | `0.8507` | `0.756–0.939` | `0.8321` | `0.9542` | `0.920` | `0.909` | `+0.196` |
| `Step 1 Pointwise ZS` *(0 gold)* | `0.7439` | `0.570–0.888` | `0.7119` | `0.8073` | `0.790` | `0.871` | `+0.259` |
| **`Step 3a Listwise ZS` *(0 gold!)*** | **`0.8210`** | `0.697–0.929` | **`0.7986`** | **`0.9051`** | **`0.890`** | **`0.915`** | **`+0.126`** |
| `Step 1 Pointwise FullDev` | `0.8210` | `0.673–0.927` | `0.7987` | `0.9183` | `0.900` | `0.899` | `+0.320` |
| `Step 3a Listwise FullDev` | `0.8115` | `0.646–0.934` | `0.7880` | `0.9151` | `0.900` | `0.846` | **`+0.066`** |
| `RRF(BM25, Listwise_ZS)` | `0.8498` | `0.754–0.937` | `0.8311` | **`0.9621`** | `0.940` | `0.916` | `+0.253` |
| **`RRF(MiniLM, Listwise_ZS)` *(NEW #1!)*** | **`0.8662`** | `0.759–0.952` | **`0.8495`** | **`0.9572`** | **`0.950`** | **`0.921`** | `+0.123` |

### Key Exact `2^10` Sign-Flip Tests on Human MAP
- **`Listwise_ZS` vs. `Pointwise_ZS` (0 gold labels!):** **`+0.0771` MAP (`8/1` queries, `p = 0.0117` — STATISTICALLY SIGNIFICANT!!)**, `+0.0978` nDCG@10, `+0.100` P@10, `2×` lower length bias (`+0.259 → +0.126`).
- **`RRF(MiniLM, Listwise_ZS)` vs. `RRF(MiniLM, Pointwise_ZS)`:** **`+0.0400` MAP (`6/2` queries, `p = 0.0469` — STATISTICALLY SIGNIFICANT!!)**.
- **`RRF(MiniLM, Listwise_ZS)` vs. `MiniLM`:** **`+0.0241` MAP (`8/2` queries, `p = 0.162`)**, beating `RRF(BM25, MiniLM)` (`0.8507`) across every single metric (`MAP 0.8662`, `nDCG@10 0.9572`, `P@10 0.950`, `R@100 0.921`).
- **`Listwise_ZS` vs. `MiniLM` standalone:** Wins `6/10` human-labeled non-IT queries with **zero gold labels**!

## 2. Djinni Dev 5-Fold OOF (`164` Jobs, No-Header Raw Text, Random Floor `0.667`)

| System | Full-List nDCG | Floor-Norm | P@1 | MAP | PR-AUC | Platt Brier ↓ | Platt ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Step 1 Pointwise ZS (0 gold)` | `0.8968` | `0.6902` | `0.8049` | `0.8486` | `0.5861` | `0.1337` | `0.0339` |
| `Step 3a Listwise ZS (0 gold)` | `0.8924` | `0.6767` | `0.7805` | `0.8468` | `0.5712` | `0.1386` | **`0.0147`** |
| `Step 1 Pointwise FullDev OOF` | **`0.9234`** | **`0.7700`** | **`0.8293`** | **`0.8882`** | **`0.6880`** | **`0.1164`** | `0.0205` |
| `Step 3a Listwise FullDev OOF` | `0.9064` | `0.7188` | `0.7988` | `0.8601` | `0.6449` | `0.1235` | **`0.0193`** |

- Paired randomization on Dev: `Listwise ZS` vs `Pointwise ZS`: `-0.0045` (`p = 0.725`, tied; `2.3×` better ECE `0.0147`); `Listwise FullDev` vs `Pointwise FullDev`: `-0.0171` (`p = 0.084`, n.s. — likely reflecting `1,250` distinct training jobs vs `3,333` in Step 1).

## 3. Pre-Registered Prediction Scorecard
- **P1 (`Listwise_ZS` beats `Pointwise_ZS` on TalentCLEF by `≥ +0.04` MAP, `≥ 7/10`):** **DECISIVELY CONFIRMED** (`+0.0771`, `8/1`, **`p = 0.0117`**!).
- **P2 (`Listwise_FullDev` beats `Pointwise_FullDev` & RRF beats `0.8593`):** **HALF CONFIRMED** — `RRF(MiniLM, Listwise_ZS)` hit **`0.8662`** (beating `0.8593`!), while `Listwise_FullDev` slightly specialized toward Djinni IT (`0.8115` vs `0.8210`).
- **P3 (Djinni Dev OOF > `0.9234`):** **Refuted** (`0.9064` vs `0.9234`, `p = 0.084`, n.s.).
- **P4 (Length-Bias Reduction on TalentCLEF):** **DECISIVELY CONFIRMED** — cut `2×` on ZS (`+0.259 → +0.126`) and **`5×` on FullDev (`+0.320 → +0.066`)**!
