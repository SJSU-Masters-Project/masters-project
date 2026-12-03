# Protocol: H1a.2 — Hard-Negative KL-InfoNCE TaxoBell on Held-Out ESCO IT Leaves

**Locked before execution.** Follow-up to `H1a` (where random-negative TaxoBell beat MiniLM cosine by `+9.7% Hit@5`, `+11.0% Hit@10`, and `-57.7 Mean Rank`, yet only `+0.0021 MRR` because Hit@1 lacked hard sibling-parent contrast).

## Hypothesis & Prediction
- **Change:** Replace uniform-only random parent negatives with **50% top-30 cosine-hard non-ancestor parents + 50% in-batch/random negatives**, trained with temperature-scaled **KL-InfoNCE** (`-D_KL(child || parent) / tau`, `tau = 0.25`) + reverse-KL asymmetry penalty + Djinni disjunctive positives & conjunctive hard negatives.
- **Prediction:** Sharpening top-rank contrast against confusable sibling parents will lift held-out ESCO IT leaf `MRR` by **`>= +0.05`** over Euclidean MiniLM cosine (`0.2373 -> >= 0.2873`) while preserving the `Hit@5` and `Mean Rank` gains.
- **Falsification Trigger:** Hard-negative KL-InfoNCE TaxoBell fails to beat Euclidean MiniLM cosine by `>= +0.05 MRR` on the exact same `155` held-out ESCO IT leaves (seed 295).
