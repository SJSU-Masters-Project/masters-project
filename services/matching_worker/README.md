# Matching & Evidence Worker (`services/matching_worker`)

Isolated, single-process CLI worker that atomically claims candidate-scoped matching runs from MongoDB (`score_runs`), executes real frozen MiniLM inference (`minilm_cosine_v1`), validates source-bound document evidence, and persists coherent same-run results to `match_scores` and `explanations` before publishing `done`.

Model and ML dependencies live strictly in this worker and are never imported during Django HTTP requests.

## Supported Models

### P0: `minilm_cosine_v1` (live, default)
- **Checkpoint**: `sentence-transformers/all-MiniLM-L6-v2`
- **Pinned revision**: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- **Score type**: `cosine_similarity` (raw finite float; not a probability or calibrated band)
- **Scoring config**: `max_seq_length=256`, `max_chars=4000`, `normalize_embeddings=True`, `device=cpu`, `local_files_only=True`
- **Evidence**: `evidence_kind="document_evidence"`, `attribution_method="not_computed"`. Conservative source-bound quotations for structured required job skills only. Resume quotations (`source_kind="resume"`) are distinguished from profile declarations (`source_kind="profile"`). Every quote is validated with `api.matching_contract.validate_evidence`. Missing evidence is listed in `not_evidenced_skills` and does not claim the candidate lacks the skill.

Unavailable or unknown models fail cleanly with `error.code="model_unavailable"` and never fall back to MiniLM.

### P1: `gnn_residual_v1` (optional, experimental)
- **Architecture**: Inductive heterogeneous GraphSAGE (`SAGEConv` or section-weighted `WeightedSAGEConv`) bounded residual over frozen MiniLM cosine (`ResidualScorer`).
- **Activation**: Enabled **only** when `MATCHING_GNN_CHECKPOINT`, `MATCHING_GNN_ESCO_PATH`, and `MATCHING_GNN_TAGGER_DIR` (or equivalent CLI flags) are explicitly configured and exist on disk. If not configured, requests for `gnn_residual_v1` fail cleanly with `model_unavailable` (never silently falling back to MiniLM).
- **New-input inference**: Builds a fresh job-skill-candidate heterogeneous graph on current inputs using frozen MiniLM node features, local JobBERT skill/knowledge taggers, and ESCO linking — never reusing stored training score matrices.
- **Attribution**: Executes real PyG `GNNExplainer` (`evidence_kind="graph_attribution"`, `attribution_method="gnnexplainer"`) with an edge-deletion faithfulness probe. Preserves truthful `graph_unused` (when residual gate is 0.0) and `no_direct_evidence` states. Raw edge mask weights are explicitly flagged `experimental: true` and are never labelled as percentage score contributions or causal proof.
- **Provenance**: Records checkpoint filename, SHA-256, `model_type`, `weighted`, `layers`, `bound`, `gate`, `fold`, `seed`, `condition`, and `best_epoch` in `score_runs.model_metadata.provenance`.
- **Coordinator note**: Registering `gnn_residual_v1` in `backend/api/matching_contract.py` `MODEL_SPECS` is coordinator-owned (Agent 1).

### `modernbert_listwise_v1` (opt-in calibrated cross-encoder)
- **Architecture**: Listwise-distilled `ModernBERT-base` (`149M`) cross-encoder trained via within-job `Rank-DistiLLM` distillation from `Qwen2.5-7B-Instruct` CheckEval slates and Platt-calibrated on out-of-fold logits.
- **Activation**: Enabled in the API when `MATCHING_ENABLE_MODERNBERT=true`, in the worker when `MATCHING_MODERNBERT_CHECKPOINT` (or `--modernbert-checkpoint`) points to a local checkpoint directory containing `model.safetensors`, `config.json`, and optional `platt_calibrator.json`, and in the CareerMatch UI when `VITE_MATCHING_MODERNBERT=true`.
- **Score type**: `calibrated_probability` (Platt sigmoid in `(0, 1)`). Scores `(job_text, candidate_text)` in the trained asymmetric order for both candidate-scoped and employer job-scoped runs.
- **Provenance**: Records the exact `model.safetensors` SHA-256 and Platt calibration parameters in `score_runs.model_metadata.provenance`.

## Setup

Create a dedicated worker virtual environment (separate from Django's lightweight requirements):

```bash
python3 -m venv .venv-worker
.venv-worker/bin/pip install -r services/matching_worker/requirements.txt
```

## Running the Worker

Run from the repository root with `PYTHONPATH=.` (or `PYTHONPATH=.:backend`):

```bash
# Process at most one requested run and exit:
MONGODB_URI=mongodb://localhost:27017 \
MONGODB_DATABASE=careers \
PYTHONPATH=. python -m services.matching_worker --once

# Drain all currently requested runs and exit:
MONGODB_URI=mongodb://localhost:27017 \
MONGODB_DATABASE=careers \
PYTHONPATH=. python -m services.matching_worker --drain

# Continuous polling mode (default interval: 2.0s):
MONGODB_URI=mongodb://localhost:27017 \
MONGODB_DATABASE=careers \
PYTHONPATH=. python -m services.matching_worker --poll-interval 2.0
```

## Configuration Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MONGODB_URI` | `mongodb://localhost:27017` | MongoDB connection URI |
| `MONGODB_DATABASE` | `careers` | MongoDB database name |
| `MATCHING_POLL_INTERVAL` | `2.0` | Seconds between idle polls |
| `MATCHING_MAX_SEQ_LENGTH` | `256` | MiniLM tokenizer truncation length |
| `MATCHING_MAX_CHARS` | `4000` | Input character cap before encoding |
| `MATCHING_NORMALIZE_EMBEDDINGS` | `true` | L2-normalize embeddings before dot product |
| `MATCHING_DEVICE` | `cpu` | PyTorch inference device |
| `MATCHING_LOCAL_FILES_ONLY` | `true` | Enforce offline local checkpoint loading |
| `MATCHING_MINILM_PATH` | unset | Optional local path to pinned MiniLM snapshot |
| `HF_HUB_CACHE` | unset | Optional HuggingFace cache directory |
| `MATCHING_TORCH_THREADS` | `2` | CPU thread cap for PyTorch |
| `MATCHING_GNN_CHECKPOINT` | unset | Optional path to a P1 `ResidualScorer` `.pt` checkpoint |
| `MATCHING_GNN_ESCO_PATH` | unset | Optional path to ESCO `skills.jsonl` vocabulary |
| `MATCHING_GNN_TAGGER_DIR` | unset | Optional directory with `jobbert_skill_extraction` and `jobbert_knowledge_extraction` |
| `MATCHING_GNN_EXPLAINER_EPOCHS` | `60` | PyG `GNNExplainer` optimization epochs per pair |
| `MATCHING_MODERNBERT_CHECKPOINT` | unset | Optional local directory containing the listwise-distilled ModernBERT checkpoint |
| `MATCHING_MODERNBERT_MAX_LENGTH` | `1024` | Max sequence length for ModernBERT `(job, candidate)` pair tokenization |
| `MATCHING_MODERNBERT_BATCH_SIZE` | `8` | Inference batch size for ModernBERT cross-encoder |
| `MATCHING_MODERNBERT_DEVICE` | auto | PyTorch device (`auto` picks `mps`/`cuda`/`cpu`) |

## Running Tests

```bash
# Unit tests (no MongoDB or ML weights required):
PYTHONPATH=. pytest services/matching_worker/tests/test_evidence.py services/matching_worker/tests/test_runner.py -v

# Live Djinni MiniLM inference test (requires local cached MiniLM + DJINNI_DOCS_DIR):
DJINNI_DOCS_DIR=/path/to/djinni/docs \
PYTHONPATH=. pytest services/matching_worker/tests/test_live_djinni.py -v
```
