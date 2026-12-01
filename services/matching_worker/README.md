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

## Running Tests

```bash
# Unit tests (no MongoDB or ML weights required):
PYTHONPATH=. pytest services/matching_worker/tests/test_evidence.py services/matching_worker/tests/test_runner.py -v

# Live Djinni MiniLM inference test (requires local cached MiniLM + DJINNI_DOCS_DIR):
DJINNI_DOCS_DIR=/path/to/djinni/docs \
PYTHONPATH=. pytest services/matching_worker/tests/test_live_djinni.py -v
```
