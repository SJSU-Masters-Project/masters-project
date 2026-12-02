# Live U/T Screening Engine & Worker (`services/screening_worker`)

Isolated Python 3.12 engine and asynchronous MongoDB worker implementing the `screening.v1` contract (`B`, `BU`, `BT`, `BTU` weighted requirement coverage with source-bound evidence).

Model, taxonomy, and LLM dependencies live strictly in this worker and are never imported during Django HTTP requests.

## Exact Asset Directory Layouts

All asset locations are configured via environment variables (no hardcoded personal paths).

### 1. ESCO v1.2.1 Directory (`SCREENING_ESCO_DIR`)
Must contain the three producer-normalized ESCO v1.2.1 JSONL files:
```text
$SCREENING_ESCO_DIR/
  skills.jsonl        # 13,939 rows; pinned SHA-256: 94a8c542e0a739b05f3ce9938737dcc0b92a97d1f7fe593e35d905b293967937
  occupations.jsonl   #  3,039 rows; pinned SHA-256: e224db28c11712e37b949034a91823134a7a5e1edd0191207eed88cfb52a666c
  groups.jsonl        #    556 rows; pinned SHA-256: 67d7f37b73f972ef2af3366bf119396e6c7a3cd0b3b313ae98a97ce003c139d0
```
- `skills.jsonl` is required for Stage B (ESCOX/MiniLM linking) and Stage U (alias/version lookup + candidate skills).
- `occupations.jsonl` and `groups.jsonl` are required for Stage T (`EscoGraph` reuse-level licensing and job-title occupation linking at threshold `0.55`).

### 2. JobBERT Tagger Directory (`SCREENING_TAGGER_DIR`)
Must contain both SkillSpan JobBERT token-classification model directories (loaded with `local_files_only=True`):
```text
$SCREENING_TAGGER_DIR/
  jobbert_skill_extraction/      # jjzha/jobbert_skill_extraction (rev a6211b67)
  jobbert_knowledge_extraction/  # jjzha/jobbert_knowledge_extraction (rev 9dea9759)
```

### 3. MiniLM Sentence Encoder (`SCREENING_MINILM_PATH` or `HF_HUB_CACHE`)
- Pinned checkpoint: `sentence-transformers/all-MiniLM-L6-v2`, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.
- If `SCREENING_MINILM_PATH` is set, loads directly from that local snapshot directory; otherwise resolves from local HuggingFace cache (`local_files_only=True`).

### 4. Frozen Wikipedia Knowledge Index (`SCREENING_KNOWLEDGE_DB`) — Required for Stage U
- Read-only SQLite FTS5 database built by `wscr.knowledge build`:
  - Table `pages(id INTEGER PRIMARY KEY, title TEXT, description TEXT, abstract TEXT, url TEXT, wikidata TEXT, revision INTEGER, modified TEXT)`
  - Virtual table `fts` (`fts5` over `title, description, abstract`, `content='pages'`, `content_rowid='id'`, `tokenize='unicode61 remove_diacritics 2'`).
- If unset or missing, Stage U reports `unavailable` (Stage B can still execute and persist a `partial` run; Stage T can still execute if the LLM endpoint is configured).

### 5. OpenAI-Compatible LLM Endpoint — Required for Stages U and T
- `SCREENING_LLM_BASE_URL`: Base URL (e.g. `http://127.0.0.1:8000/v1`).
- `SCREENING_LLM_MODEL`: Model identifier served at that endpoint.
- `SCREENING_LLM_API_KEY`: Optional bearer token (worker-only; never logged, persisted, or exposed).
- `SCREENING_MAX_CALLS_PER_RUN`: Hard per-run call cap (default `32`).
- `SCREENING_LLM_TIMEOUT_SECONDS`: Per-request timeout (default `60`).

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `MONGODB_URI` | `mongodb://127.0.0.1:27017` | MongoDB connection URI |
| `MONGODB_DATABASE` | `careers` | MongoDB database name (`careers_screening_qa_*` for tests/demos) |
| `SCREENING_ESCO_DIR` | unset | Path to ESCO v1.2.1 JSONL directory |
| `SCREENING_TAGGER_DIR` | unset | Path containing `jobbert_skill_extraction` and `jobbert_knowledge_extraction` |
| `SCREENING_MINILM_PATH` | unset | Optional local path to pinned MiniLM snapshot |
| `HF_HUB_CACHE` | unset | Optional HuggingFace cache directory |
| `SCREENING_KNOWLEDGE_DB` | unset | Path to frozen Wikipedia SQLite FTS5 DB (for Stage U) |
| `SCREENING_LLM_BASE_URL` | unset | OpenAI-compatible API base URL (for Stages U and T) |
| `SCREENING_LLM_MODEL` | unset | Model name served by `SCREENING_LLM_BASE_URL` |
| `SCREENING_LLM_API_KEY` | unset | Optional Bearer token (worker-only, never logged) |
| `SCREENING_MAX_CALLS_PER_RUN` | `32` | Per-run LLM call budget |
| `SCREENING_LLM_TIMEOUT_SECONDS` | `60` | Per-request LLM HTTP timeout in seconds |
| `SCREENING_DEVICE` | `cpu` | PyTorch device (`cpu`, `mps`, `cuda`) |
| `SCREENING_POLL_INTERVAL` | `2.0` | Worker idle poll interval in seconds |
| `SCREENING_HEARTBEAT_INTERVAL` | `25.0` | Worker heartbeat refresh interval in seconds (`<= 30s`) |
| `SCREENING_LEASE_SECONDS` | `900` | Claim fencing lease duration (15 minutes) |

## Python Engine Interface (`services/screening_worker/engine.py`)

```python
from services.screening_worker.engine import LiveScreeningEngine

engine = LiveScreeningEngine.from_env()
caps = engine.preflight()
# -> {"schema_version": "screening.v1", "worker_status": "ready"|"partial"|"unavailable",
#     "stages": {"B": {"status": ..., "reason": ...}, "U": ..., "T": ...}}

result = engine.screen_pair(
    candidate_source, job_source, job_title="Backend Engineer", trace_id="..."
)
```

## Running the Worker CLI

Run from the repository root with Python 3.12 ML environment and `PYTHONPATH=.` (plus Python 3.12 PyMongo if installed separately):

```bash
# Check preflight capabilities and exit:
PYTHONPATH=. python -m services.screening_worker --preflight-only

# Claim and process at most one requested run:
MONGODB_URI=mongodb://127.0.0.1:27017 \
MONGODB_DATABASE=careers_screening_qa_demo \
SCREENING_ESCO_DIR=/path/to/esco/v1.2.1 \
SCREENING_TAGGER_DIR=/path/to/jobbert_models \
PYTHONPATH=. python -m services.screening_worker --once

# Drain all queued runs:
PYTHONPATH=. python -m services.screening_worker --drain

# Continuous polling mode (writes heartbeat to screening_runtime/_id="default" every <= 30s):
PYTHONPATH=. python -m services.screening_worker --poll-interval 2.0
```

## Study Constants (Frozen, Never Tuned)
- Linker similarity cutoff: `> 0.6` (ESCOX `preferred_label + alt_labels + description`)
- Occupation linker cutoff: `> 0.55`
- Optional requirement section weight: `0.5` (excluded sections: `0.0`)
- U placement similarity floor: `0.45`; cheap exact alias/version lookup before LLM
- T inference credit (`omega`): `0.5`
- Screening advance threshold: `>= 0.25` (study design constant, not a hiring probability)

## Running Tests

```bash
# Synthetic unit tests (no ML weights or external LLM required):
PYTHONPATH=. pytest services/screening_worker/tests/test_vendor_wscr.py \
  services/screening_worker/tests/test_engine_synthetic.py \
  services/screening_worker/tests/test_worker_lifecycle.py -v

# Real live Stage B test on eligible Djinni development job + pool CV:
DJINNI_DOCS_DIR=/path/to/docs \
DJINNI_DEV_JOB_IDS_PATH=/path/to/development_job_ids.json \
SCREENING_ESCO_DIR=/path/to/esco/v1.2.1 \
SCREENING_TAGGER_DIR=/path/to/jobbert_models \
PYTHONPATH=. pytest services/screening_worker/tests/test_live_djinni_b.py -v
```
