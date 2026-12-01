# Matching v1: frozen sprint contract

Contract version `matching.v1`. Candidate flow only. This document overrides provisional alternatives in the sprint brief. Executable stdlib-only primitives: `backend/api/matching_contract.py`. Worker imports them with the backend directory on PYTHONPATH; no Django/model initialization is needed to import this module. Other agents must not redefine source construction or hashes.

## Shared inputs and models

- Use `build_candidate_source(raw_profile, owned_primary_resume_or_none)` and `build_job_source(raw_job)` on raw Mongo documents. Sources contain `kind`, `source_id` string, exact `text`, and `text_sha256`. Candidate source contains `candidate_id`, `primary_resume_id`, `sources`, `text` and `revision`. Job source additionally contains `required_skills` and `revision`.
- Dedicated profile personal/contact fields are not in scoring text. Canonical qualification-related profile JSON is explicitly a profile source, not resume text. Primary resume text precedes the profile source. An explicitly selected unavailable/unready resume raises `SourceUnavailable(code)`; do not silently replace it.
- Job scoring text is exact description. Title/structured skills/status are nevertheless revision-bound. Do not create requirement claims from benefits/optional statements. The current required-skill list comes only from structured job skills marked required.
- `job_pool_revision(raw_jobs)` hashes all open jobs' IDs/revisions, independent of query order. Worker and API use the same function. A changed/added/closed job changes the eligible pool revision; readers mark old runs stale.
- P0 allowed model is only `DEFAULT_MODEL=minilm_cosine_v1`. `model_metadata()` returns `{name,checkpoint,revision,score_type}`; revision is the pinned MiniLM commit and score type is `cosine_similarity`. Config is `DEFAULT_SCORING_CONFIG` (256 tokens, 4,000 chars, normalized embeddings). Worker records effective configuration. No probability/confidence bands. Coordinator registers another model only after its actual execution is available.
- All public IDs are strings. Mongo `_id`, `run_id`, `candidate_user_id`, `job_id` references are ObjectIds internally. Native Djinni UUIDs belong in separate import metadata, never in portal ID fields.

## Mongo writer/reader agreement

`score_runs` (API creates request, worker owns subsequent transitions):

```text
_id: ObjectId
schema_version: matching.v1
candidate_user_id: ObjectId
requested_by: ObjectId (same candidate)
model: minilm_cosine_v1 (model key string)
model_metadata: object from model_metadata()
config: effective scoring config object
status: requested | running | done | failed
candidate_revision: request-time source revision
job_pool_revision: null until worker snapshots jobs, then hash string
created_at: UTC datetime
started_at, finished_at: UTC datetime or null
result_count: integer, initially 0
error: null or {code,message} with sanitized messages only
```

Worker atomically claims one requested run. Candidate revision must still match the request; otherwise fail `input_changed` and require a new request. Worker snapshots all open jobs, computes their pool revision, scores them and writes results before publishing done. Changed data during inference will be rejected as stale at read time. Empty eligible job pools complete successfully with zero results. Errors never publish done or expose partial writes. Use same-run idempotent upserts and unique indexes.

`match_scores`:

```text
schema_version, run_id, candidate_user_id, job_id,
model (key string), candidate_revision, job_revision,
score (finite raw float), rank_for_candidate (1-based),
evidence_status (ready | pending | unavailable | no_direct_evidence), created_at
```

Sort scores descending, ties by string job ID ascending. Unique `(run_id,candidate_user_id,job_id)`. Do not invent `rank_for_job` from a one-candidate run.

`explanations` uses the same unique key, model key and source revisions, plus:

```text
schema_version, run_id, candidate_user_id, job_id, model,
candidate_revision, job_revision, created_at,
explanation_status: ready | pending | unavailable | graph_unused | no_direct_evidence
evidence_kind: document_evidence | graph_attribution
attribution_method: not_computed | gnnexplainer
matched_skills: string[]
not_evidenced_skills: string[]
evidence: [{requirement,skill,status,source_kind,source_id,text_sha256,quote,start,end}]
graph_paths: array (empty is valid; never invent paths)
```

P0 is `document_evidence` / `not_computed`. Only actual supported candidate evidence enters `evidence`; missing requirements belong in `not_evidenced_skills`, with no fabricated quote. Every evidence item must pass `validate_evidence(item, candidate_source.sources + [job_source])`. Offsets are Unicode code points in that source's exact text. “Ready” means the document-evidence view was constructed, not that qualification/causal faithfulness was established.

## HTTP agreement

All paths below are under `/api/v1`. Existing bearer auth and `IsCandidate` apply. Other-candidate resources return 404; wrong role 403; unauthenticated 401. Invalid IDs use existing parse helpers. Requests do not run inference. Preserve existing API error envelope and job payload shape.

### POST /me/matching-runs

Body `{}` or `{"model":"minilm_cosine_v1"}`. Reject other fields (including submitted candidate IDs) with 400 `validation_error`; unknown model 400 `model_unavailable`. If a request is already requested/running for the same candidate/model, return 409 `matching_run_in_progress` with `details.run_id`. No profile/usable input gives 409 `matching_input_unavailable` with a safe reason code. Do not create an orphan request.

202 response: `{run_id,status,model,candidate_id}`. Here and in all HTTP responses, `model` is the full metadata object, not the storage model key. Initial status is requested.

### GET /me/matching-runs/{run_id}

Response: `{run_id,status,model,candidate_id,created_at,started_at,finished_at,result_count,error}`. Dates use existing ISO helper. A done run is presented as `stale` if candidate source/pool revision changed or became unavailable. Do not persist stale as a queue transition. Another user's run or malformed ID → 404.

### GET /me/matches

Query: optional `run_id`, existing `limit` (default 20, max 100), `offset` (default 0), `q`, `employment_type`, `work_mode` filters. Default selects latest completed run **for this candidate**. Explicit run ID must belong to the candidate. No completed run: `status=not_run`, `run_id=null`, `model=null`, empty page. Explicit requested/running/failed/stale run: empty page and its status. No old-results fallback.

Response: `{run_id,status,model,items,total,limit,offset}`. Item: `{job,score,rank,evidence_status}`. `job` uses `to_job_api()`, `rank` is stored `rank_for_candidate`. Apply eligibility/open filters and requested filters before pagination; preserve stored rank order (rank gaps are okay). Recompute current candidate/pool revision before exposing a done result. Mismatched source/record revisions must not be shown as current.

### GET /matches/explanation

Query: required `job_id`, `candidate_id`; optional `run_id` (default same latest completed candidate run). Candidate ID must equal current actor. Explicit run/pair must match. Another user/unknown pair/no run → 404. A requested/running run can return a schema-shaped pending record without evidence. Failed run → 409 `matching_run_failed`. Stale run/input/record → 409 `matching_result_stale`. Invalid evidence → 409 `matching_evidence_invalid`, with no poisoned quote in the response.

Response: `{run_id,candidate_id,job_id,model,explanation_status,evidence_kind,attribution_method,matched_skills,not_evidenced_skills,evidence,graph_paths}`. Source-only evidence is not a cosine attribution; no `confidence_band`/percentage claim. Missing explanation for a done pair → 404; unavailable/graph_unused/no_direct_evidence records may explicitly return empty evidence.

## Ownership

Only coordinator edits this contract/helper, routes, indexes, root dependencies and CI. Backend agent implements repositories/views/serializers/tests against these exact fields. Worker agent owns model execution and writers. Frontend agent renders these payloads without local re-ranking. QA checks the full path and source refresh. All shared corrections go through the coordinator and are published in the sprint directory.
