# Screening v1 shared contract — authoritative

Version screening.v1. This adds candidate-side per-job screening beside matching.v1; never relabel matching scores. Agent1 owns this file and the executable helper backend/api/screening_contract.py. All workers use existing canonical matching source builders and Unicode code-point offsets.

## Public HTTP (Agent3)

All routes under /api/v1; existing authenticated candidate permissions. No inference in HTTP. No submitted candidate IDs or URLs accepted.

- POST /me/screening-runs body {"job_id":"portal ObjectId"}. Exactly this field. Job must be open. Missing/unready candidate input409 screening_input_unavailable; inaccessible/non-open job404. Duplicate requested/running for this candidate/job409 screening_run_in_progress, details.run_id. Return202 {run_id,status,candidate_id,job_id,execution_mode:"live"}.
- GET /me/screening-runs?job_id={job_id} returns the latest live run for the signed-in candidate and selected job using the same validation and response as the run detail endpoint. Returns 204 when the candidate has no run for that job.
- GET /me/screening-runs/{run_id}: own run only; other actor/malformedID404. Return {run_id,status,candidate_id,job_id,execution_mode:"live",candidate_revision,job_revision,created_at,started_at,finished_at,progress,result,error}. Dates ISO; result/error null until available. A terminal result whose candidate/job source changed or is missing is presented as stale, result:null. Validate all public quote sources; invalid409 screening_evidence_invalid, no quote leaked. No raw CV/full job snapshots, secrets, paths or prompt contents in responses.
- GET /me/screening-capabilities: {schema_version:"screening.v1",worker_status:"ready"|"partial"|"unavailable",updated_at:ISO|null,stages:{B:{status,reason},U:{status,reason},T:{status,reason}}}. Read safe heartbeat info from screening_runtime/_id="default"; absent or older than120seconds -> unavailable. Do not initialize ML or contact models in this endpoint. A fresh heartbeat can still be partial; never advertise all stages ready without worker preflight.

GET read validation/source revision checks use current raw Mongo input and the shared canonical builders. A completed/partial run never displays as current after a source edit; rerun is a new request. Employer APIs and existing matching methods stay unchanged.

## Mongo (Agent2 worker, Agent3 API; Agent1 indexes)

screening_runs: _id:ObjectId, schema_version, candidate_user_id:ObjectId, job_id:ObjectId, requested_by:ObjectId=same candidate, execution_mode:"live", candidate_revision,job_revision, status:requested|running|done|partial|failed, created_at,started_at,finished_at,updated_at, progress:null|object, result:null|object,error:null|{code,message}, lease_until:null|datetime,claim_token:null|string.

API creates requested only; worker atomically claims requested -> running, sets unpredictable claim_token and a15minute lease. Persist progress/final result only while (_id,status:running,claim_token) match. Refresh lease on progress. Before claiming, worker can mark expired running rows failed/worker_lease_expired using lease filter; it must not overwrite a refreshed lease. No silent retry that could duplicate expensive agent calls. Atomic done/partial embeds result in the same run document; partial results are explicit, never exposed as full success. On error sanitize public errors; internal logs are private. No writer falls back to stored frozen outcomes.

screening_runtime/_id="default": updated_at, worker_status, safe stages as capabilities above. Polling worker refreshes heartbeat at least every30seconds, including busy inference if feasible. No private asset paths/credentials in heartbeat. Test/demo databases names careers_screening_qa_* only; dropping any other DB is prohibited.

## Engine interface (Agent2)

services/screening_worker/engine.py: LiveScreeningEngine.from_env(); engine.screen_pair(candidate_source:dict, job_source:dict, *, job_title:str="", trace_id:str|None=None) -> resultdict. Optional progress callback may be passed to engine constructor, not a required interface parameter. Engine preflight() -> safe stages dict. source construction is shared matching_contract, not redefined. Candidate_source contains individual resume/profile sources; preserve source origin and translate any combined-text offsets back to the exact individual source. Job title is revision-bound by the existing job source helper. Use current full documents for extraction; declare any model-window truncation precisely in provenance.

Environment knobs: SCREENING_LLM_BASE_URL, SCREENING_LLM_MODEL, SCREENING_LLM_API_KEY (worker-only), SCREENING_KNOWLEDGE_DB, SCREENING_ESCO_DIR, SCREENING_TAGGER_DIR, SCREENING_MINILM_PATH, SCREENING_MAX_CALLS_PER_RUN (default32), SCREENING_LLM_TIMEOUT_SECONDS(default60), SCREENING_DEVICE(defaultcpu), existing MONGODB_URI/MONGODB_DATABASE. No endpoint URLs/paths from HTTP users. No hardcoded private absolute paths in committed code. Credentials must not enter result/cache keys/log output. Exact asset layout and startup command are Agent2-owned README, published early.

Worker CLI python -m services.screening_worker --once / --drain / defaultpoll. Django environment has no torch/ST dependency; worker has separate Python3.12 environment. Reuse vendored MIT-licensed producing functions with hashes/license; avoid unconditional full-frame data loading. Actual inference is never replaced by stubs outside synthetic unit tests. Use a disk-safe content-addressed cache only if it binds all text, model, schema/prompt, knowledge and scoring versions; expose cache hits and prove edit invalidation. Cross-candidate raw evidence is never shared publicly.

## Result shape (all four configurations)

{
 "schema_version":"screening.v1",
 "execution_mode":"live"|"frozen",
 "method":"weighted_requirement_coverage",
 "threshold":0.25,"omega":0.5,
 "configurations":{
  "B":{"status":"ready"|"unscorable"|"unavailable","score":float|null,"advances":bool|null},
  "BU":{same},"BT":{same},"BTU":{same}
 },
 "stages":{"B":{"status":string,"reason":string|null},"U":{same},"T_base":{same},"T_both":{same}},
 "requirements":[{"uri":string,"label":string,"weight":1.0|0.5,"source_mentions":[sourcequote]}],
 "evidence":[{"evidence_id":string,"origin":"B"|"U"|"T_base"|"T_both","uri":string|null,"credit":float,"status":string,"source":sourcequote|null,"relation":string|null,"supporting_uri":string|null,"call_id":string|null,"knowledge_citation":object|null}],
 "contributions":[{"requirement_uri":string,"requirement_weight":float,"credits":{"B":float|null,"BU":float|null,"BT":float|null,"BTU":float|null}}],
 "provenance":object,"limitations":string[]
}

sourcequote = {source_kind,source_id,text_sha256,quote,start,end}, same source semantics as matching.v1. Every quote exposed in requirements/evidence must validate against current candidate.sources+[job_source]. Accepted B/U/T evidence needs a source quote; rejected records can omit source. Never display a rejected/unverified model quote as validated source. A T quote's literal correctness is not semantic support validation.

Scores are coverage fractions [0,1], not hiring probabilities. Ready score finite, advances=(score>=0.25). Unscorable/unavailable score and advances null. No requirements -> all unscorable, not rejected/zero. Requirements optional0.5, excludedsections0; denominator=sum requirement weights. Credit is max over eligible evidence, never summed. Blinked=1; Uaccepted=1; Tinferred=omega0.5. B subsetBUsubsetBTU; BsubsetBTsubsetBTU. Preserve exact original BTU union: resolved+T_base+T_both.

All available live scores must recompute as sum(weight*credits[configuration])/sum(weights) from contributions. Missing stage -> affected configurations unavailable; B can remain ready and run partial. Truly no eligible U/T work -> not_needed, with faithful ready score reuse, not a fabricated LLM call. Partial/unavailable/budget_exceeded/model_error reasons remain visible. No arbitrary zero filling. A full live acceptance must demonstrate actual LLM calls on at least one eligible Djinni pair and source changes invalidating old results.

## Frozen adapter (Agent5)

services/screening_bundle reader accepts bundle root and explicit frozen run role (main/sensitivity), resolves canonical rescored3 manifests, verifies required hashes, preserves native IDs, NaN->null/unscorable, and exposes counts/score tuples/provenance without loading restricted labels or printing per-pair contents. Distinguish frozen replay (execution_mode:frozen) from new inference. Do not make historical records appear to support a newly edited source. Adapter may return unverified raw records privately, but must not expose their quotes as validated until full pinned sources are available. It is not a fake engine implementation.

## Ownership/review

Agent1: shared helpers/docs/routes/indexes/dependencies/compose/integration. Agent2: services/screening_worker/** (engine,queue,runtime tests). Agent3: new screening API repos/views/serializers/tests. Agent4: new candidate screening UI/components/tests and CareerMatch integration. Agent5: services/screening_bundle/** and qa/screening/**. No shared edits without coordinator handoff. Each agent supplies failing-then-passing meaningful tests and actual commands/results, not only a narrative. Synthetic tests are labelled. No paid GPU provisioning or deployment without a concrete authorized resource choice.
