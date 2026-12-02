# Live U/T Screening Implementation Plan

> **For agentic workers:** Execute the assigned task in its isolated worktree; coordinator reviews and integrates each committed handoff. The user has authorized five parallel external agents and immediate execution.

**Goal:** Current Djinni candidate/job inputs produce fresh B/BU/BT/BTU scores and auditable evidence in the app before the afternoon of 2 December 2026, America/Los_Angeles.

**Architecture:** Add a candidate-owned, pair-scoped asynchronous screening workflow beside existing matching. Django queues and reads source-bound Mongo documents; an isolated Python3.12 worker performs real extraction/linking/U/T. A separate frozen-bundle adapter supports historical inspection without substituting for current-input inference.

**Tech Stack:** Existing Django/DRF/PyMongo, React/Vite/Vitest, separate PyTorch/ST/JobBERT worker, configured OpenAI-compatible LLM, SQLite frozen Wikipedia search.

**Spec:** docs/backend/SCREENING_V1.md; external coordination/roles in research/2026-12-01/live_ut_pipeline.

## Global Constraints

- Djinni documents only for live/demo/evaluation; no new training or main-sample threshold tuning.
- Preserve >0.6 linking, occupation0.55, optional weight0.5, T omega0.5, max-credit rule, screening cutoff0.25.
- Frozen replay and fresh inference carry distinct execution_mode values; no silent fallback.
- Null/unscorable is notzero; absent runtime yields explicit partial/unavailable states.
- Existing auth, employer public-evidence policy, matching scores and original dirty checkout remain intact.
- Shared source hashes and Unicode code-point quotes bind every public evidence item to its actual source.

## Review Focus

- Source edited after request or during inference: previous result becomes stale; no old evidence presented as current.
- Missing LLM/knowledge or exhausted budget: affected configurations unavailable, never fabricated scores.
- Pair-conditioned T from another job: never credited as universal candidate skill.
- No extracted job requirements: all configurations unscorable/null, no false rejection.
- Worker crashes/late writes: lease expiry and claim token prevent stuck or overwritten runs.

## Task1 — shared contract, runtime preflight and integration (Agent1)

Files: backend/api/screening_contract.py; backend/tests/test_screening_contract.py; docs/backend/SCREENING_V1.md; coordinator-owned routes/indexes/CI/compose.
Interfaces: configuration_result(score, *, status='ready'); validate_screening_result(result,sources,*,allow_frozen=False). See spec for HTTP/worker/result shapes.

- [x] Write structural tests for nulls/NaN, evidence max credit, contribution equations, rejected evidence, poisoned Unicode quotes, stage availability and replay/live separation.
- [x] Observe missing-contract failure, then implement stdlib helper and verify7 tests pass.
- [ ] Commit shared contract, publish SHA and have agents cherry-pick it without replacing their work.
- [ ] Prepare minimal validated asset layouts/startup instructions; identify model endpoint and knowledge index without spending on unapproved infrastructure.
- [ ] Add real routes/indexes once Agent3 exports are known; integrate each owned commit.
- [ ] Run existing backend/worker/frontend checks and independent live screening acceptance; document actual runtime limitations precisely.

## Task2 — actual engine and queue worker (Gemini)

Files: services/screening_worker/** including engine.py, config/runtime/storage/CLI, tests and README.
Interfaces: LiveScreeningEngine.from_env(), preflight(), screen_pair(candidate_source,job_source,*,job_title='',trace_id=None); CLI --once/--drain/poll; screening_runs/runtime as spec.

- [ ] Add failing source-based tests for full-document extraction, section weights, four max-credit sets, source-offset mapping, no-requirements and partial-stage behavior.
- [ ] Port minimal producer methods with license/hash provenance; avoid legacy full-frame CLI dependency.
- [ ] Implement bounded, authenticated configured LLM calls, frozen knowledge retrieval, source-verified inference and private call trace IDs.
- [ ] Add failing queue tests for atomic claim, expiry, fenced late writes and failure/partial persistence; implement queue/heartbeat lifecycle.
- [ ] Demonstrate real B on development Djinni text, then actual eligible U/T LLM execution; commit with exact checks and runtime requirements.

## Task3 — asynchronous API (Hydrogen)

Files: backend/api/{repositories,serializers,views}/screening.py; backend/tests/test_screening_api.py and optional test URLconf.
Interfaces: the three exact routes/payloads in SCREENING_V1.md; shared validators; no ML imports.

- [ ] Add failing real-Mongo structural tests for401/403/404, duplicate active run, unknown fields, source freshness, partial/null results, quote tampering and stale capabilities.
- [ ] Implement queue creation and owned source-validated readers; publish route exports/index requirements.
- [ ] Verify tests, Django check/OpenAPI; commit owned files and hand off SHA.

## Task4 — candidate UI (Terra)

Files: frontend/src/screening/** plus candidate CareerMatch integration.
Interfaces: screening HTTP shapes only; no direct worker imports or local scoring.

- [ ] Add failing interaction tests for request/poll, late responses/card switch, null/partial/stale/error states and evidence origins.
- [ ] Implement selected-job screening action, four-score panel, progress, contribution/evidence view and visible execution mode.
- [ ] Verify frontend tests/build/format; commit and hand off. Real browser verification waits for integrated HTTP/worker runtime.

## Task5 — frozen adapter and independent acceptance (Sonnet)

Files: services/screening_bundle/**; qa/screening/**.
Interfaces: canonical bundle manifest/raw record reader with execution_mode=frozen; independent real HTTP+Mongo+worker harness against integration checkout.

- [ ] Add failing reader tests for manifest/hash failures, null preservation, native-ID alignment and wrong source-run selection; implement reader and verify supplied aggregates without printing pair contents.
- [ ] Build bounded development-only Djinni demo and fault-isolated test DBs; prohibit default DB deletion.
- [ ] Verify live four-score equations, source quotes, max credit, actual LLM-call execution, partial failures, leases, source edit/stale/new rerun and no frozen fallback.
- [ ] Verify browser flow after UI lands; separate software checks from predictive/fairness claims. Commit reader early and report actual acceptance outcomes.

## Acceptance gate

A complete claim requires real eligible U/T model execution on current Djinni input and the resulting evidence visible through the actual app. Passing unavailable-runtime tests or frozen replay does not satisfy that gate. Preserve honest partial results and continue independent work until the runtime dependency is resolved.
