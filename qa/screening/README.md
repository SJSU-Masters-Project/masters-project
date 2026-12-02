# Screening QA (independent live acceptance + demo)

Black-box checks of the candidate-side U/T screening pipeline: real HTTP server, real Mongo,
real screening worker process, real LLM calls (when an endpoint exists). No stubs for the live
path; frozen replay (`services/screening_bundle`) is a separate capability and never a fallback.

```bash
cp qa/screening/local_env.sh.example qa/screening/local_env.sh   # untracked; edit paths
source qa/screening/local_env.sh
"$QA_BACKEND_PY" -m pytest qa/screening -q -p no:cacheprovider
```

Databases: only `careers_screening_qa_*` are ever created or dropped (`guard_db_name`). Test
databases are unique per session and dropped afterwards (`QA_KEEP_DB=1` keeps one).

## Modules
| file | needs | proves |
|---|---|---|
| `test_05_checkers.py` | nothing | the independent checkers flag broken results (negative controls on SYNTHETIC dicts); shared validator agrees; DB guard |
| `test_10_api.py` | API | 401/403/404, validation, non-open jobs, input-unavailable, 202 shape, no inference in HTTP, atomic duplicate (12 concurrent POSTs), capabilities freshness/never-invented readiness |
| `test_20_live_engine.py` | API + worker (+LLM) | async execution, 4 configurations, weighted-score recomputation from contributions, max-not-sum, rejected not credited, quote offsets/hashes on the same pair's current sources, partial never full, privacy, **full live U/T only with real LLM calls** |
| `test_30_freshness_failures.py` | API + worker | source edit -> stale -> rerun new revisions (candidate and job), closed job, expired/unexpired lease, model outage, missing assets, budget, poisoned/inflated stored results rejected on read |
| `test_40_frozen_separation.py` | bundle (optional) | live IDs disjoint from frozen pairs, no frozen run modes, live code never references the bundle |

## LLM acceptance rule
A full live U/T pass requires: stages U/T `ready` (not `not_needed`/`unavailable`/`partial`),
evidence carrying `call_id`s, and — when `SCREENING_LLM_BASE_URL` is set — requests observed by the
independent counting proxy (`llm_proxy.py`, metadata only, never bodies/credentials). With no LLM
endpoint, `test_full_live_ut_acceptance_requires_a_real_llm_call` FAILS by design and
`out/acceptance_status.json` records the strict classification.

## Data rules
Real runs use development Djinni jobs (`QA_DEV_JOB_IDS`) and raw CV text only (no headline/chips).
Edits to imported local copies are pure reorderings of original text. Synthetic dicts exist only
in `test_05_checkers.py` and are labelled. Fault injection (direct Mongo writes) only ages/damages
rows to prove reader/worker reactions. Native Djinni ids stay in `djinni_import_map`.
