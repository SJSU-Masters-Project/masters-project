# Matching QA (black-box acceptance + Djinni demo)

Drives the real API server, the real worker process and real MiniLM; nothing is mocked.

```bash
cp qa/matching/local_env.sh.example qa/matching/local_env.sh   # untracked; edit the paths
source qa/matching/local_env.sh
"$QA_BACKEND_PY" -m pytest qa/matching -q      # acceptance suite (per-session throwaway DB)
"$QA_BACKEND_PY" qa/matching/demo.py           # demo on dedicated DB careers_matching_qa_demo
```

- Only development jobs (QA_DEV_JOB_IDS) are used. Real Djinni candidates carry raw resume text only
  (no headline/chips). Required skills are only literal terms inside a job's "Requirements:" section.
- SYNTHETIC fixtures (never in the demo): candidate S with profile chips + a probe job with a
  structured skill list (tests profile-vs-resume honesty); profile-headline edits in test_90.
  Resume/job edits are pure reorderings of original Djinni text.
- Fault injection (tampering with stored rows) proves reader defences; worker output under test is always real.
- Native Djinni ids live in `djinni_import_map` and are never used as portal ids.

## Browser check of the real CareerMatch / View fit page
The real app needs a Clerk sign-in, so `ui_harness/` is a QA-only Vite entry that renders the REAL
`CareerMatchPage` (real `api.js`, real API, real worker data) and replaces ONLY `session.jsx` (Clerk
shell) with a stub that sends the dev bearer token. A bar lets you switch between seeded candidates.
```bash
"$QA_BACKEND_PY" qa/matching/demo.py --keep-serving --candidates 2 --port 8765 &   # prints UI_USERS=...
export QA_API=http://127.0.0.1:8765 QA_UI_PORT=5199 QA_UI_USERS='{"A":"<emailA>","B":"<emailB>"}'
(cd "$QA_REPO/frontend" && npx vite --config "$PWD_OF_REPO/qa/matching/ui_harness/vite.config.mjs")
```
This is not a Clerk/production auth test.
