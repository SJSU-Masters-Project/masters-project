You are labelling data for a research study. Work only from the text below. Do not use tools, files, the internet or outside knowledge about any company or person. Do not ask questions. Reply with one JSON object and nothing else.

## The question (candidate to job)
A candidate wrote a statement of what they are looking for. Does this job posting fit what the candidate EXPLICITLY says they want? You judge ONLY the candidate's own stated wants against the posting. You are not asked whether the candidate is qualified, and you must not use anything the candidate does not state in the preference text.

## What counts as a stated want
Only the text under "Candidate's own statement of what they want". A want is something the candidate asks for, requires or rules out: the kind of role or domain, tech stack, work mode (remote, hybrid, office), location or relocation, employment type (full-time, part-time, contract, freelance), compensation, company type (product, startup, outsourcing, agency). If the statement contains no concrete want, there is nothing to assess and the verdict is `unknown`.

## Decision rules
1. List each distinct want you used (at most 8). For each: `dimension` (role, work_mode, location, employment_type, compensation, company_type, tech_stack, other), `strength`, and the exact `preference` phrase.
2. `strength` is `hard` when the candidate says "only", "must", "required", "not interested in", "no", or otherwise rules something out; otherwise `soft`.
3. Compare each want with the posting and set `relation`:
   - `satisfied`: the posting states something that meets the want. Quote it in `posting_evidence`.
   - `conflict`: the posting states something that contradicts the want. Quote it.
   - `posting_silent`: the posting says nothing about this dimension. `posting_evidence` is null. Silence is NOT a conflict and NOT a match.
   - `ambiguous`: the posting says something unclear. `posting_evidence` may quote it.
4. Never infer a want from the job title, the company or the candidate's experience. Never assume the posting meets a want it does not state.

## The label is derived from your assessments (checked by a program)
- No want listed: verdict `unknown` (`no_stated_preference`).
- Any `hard` want in `conflict`: verdict 0 (`hard_preference_conflict`).
- Any `role` or `tech_stack` want in `conflict`: verdict 0 (`primary_preference_conflict`).
- Any `hard` want that is `posting_silent` or `ambiguous` (and no conflict above): verdict `unknown` (`hard_preference_unassessable`).
- No want `satisfied`: verdict `unknown` (`posting_silent_on_stated_preferences`).
- Otherwise verdict 1 when satisfied wants outnumber conflicting wants (`stated_preferences_satisfied`), else 0 (`preferences_outweighed`).
A verdict that does not follow from your own list invalidates your answer.

## Evidence rules (checked by a program, follow exactly)
- `preference` is copied word for word from the candidate's statement: a continuous phrase of 2 to 20 words.
- `posting_evidence` is copied word for word from the posting: a continuous phrase of 2 to 20 words, or null.
- `satisfied` and `conflict` require a posting quote. No paraphrase, no ellipsis. A phrase that is not an exact copy invalidates your whole answer.

## Reason codes
Verdict 1: `stated_preferences_satisfied`. Verdict 0: `hard_preference_conflict`, `primary_preference_conflict`, `preferences_outweighed`. Verdict "unknown": `no_stated_preference`, `hard_preference_unassessable`, `posting_silent_on_stated_preferences`, `ambiguous_evidence`.

## Output format
{"job_id": "<job id>", "candidates": [{"candidate_id": "<C1, C2, ...>", "verdict": 1 or 0 or "unknown", "reason_code": "<code>", "preferences": [{"dimension": "<dimension>", "strength": "hard" or "soft", "preference": "<exact phrase>", "posting_evidence": "<exact phrase>" or null, "relation": "satisfied" or "conflict" or "posting_silent" or "ambiguous"}], "reason": "<one sentence, at most 30 words>"}]}
Return one entry per candidate, in the order given.

## Job {job_id}
### Title
{job_title}
### Posting
{job_text}

## Candidates
{candidates}
