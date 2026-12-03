# Screening runbook

What to do when an alarm fires. Every alarm is defined in `screening/alarms.py`, named
`screening-<environment>-<name>`, and mails the operations topic. Hosts are reached through AWS Systems Manager
Session Manager (no SSH). Logs are in CloudWatch under `/careers/screening/`; on a host, `journalctl -u <unit>`.

Common commands on a worker host (as root):

```bash
systemctl status screening-worker
journalctl -u screening-worker --since "30 min ago"
set -a; . /etc/screening/screening.env; set +a
sudo -u screening --preserve-env /opt/screening/current/.venv/bin/python -m screening.versions show
```

Dead tasks are listed and requeued on the portal's admin page (or `GET /api/v1/admin/tasks?status=dead`,
`POST /api/v1/admin/tasks/{id}/requeue`). Record every dead task's cause in the operations log.

## worker-heartbeat-missing

No worker heartbeat for 5 minutes. systemd restarts a crashed worker and a hung one (its watchdog), so a missing
heartbeat usually means the host or the service is down.
1. `systemctl status screening-worker`. If it is restarting in a loop, read the journal: a model or ESCO hash
   mismatch, a version prompt mismatch, or a database connection error stop it at start.
2. If the instance is gone, rebuild it: launch from the worker launch template, then
   `deploy/screening/setup.sh <current tag> worker <env>` and deploy the tag (the queue is in Atlas; no work is
   lost). Target: leasing again within 4 hours.

## purge-heartbeat-missing

The purge process on the team services host has stopped. `systemctl status screening-purge`; restart it. Purges
waiting meanwhile resume on their own.

## services-scheduler-heartbeat-missing

The services scheduler has stopped. `systemctl status screening-services-scheduler`; restart it. Abandoned runs
are marked failed and fairness runs created on its next pass.

## dead-task

A task used all five attempts. Read its `last_error` on the admin page.
- A code error: fix, release a new tag, then requeue.
- A resume file that cannot be read: leave it; the candidate sees the reason and can upload another.
- `job.process` dead: the employer sees "Try again"; requeue only if the cause is fixed.
Then requeue from the admin page.

## oldest-interactive-task

Interactive work (uploads, screens) has waited over 15 minutes.
1. Check the worker is leasing (journal) and not paused on a check (`llm_endpoint_failing`,
   `knowledge_snapshot_failing` in the logs): then follow that alarm's entry.
2. If the worker is healthy but behind, the load needs a second worker: see "Added when needed" in the service
   README. Meanwhile bulk work (priority 1) waits behind interactive work by design.

## oldest-bulk-task

Bulk work (re-processing, requirement changes) has waited over 24 hours. Same checks as above; a large
re-processing after an activation can legitimately take long, so compare with the queue size metric first.

## dependency-outage

The LLM endpoint or the knowledge search has failed for 15 minutes. Tasks return to the queue without a result
and base skills keep appearing.
1. LLM: check the provider's status page and `GET /api/v1/models/qwen/qwen3-14b/endpoints` on OpenRouter.
2. Search: check the knowledge cluster in Atlas (Search Nodes, network access from the worker).
3. After 24 hours of outage tasks start counting attempts and will die; an admin may activate the agents-off
   version (or the self-hosted version) until the dependency is back.

## llm-endpoint-check-failing

The pinned endpoint (DeepInfra, fp8, zero retention, at or below the pinned price) is not available as pinned, so
the worker leases no LLM work. Check OpenRouter's endpoint and zero-retention lists. If the endpoint changed price,
quantization or retention, it no longer matches the qualified version: keep the agents off (activate the
agents-off version) and qualify a new version.

## search-latency

The 95th percentile knowledge search has been above 1 second for 15 minutes. Check the Search Nodes' CPU and
memory in Atlas. If load grew, size the Search Nodes up; if it started with a new snapshot, compare its index
definition with the pinned one.

## llm-budget-stop

Credits are used up or a budget limit was reached; LLM work stopped and returns to the queue. Check the spend in
OpenRouter's activity page against the expected volume before adding credit (the account owner does that). If the
spend is unexpected, find the cause in `llm_calls` (calls per purpose and task) first.

## llm-credit-low

The key's remaining credit is below 5 USD. Ask the account owner to add credit or raise the key's limit.

## llm-daily-cost

The day's LLM cost passed the budget set at launch. Compare `llm_calls` per purpose with the day's uploads and
applications; a re-processing after an activation costs more by design.

## llm-key-age

An LLM key is older than 90 days. Rotate it: the account owner creates a new key with the same guardrail and
limit, stores it in the SSM parameter, then restart the worker (`systemctl restart screening-worker`) and delete
the old key.

## worker-version-inactive

A worker runs a version that is neither active nor requested, so it leases nothing. Usually a deploy of the wrong
tag: deploy the tag of the active version, or request the version's activation first (admin page).

## fairness-run-waiting

A version's re-screening has not settled 6 hours after re-processing ended. Look for applications with
`reprocess_version` set to the version that are still `waiting`: dead screens (requeue them), or a stalled worker.

## purge-waiting

A purge has waited over an hour for running tasks, or for scorer and allocation runs started before the
deletion. Find the running task naming the user or resume; if its worker died, the scheduler returns it when its
lease expires. For a run, check it is progressing; an abandoned run is marked failed by the services scheduler.

## purge-blocked-by-hold

A legal hold covers data whose purge is waiting. This is expected while a matter is open; it re-alarms daily.
When counsel releases the matter, release the hold on the admin page; the purge proceeds on its next run.

## drift-breach

A daily drift signal left its control limits: unlinked spans, agent outcome mix, inference acceptance or quote
failures, empty-text or non-English uploads. Open a review: compare the day's uploads with the baseline weeks
(layouts, languages, sources). If agent outcomes drifted, an admin may activate the agents-off version until the
cause is understood.
