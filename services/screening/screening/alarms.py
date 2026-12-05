"""CloudWatch alarms of the screening component, each answered by an entry in RUNBOOK.md.

    python -m screening.alarms apply <staging|production> <sns topic arn> <daily LLM budget USD>
    python -m screening.alarms inject <staging|production>      # one test signal per alarm, to see each fire

Metrics are published by screening.metrics under the namespace Careers/Screening with the dimension
`environment` (and `priority` for queue ages).
"""
import sys

NAMESPACE = "Careers/Screening"
# name: (metric, statistic, period seconds, periods, comparison, threshold, missing data, priority, what it means)
ALARMS = {
    "worker-heartbeat-missing": ("heartbeat", "Sum", 60, 5, "LessThanThreshold", 1, "breaching", None,
                                 "no worker heartbeat for 5 minutes"),
    "purge-heartbeat-missing": ("purge_heartbeat", "Sum", 300, 3, "LessThanThreshold", 1, "breaching", None,
                                "the purge process has stopped"),
    "services-scheduler-heartbeat-missing": ("services_scheduler_heartbeat", "Sum", 300, 3, "LessThanThreshold", 1,
                                             "breaching", None, "the services scheduler has stopped"),
    "dead-task": ("dead_tasks", "Maximum", 300, 1, "GreaterThanThreshold", 0, "notBreaching", None,
                  "a task used all its attempts"),
    "oldest-interactive-task": ("oldest_task_age_seconds", "Maximum", 60, 3, "GreaterThanThreshold", 900,
                                "notBreaching", "0", "interactive work waiting over 15 minutes"),
    "oldest-bulk-task": ("oldest_task_age_seconds", "Maximum", 300, 3, "GreaterThanThreshold", 86400,
                         "notBreaching", "1", "bulk work waiting over 24 hours"),
    "dependency-outage": ("dependency_outage", "Sum", 300, 3, "GreaterThanThreshold", 0, "notBreaching", None,
                          "the LLM endpoint or the knowledge search failing for 15 minutes"),
    "llm-endpoint-check-failing": ("llm_endpoint_failing", "Sum", 300, 3, "GreaterThanThreshold", 0,
                                   "notBreaching", None, "the pinned LLM endpoint fails its check for 15 minutes"),
    "search-latency": ("search_latency_seconds", "p95", 300, 3, "GreaterThanThreshold", 1.0, "notBreaching", None,
                       "95th percentile knowledge search above 1 s for 15 minutes"),
    "llm-budget-stop": ("llm_budget_stop", "Sum", 300, 1, "GreaterThanThreshold", 0, "notBreaching", None,
                        "credits used up or a budget limit reached"),
    "llm-credit-low": ("openrouter_credit_remaining", "Minimum", 3600, 1, "LessThanThreshold", 5.0,
                       "notBreaching", None, "the key's remaining credit is below 5 USD"),
    "llm-daily-cost": ("llm_cost", "Sum", 86400, 1, "GreaterThanThreshold", None, "notBreaching", None,
                       "the day's LLM cost is above the budget"),
    "llm-key-age": ("key_age_days", "Maximum", 3600, 1, "GreaterThanThreshold", 90, "notBreaching", None,
                    "an LLM key is older than 90 days"),
    "worker-version-inactive": ("worker_version_inactive", "Sum", 300, 1, "GreaterThanThreshold", 0,
                                "notBreaching", None, "a worker runs a version that is neither active nor requested"),
    "fairness-run-waiting": ("fairness_wait_too_long", "Sum", 3600, 1, "GreaterThanThreshold", 0, "notBreaching",
                             None, "a fairness run has waited over 6 hours"),
    "purge-waiting": ("purge_waiting_too_long", "Sum", 3600, 1, "GreaterThanThreshold", 0, "notBreaching", None,
                      "a purge has waited over an hour for running work or runs"),
    "purge-blocked-by-hold": ("purge_blocked_by_hold", "Sum", 86400, 1, "GreaterThanThreshold", 0,
                              "notBreaching", None, "a legal hold is blocking a purge"),
    "drift-breach": ("drift_breach", "Sum", 86400, 1, "GreaterThanThreshold", 0, "notBreaching", None,
                     "a daily drift signal left its control limits"),
}


def definitions(environment, topic, budget):
    out = []
    for name, (metric, stat, period, periods, cmp, threshold, missing, priority, text) in ALARMS.items():
        dims = [{"Name": "environment", "Value": environment}]
        if priority is not None:
            dims.append({"Name": "priority", "Value": priority})
        spec = {"AlarmName": f"screening-{environment}-{name}", "AlarmDescription": f"{text}. See RUNBOOK.md#{name}",
                "Namespace": NAMESPACE, "MetricName": metric, "Dimensions": dims, "Period": period,
                "EvaluationPeriods": periods, "ComparisonOperator": cmp,
                "Threshold": float(budget if threshold is None else threshold), "TreatMissingData": missing,
                "AlarmActions": [topic], "OKActions": [topic]}
        if stat.startswith("p"):
            spec["ExtendedStatistic"] = stat
        else:
            spec["Statistic"] = stat
        out.append(spec)
    return out


def apply(environment, topic, budget):
    import boto3
    cw = boto3.client("cloudwatch")
    for spec in definitions(environment, topic, budget):
        cw.put_metric_alarm(**spec)
        print(f"alarm {spec['AlarmName']}")


def test_signal(spec):
    """A value that breaches the alarm's threshold."""
    t = spec["Threshold"]
    return t - 1 if spec["ComparisonOperator"] == "LessThanThreshold" else t + 1


def inject(environment):
    import boto3
    cw = boto3.client("cloudwatch")
    for spec in definitions(environment, "arn:unused", 1.0):
        if spec["ComparisonOperator"] == "LessThanThreshold" and spec["TreatMissingData"] == "breaching":
            continue  # heartbeats fire by stopping the process, not by a value
        cw.put_metric_data(Namespace=NAMESPACE, MetricData=[
            {"MetricName": spec["MetricName"], "Dimensions": spec["Dimensions"], "Value": test_signal(spec)}])
        print(f"test signal for {spec['AlarmName']}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["apply"] and len(a) == 4:
        apply(a[1], a[2], float(a[3]))
    elif a[:1] == ["inject"] and len(a) == 2:
        inject(a[1])
    else:
        sys.exit(__doc__)
