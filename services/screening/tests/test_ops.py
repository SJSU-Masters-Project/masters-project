"""Operations as code: every alarm has a runbook entry and a metric the code emits; the systemd units, deploy
workflow and IAM templates keep their safety settings."""
import json
import re
from pathlib import Path

import yaml

from screening import alarms

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
DEPLOY = REPO / "deploy" / "screening"


def test_every_alarm_has_a_runbook_entry_and_every_entry_an_alarm():
    headings = set(re.findall(r"^## ([a-z0-9-]+)$", (ROOT / "RUNBOOK.md").read_text(), re.M))
    assert headings == set(alarms.ALARMS)


def test_every_alarmed_metric_is_emitted_by_the_code():
    source = "\n".join(p.read_text() for p in (ROOT / "screening").rglob("*.py") if p.name != "alarms.py")
    for name, (metric, *_rest) in alarms.ALARMS.items():
        assert f'"{metric}"' in source, f"{name}: nothing emits {metric}"


def test_alarm_definitions_and_test_signals_breach_their_thresholds():
    specs = alarms.definitions("staging", "arn:aws:sns:us-west-2:1:ops", 3.0)
    assert len(specs) == len(alarms.ALARMS)
    for s in specs:
        assert s["AlarmName"].startswith("screening-staging-") and s["Dimensions"][0]["Value"] == "staging"
        v = alarms.test_signal(s)
        assert (v < s["Threshold"]) if s["ComparisonOperator"] == "LessThanThreshold" else v > s["Threshold"]


def test_worker_unit_restarts_a_hung_worker_and_stops_after_the_longest_lease():
    unit = (DEPLOY / "screening-worker.service").read_text()
    for line in ("Type=notify", "NotifyAccess=main", "Restart=on-failure", "WatchdogSec=300", "TimeoutStopSec=2700",
                 "ExecStart=/opt/screening/current/.venv/bin/python -m screening.worker"):
        assert line in unit


def test_deploy_workflow_runs_only_from_screening_tags_with_one_environment_per_job():
    wf = yaml.safe_load((REPO / ".github" / "workflows" / "deploy-screening.yml").read_text())
    on = wf[True] if True in wf else wf["on"]
    assert on["push"]["tags"] == ["screening-v*"]
    jobs = wf["jobs"]
    assert "screening-v" in jobs["check-ref"]["steps"][0]["run"]
    assert jobs["staging"]["environment"] == "screening-staging" and jobs["staging"]["needs"] == "check-ref"
    assert jobs["production"]["environment"] == "screening-production" and jobs["production"]["needs"] == "staging"
    assert wf["permissions"] == {"contents": "read", "id-token": "write"}


def test_deploy_role_trusts_one_environment_and_sends_only_the_deploy_document():
    trust = json.loads((DEPLOY / "iam" / "deploy-trust.json").read_text())
    cond = trust["Statement"][0]["Condition"]["StringEquals"]
    assert cond["token.actions.githubusercontent.com:sub"].endswith(":environment:screening-${Environment}")
    policy = json.loads((DEPLOY / "iam" / "deploy-policy.json").read_text())
    actions = {a for s in policy["Statement"] for a in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])}
    assert actions == {"ssm:SendCommand", "ssm:ListCommands", "ssm:ListCommandInvocations"}
    to_instances = next(s for s in policy["Statement"] if s["Resource"].endswith(":instance/*"))
    assert to_instances["Condition"]["StringEquals"] == {"aws:ResourceTag/environment": "${Environment}"}


def test_worker_role_reads_resumes_and_its_parameters_only():
    policy = json.loads((DEPLOY / "iam" / "worker-policy.json").read_text())
    actions = {a for s in policy["Statement"] for a in ([s["Action"]] if isinstance(s["Action"], str) else s["Action"])}
    assert actions == {"s3:GetObject", "ssm:GetParameter", "ssm:GetParameters", "kms:Decrypt",
                       "cloudwatch:PutMetricData", "logs:CreateLogStream", "logs:PutLogEvents"}


def test_the_deploy_version_file_names_a_recorded_version():
    version = (ROOT / "versions" / "DEPLOY").read_text().strip()
    assert (ROOT / "versions" / f"{version}.json").exists()
