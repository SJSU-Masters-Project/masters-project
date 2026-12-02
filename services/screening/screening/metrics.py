"""Metrics as JSON log lines, published to CloudWatch when CLOUDWATCH_NAMESPACE is set (design section 11).

Each value is logged at once and, with a namespace set, buffered and sent once a minute. Dimensions are ids,
kinds and reasons only; nothing from a resume or a prompt is ever passed here.
"""
import json
import logging
import os
import threading
import time
from datetime import UTC, datetime

log = logging.getLogger("screening.metrics")
_buffer, _lock, _sent = [], threading.Lock(), [time.monotonic()]
FLUSH_SECONDS = 60


def emit(name, value, **dims):
    log.info(json.dumps({"metric": name, "value": value, **{k: str(v) for k, v in dims.items()}}))
    namespace = os.environ.get("CLOUDWATCH_NAMESPACE")
    if not namespace:
        return
    datum = {"MetricName": name, "Value": float(value), "Timestamp": datetime.now(UTC),
             "Dimensions": [{"Name": "environment", "Value": os.environ.get("SCREENING_ENV", "local")}]
             + [{"Name": k, "Value": str(v)[:250]} for k, v in dims.items() if k in ("kind", "priority")]}
    with _lock:
        _buffer.append(datum)
        due = time.monotonic() - _sent[0] >= FLUSH_SECONDS
    if due:
        flush(namespace)


def flush(namespace):
    with _lock:
        batch, _buffer[:] = list(_buffer), []
        _sent[0] = time.monotonic()
    if not batch:
        return
    import boto3
    client = boto3.client("cloudwatch")
    for i in range(0, len(batch), 1000):
        try:
            client.put_metric_data(Namespace=namespace, MetricData=batch[i:i + 1000])
        except Exception:  # metrics never stop the work; the missing heartbeat alarms instead
            log.exception("could not publish metrics")


def queue_state(db):
    """Queue size and oldest task age per priority, and the number of dead tasks."""
    now = datetime.now(UTC)
    for priority in (0, 1):
        queued = {"status": "queued", "priority": priority}
        emit("queue_size", db.tasks.count_documents(queued), priority=priority)
        oldest = db.tasks.find_one(queued, {"created_at": 1}, sort=[("created_at", 1)])
        age = (now - oldest["created_at"]).total_seconds() if oldest else 0
        emit("oldest_task_age_seconds", age, priority=priority)
    emit("dead_tasks", db.tasks.count_documents({"status": "dead"}))
