"""The LLM gateway: the only code that talks to a model provider.

One OpenAI-compatible adapter serves two kinds of endpoint, chosen by the pipeline version's `llm` pins:
- `openrouter`: `qwen/qwen3-14b` pinned to one provider and quantization, zero data retention, no fallback, no
  reasoning. Every reply must name the pinned provider and service tier, or it is discarded.
- `vllm`: the self-hosted build the study validated, with the study's own request settings.

Errors fall into three classes, which decide what happens to the task (see screening.queue):
- `LLMError`: the model answered but the reply cannot be used (not JSON, or not valid under the schema). The agent
  records `model_error` for that item, as in the study.
- `Outage`: the endpoint could not answer after the retries, timed out, or was answered by an endpoint other than
  the pinned one. Nothing is recorded for the item and the task returns to the queue (queue rule 9).
- `BudgetStop`: credits used up or a budget limit reached. LLM work halts and an alarm fires.

Every request writes one `llm_calls` row (purpose, task, version, provider and tier served, generation id, token
counts, latency, status and cost). Prompt text and replies are never stored or logged.
"""
import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

OPENROUTER_URL = "https://openrouter.ai/api/v1"
TIMEOUT_SECONDS = 60
RETRIES = 3
RETRY_AFTER_CAP = 60
RETRY_STATUS = {429, 502, 503}
CONCURRENCY = 16
PIN_CHECK_SECONDS = 3600


class LLMError(RuntimeError):
    """A reply that cannot be used; the agent records it as a model error for that item."""


class Outage(RuntimeError):
    """The pinned endpoint did not answer usably; the task returns to the queue without a result."""


class BudgetStop(Outage):
    """Credits are used up or a budget limit was reached; LLM work stops until an operator acts."""


def prompt_hash(*parts):
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


def valid(value, schema):
    """True when `value` satisfies the subset of JSON Schema the agents use: object, properties, required,
    boolean, string, enum."""
    if "enum" in schema:
        return value in schema["enum"]
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict) or any(k not in value for k in schema.get("required", [])):
            return False
        props = schema.get("properties", {})
        return all(k in props and valid(v, props[k]) for k, v in value.items())
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "string":
        return isinstance(value, str)
    return True


def _retry_after(headers):
    try:
        return min(float(headers.get("Retry-After")), RETRY_AFTER_CAP)
    except (TypeError, ValueError):
        return None


class Gateway:
    """`pins` is the pipeline version's `llm` record. `key` is the provider key (OpenRouter only), read by the
    caller from its secret store. `db` receives `llm_calls` rows. Set `context` per task: task id, version."""

    def __init__(self, pins, key=None, url=None, db=None, opener=urllib.request.urlopen, sleep=time.sleep,
                 clock=time.monotonic):
        self.pins, self.key, self.db = pins, key, db
        self.kind = pins["provider"]
        if self.kind not in ("openrouter", "vllm"):
            raise ValueError(f"unknown LLM provider {self.kind!r}")
        self.url = (url or pins.get("url") or (OPENROUTER_URL if self.kind == "openrouter" else None)).rstrip("/")
        self.opener, self.sleep, self.clock = opener, sleep, clock
        self.context = {}
        self._checked_at = None
        self._lock = threading.Lock()

    # requests ----------------------------------------------------------------------------------------------

    def body(self, system, user, schema, name, max_tokens, seed=None):
        p = self.pins
        body = {"model": p["model"], "temperature": p.get("temperature", 0),
                "seed": p.get("seed", 13) if seed is None else seed, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": name, "strict": True, "schema": schema}}}
        if self.kind == "openrouter":
            body["provider"] = {"only": [p["endpoint"]], "quantizations": [p["quantization"]],
                                "allow_fallbacks": False, "zdr": True, "data_collection": "deny",
                                "require_parameters": True}
            body["service_tier"] = p.get("service_tier", "default")
            body["reasoning"] = {"effort": p.get("reasoning", "none")}
        else:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return body

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.kind == "openrouter":
            h["Authorization"] = f"Bearer {self.key}"
            h["X-OpenRouter-Metadata"] = "enabled"
        return h

    def _send(self, method, path, body=None):
        """(status, headers, parsed JSON or None). Network errors and timeouts come back as status 0."""
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"{self.url}/{path}", data=data, headers=self._headers(), method=method)
        try:
            with self.opener(req, timeout=TIMEOUT_SECONDS) as r:
                return r.status, dict(r.headers), json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            try:
                payload = json.loads(e.read() or b"null")
            except ValueError:
                payload = None
            return e.code, dict(e.headers or {}), payload
        except (OSError, ValueError):  # connection refused, reset, timeout, unreadable body
            return 0, {}, None

    def _post(self, body):
        """The response JSON, retrying rate limits and server errors; raises Outage or BudgetStop."""
        for attempt in range(RETRIES + 1):
            status, headers, payload = self._send("POST", "chat/completions", body)
            if status == 200 and isinstance(payload, dict) and not payload.get("error"):
                return payload
            wait = _retry_after(headers)
            source = ((payload or {}).get("error") or {}).get("metadata") or {}
            if status == 402 and wait is None:
                raise BudgetStop("credits used up (402)")
            if status == 403 and "limit_source" in source:
                raise BudgetStop(f"budget stop ({source['limit_source']})")
            retryable = status in RETRY_STATUS or status == 0 or (status == 402 and wait is not None)
            if not retryable or attempt == RETRIES:
                raise Outage(f"endpoint failed with status {status}")
            self.sleep(wait if wait is not None else 2 ** attempt)
        raise AssertionError("unreachable")

    def served(self, payload):
        """(provider, service tier) that answered, as the response reports them."""
        provider = payload.get("provider")
        meta = payload.get("openrouter_metadata") or {}
        if provider is None:
            used = [e for e in meta.get("endpoints") or [] if e.get("selected") or e.get("used")]
            provider = (used or [{}])[-1].get("provider_name")
        return provider, payload.get("service_tier")

    def json(self, system, user, schema, name="reply", max_tokens=400, seed=None):
        """The parsed reply. Raises LLMError for an unusable reply, Outage or BudgetStop otherwise."""
        self.check_endpoint()
        start = self.clock()
        row = {"purpose": name, "status": "ok", "provider": None, "service_tier": None, "generation_id": None,
               "input_tokens": None, "output_tokens": None, "reasoning_tokens": None, "cost": None}
        try:
            payload = self._post(self.body(system, user, schema, name, max_tokens, seed))
            usage = payload.get("usage") or {}
            provider, tier = self.served(payload) if self.kind == "openrouter" else (self.pins["model"], None)
            row.update(provider=provider, service_tier=tier, generation_id=payload.get("id"),
                       input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                       reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                       cost=usage.get("cost"))
            if self.kind == "openrouter" and (
                    (provider or "").lower() != self.pins["endpoint"].lower()
                    or tier not in (None, self.pins.get("service_tier", "default"))):
                raise Outage(f"answered by {provider!r} at tier {tier!r}, not the pinned endpoint")
            try:
                content = payload["choices"][0]["message"]["content"]
                reply = json.loads(content)
            except (KeyError, IndexError, TypeError, ValueError) as e:
                raise LLMError(f"reply is not JSON: {type(e).__name__}") from e
            if not valid(reply, schema):
                raise LLMError("reply does not match the schema")
            return reply
        except BudgetStop:
            row["status"] = "budget_stop"
            raise
        except Outage:
            row["status"] = "outage"
            raise
        except LLMError:
            row["status"] = "invalid_reply"
            raise
        finally:
            row["latency_seconds"] = round(self.clock() - start, 3)
            self._log(row)

    def map(self, fn, items):
        """fn over items with up to CONCURRENCY calls in flight; an exception from any item is raised here."""
        with ThreadPoolExecutor(CONCURRENCY) as pool:
            return list(pool.map(fn, items))

    # pinning ------------------------------------------------------------------------------------------------

    def check_endpoint(self, force=False):
        """For a self-hosted version: the server serves the pinned model. For OpenRouter versions: the pinned provider's endpoint is listed, at the pinned quantization, at or
        below the pinned price, and on the zero-retention list without safety retention. Checked at start and
        then hourly; a failing check is an Outage."""
        now = self.clock()
        with self._lock:
            if not force and self._checked_at is not None and now - self._checked_at < PIN_CHECK_SECONDS:
                return
            p = self.pins
            if self.kind == "vllm":
                status, _, models = self._send("GET", "models")
                served = [m.get("id") for m in (models or {}).get("data", [])] if status == 200 else []
                if p["model"] not in served:
                    raise Outage(f"the server does not serve {p['model']} ({status})")
                self._checked_at = now
                return
            status, _, listed = self._send("GET", f"models/{p['model']}/endpoints")
            if status != 200:
                raise Outage(f"endpoint list unavailable ({status})")
            status, _, zdr = self._send("GET", "endpoints/zdr")
            if status != 200:
                raise Outage(f"zero-retention list unavailable ({status})")

            def ours(e):
                return (e.get("provider_name") or "").lower() == p["endpoint"].lower() \
                    and e.get("quantization") == p["quantization"]
            mine = [e for e in (listed or {}).get("data", {}).get("endpoints", []) if ours(e)]
            if not mine:
                raise Outage("the pinned endpoint is not listed")
            price = mine[0].get("pricing") or {}
            for part in ("prompt", "completion"):
                if float(price.get(part, "inf")) > p["max_price"][part]:
                    raise Outage(f"{part} price {price.get(part)} is above the pinned price")
            safe = [e for e in (zdr or {}).get("data", [])
                    if ours(e) and str(e.get("model_id", "")).startswith(p["model"]) and not e.get("safety_retention")]
            if not safe:
                raise Outage("the pinned endpoint is not on the zero-retention list without safety retention")
            self._checked_at = now

    # call records ----------------------------------------------------------------------------------------------

    def credit_remaining(self):
        """The key's remaining credit in USD (None without a limit), for the low-credit alarm."""
        if self.kind != "openrouter":
            return None
        status, _, payload = self._send("GET", "key")
        if status != 200:
            raise Outage(f"key status unavailable ({status})")
        return (payload or {}).get("data", {}).get("limit_remaining")

    def _log(self, row):
        from screening import metrics
        metrics.emit("llm_calls", 1, status=row["status"])
        if row.get("cost"):
            metrics.emit("llm_cost", row["cost"])
        if self.db is None:
            return
        self.db.llm_calls.insert_one({**row, "model": self.pins["model"], "task_id": self.context.get("task_id"),
                                      "pipeline_version": self.context.get("pipeline_version"),
                                      "created_at": datetime.now(UTC)})


class Unavailable:
    """Stands in for the gateway in an agents-off version: any call is a programming error."""

    def check_endpoint(self, force=False):
        return None

    def json(self, *args, **kwargs):
        raise RuntimeError("this pipeline version makes no LLM calls")

    def map(self, fn, items):
        return [fn(i) for i in items]
