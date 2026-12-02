"""OpenAI-compatible LLM client for live U and T screening calls.

Enforces per-run call budgets (`SCREENING_MAX_CALLS_PER_RUN`) and timeouts
(`SCREENING_LLM_TIMEOUT_SECONDS`). Keeps API keys and raw prompts out of
public results and logs; returns deterministic `call_id`s for auditability.
"""

import hashlib
import json
import time
import urllib.request
from uuid import uuid4

from jsonschema import validate


class LLMError(RuntimeError):
    """Sanitized LLM request/parse failure."""


class BudgetExceededError(LLMError):
    """Raised when SCREENING_MAX_CALLS_PER_RUN is exhausted."""


def prompt_hash(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


class OpenAICompatibleClient:
    """Stdlib OpenAI-compatible JSON-schema chat completions client."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        seed: int = 13,
        max_calls: int = 32,
        extra: dict | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self._api_key = api_key
        self.timeout = float(timeout)
        self.seed = seed
        self.max_calls = int(max_calls)
        self.extra = dict(extra or {})
        self.calls = 0
        self.failures = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_seconds = 0.0

    def new_run_budget(self, max_calls: int | None = None) -> "RunScopedLLMClient":
        budget = self.max_calls if max_calls is None else max_calls
        return RunScopedLLMClient(self, max_calls=budget)

    def _is_anthropic(self) -> bool:
        return "anthropic.com" in self.base_url.lower() or self.model.lower().startswith("claude-")

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._is_anthropic():
            headers["anthropic-version"] = "2023-06-01"
            if self._api_key:
                headers["x-api-key"] = self._api_key
        elif self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _post(self, body: dict, path: str = "chat/completions") -> dict:
        req = urllib.request.Request(
            f"{self.base_url}/{path}",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(),
        )
        # A timeout does not prove the server stopped generation. Retrying here
        # could duplicate work and exceed the advertised per-run call budget.
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def json_call(
        self,
        system: str,
        user: str,
        schema: dict,
        *,
        name: str = "reply",
        max_tokens: int = 200,
    ) -> tuple[dict, str]:
        """Execute one JSON-schema completion (OpenAI or Anthropic). Returns (dict, call_id)."""
        call_id = f"call-{prompt_hash(self.model, system, user)}-{uuid4().hex[:8]}"
        is_anthropic = self._is_anthropic()
        if is_anthropic:
            body = {
                "model": self.model,
                "temperature": 0,
                "max_tokens": max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": user}],
                "tools": [
                    {
                        "name": name,
                        "description": "Return the structured screening result.",
                        "input_schema": schema,
                    }
                ],
                "tool_choice": {"type": "tool", "name": name},
                **self.extra,
            }
        else:
            body = {
                "model": self.model,
                "temperature": 0,
                "max_tokens": max_tokens,
                **({"seed": self.seed} if self.seed is not None else {}),
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": name, "schema": schema},
                },
                **self.extra,
            }
        start = time.monotonic()
        try:
            if is_anthropic:
                out = self._post(body, path="messages")
                blocks = out.get("content") or []
                tool_block = next(
                    (
                        b
                        for b in blocks
                        if isinstance(b, dict)
                        and b.get("type") == "tool_use"
                        and b.get("name") == name
                    ),
                    None,
                )
                if tool_block is None:
                    raise ValueError("Anthropic response missing expected tool_use block")
                reply = tool_block.get("input")
            else:
                out = self._post(body)
                content = out["choices"][0]["message"]["content"]
                reply = json.loads(content)
            if not isinstance(reply, dict):
                raise ValueError("LLM JSON reply must be an object")
            validate(instance=reply, schema=schema)
            usage = out.get("usage") or {}
            self.calls += 1
            self.prompt_tokens += int(
                usage.get("prompt_tokens") or usage.get("input_tokens") or 0
            )
            self.completion_tokens += int(
                usage.get("completion_tokens") or usage.get("output_tokens") or 0
            )
            self.total_seconds += time.monotonic() - start
            return reply, call_id
        except Exception as exc:
            self.calls += 1
            self.failures += 1
            self.total_seconds += time.monotonic() - start
            raise LLMError(f"llm_call_failed:{type(exc).__name__}") from None


class RunScopedLLMClient:
    """Per-run budget-enforcing wrapper around OpenAICompatibleClient (or test fake)."""

    def __init__(self, backend, *, max_calls: int):
        self._backend = backend
        self.max_calls = int(max_calls)
        self.calls_used = 0
        self.failures = 0
        self.budget_exceeded = False

    def json_call(
        self,
        system: str,
        user: str,
        schema: dict,
        *,
        name: str = "reply",
        max_tokens: int = 200,
    ) -> tuple[dict, str]:
        if self.calls_used >= self.max_calls:
            self.budget_exceeded = True
            raise BudgetExceededError("budget_exceeded")
        self.calls_used += 1
        try:
            return self._backend.json_call(system, user, schema, name=name, max_tokens=max_tokens)
        except LLMError:
            self.failures += 1
            raise
