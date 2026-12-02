# Ported from the screening study's code (what-screening-cannot-read); logic, constants and prompts unchanged.
"""Client for a language model served by vLLM through its OpenAI-compatible API. By default requests use
temperature zero and a fixed seed; callers can override both. JSON replies are constrained to a schema. With a log
path, every JSON request and every answered yes/no request is appended to a log with its reply, so any decision
can be traced to the exact text the model saw.
"""
import hashlib
import json
import math
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


class LLMError(RuntimeError):
    pass


def prompt_hash(*parts):
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


class Client:
    def __init__(self, model, url="http://localhost:8000/v1", seed=13, timeout=300, log_path=None, workers=48,
                 extra=None):
        self.model, self.url, self.seed, self.timeout, self.workers = model, url.rstrip("/"), seed, timeout, workers
        self.extra = extra or {}  # passed through to the request body, e.g. chat template options
        self.log_path, self._lock = log_path, threading.Lock()
        self.usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "failures": 0, "seconds": 0.0}

    def _post(self, body, path="chat/completions"):
        req = urllib.request.Request(f"{self.url}/{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read())
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)

    def json(self, system, user, schema, name="reply", max_tokens=400, seed=None):
        """Parsed JSON reply. Raises LLMError when the reply cannot be obtained or parsed. `seed` overrides the
        client seed for this request; a client made with seed=None sends no seed."""
        seed = self.seed if seed is None else seed
        body = {"model": self.model, "temperature": 0, "max_tokens": max_tokens, **({"seed": seed} if seed is not None else {}),
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_schema", "json_schema": {"name": name, "schema": schema}},
                **self.extra}
        start = time.time()
        reply, error = None, None
        try:
            out = self._post(body)
            content = out["choices"][0]["message"]["content"]
            reply = json.loads(content)
            usage = out.get("usage", {})
        except (OSError, KeyError, IndexError, TypeError, ValueError) as exc:  # TypeError: no content
            error, usage = f"{type(exc).__name__}: {exc}", {}
        elapsed = time.time() - start
        with self._lock:
            self.usage["calls"] += 1
            self.usage["seconds"] += elapsed
            self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
            self.usage["completion_tokens"] += usage.get("completion_tokens", 0)
            self.usage["failures"] += error is not None
            if self.log_path:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"hash": prompt_hash(system, user), "model": self.model, "system": system,
                                        "user": user, "reply": reply, "error": error, "seconds": round(elapsed, 3),
                                        "usage": usage}, ensure_ascii=False) + "\n")
        if error:
            raise LLMError(error)
        return reply

    def yes_probability(self, system, user):
        """P(yes) / (P(yes) + P(no)) for the first answer token, summing case and spacing variants among the top 20
        log-probabilities; None when neither appears."""
        body = {"model": self.model, "temperature": 0, "seed": self.seed, "max_tokens": 1, "logprobs": True,
                "top_logprobs": 20, "messages": [{"role": "system", "content": system},
                                                 {"role": "user", "content": user}], **self.extra}
        out = self._post(body)
        top = out["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        p = {"yes": 0.0, "no": 0.0}
        for t in top:
            key = t["token"].strip().lower()
            if key in p:
                p[key] += math.exp(t["logprob"])
        prob = p["yes"] / (p["yes"] + p["no"]) if p["yes"] + p["no"] else None
        with self._lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += out.get("usage", {}).get("prompt_tokens", 0)
            if self.log_path:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"hash": prompt_hash(system, user), "model": self.model, "system": system,
                                        "user": user, "top_logprobs": top, "p_yes": prob}, ensure_ascii=False) + "\n")
        return prob

    def complete(self, prompt, max_tokens=64):
        """Greedy raw-text continuation of `prompt`, without a chat template."""
        out = self._post({"model": self.model, "prompt": prompt, "temperature": 0, "seed": self.seed,
                          "max_tokens": max_tokens}, "completions")
        with self._lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += out.get("usage", {}).get("prompt_tokens", 0)
            self.usage["completion_tokens"] += out.get("usage", {}).get("completion_tokens", 0)
        return out["choices"][0]["text"]

    def map(self, fn, items):
        """fn over items with concurrent requests, results in input order."""
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return list(pool.map(fn, items))
