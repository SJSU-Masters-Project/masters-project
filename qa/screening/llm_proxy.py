"""Counting reverse proxy for an OpenAI-compatible LLM endpoint (independent observer).

Purpose: establish, independently of the engine's own report, that real LLM requests were made
during a screening run. It forwards requests unchanged to the real upstream and records ONLY
metadata per request: UTC time, method, path, HTTP status, duration, model name, token usage and
a SHA-256 of the request body. It never stores request/response bodies, prompts, replies,
quotes or credentials (Authorization is forwarded, not recorded).

``mode`` can be switched at runtime for failure-path tests that go through the REAL engine:
  "pass"  forward to upstream (default)
  "down"  answer 503 without contacting upstream  (model outage)

This is not a mock model: with ``mode="pass"`` the replies are the upstream model's own.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse


class CountingProxy:
    def __init__(self, upstream_base_url: str, port: int = 0):
        up = urlparse(upstream_base_url)
        self.upstream_origin = f"{up.scheme}://{up.netloc}"
        self.base_path = up.path.rstrip("/")  # e.g. /v1
        self.mode = "pass"
        self.records: list[dict] = []
        self._lock = threading.Lock()
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence
                pass

            def _handle(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                t0 = time.time()
                status, payload, model, usage = 503, b'{"error":"qa_proxy_down"}', None, None
                try:
                    model = json.loads(body).get("model") if body else None
                except (ValueError, AttributeError):
                    model = None
                if proxy.mode == "pass":
                    req = urllib.request.Request(
                        proxy.upstream_origin + self.path,
                        data=body or None,
                        method=self.command,
                        headers={
                            k: v
                            for k, v in self.headers.items()
                            if k.lower() not in ("host", "content-length", "connection")
                        },
                    )
                    try:
                        with urllib.request.urlopen(req, timeout=600) as r:
                            status, payload = r.status, r.read()
                    except urllib.error.HTTPError as e:
                        status, payload = e.code, e.read()
                    except Exception:
                        status, payload = 502, b'{"error":"qa_proxy_upstream_unreachable"}'
                    try:
                        usage = json.loads(payload).get("usage")
                    except (ValueError, AttributeError):
                        usage = None
                if self.command == "POST":
                    with proxy._lock:
                        proxy.records.append(
                            {
                                "t": time.time(),
                                "path": self.path,
                                "status": status,
                                "seconds": round(time.time() - t0, 3),
                                "model": model,
                                "usage": usage,
                                "request_sha256": hashlib.sha256(body).hexdigest(),
                                "mode": proxy.mode,
                            }
                        )
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = _handle  # noqa: N815

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        """Value for the worker's SCREENING_LLM_BASE_URL."""
        return f"http://127.0.0.1:{self.port}{self.base_path}"

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.httpd.shutdown()

    def count(self, since: float = 0.0, ok_only: bool = False) -> int:
        with self._lock:
            return sum(
                1 for r in self.records if r["t"] >= since and (not ok_only or r["status"] == 200)
            )

    def summary(self, since: float = 0.0) -> dict:
        with self._lock:
            rs = [r for r in self.records if r["t"] >= since]
        usage = [r["usage"] for r in rs if isinstance(r.get("usage"), dict)]
        return {
            "requests": len(rs),
            "ok": sum(r["status"] == 200 for r in rs),
            "errors": sum(r["status"] != 200 for r in rs),
            "models": sorted({r["model"] for r in rs if r["model"]}),
            "prompt_tokens": sum(
                u.get("prompt_tokens", u.get("input_tokens", 0)) for u in usage
            ),
            "completion_tokens": sum(
                u.get("completion_tokens", u.get("output_tokens", 0)) for u in usage
            ),
            "distinct_request_bodies": len({r["request_sha256"] for r in rs}),
        }
