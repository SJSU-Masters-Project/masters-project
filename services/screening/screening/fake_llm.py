"""A stand-in for the LLM endpoint, for tests and the local stack only. It speaks the OpenAI-compatible API the
gateway uses, including OpenRouter's endpoint and zero-retention lists, and answers from the study's own decisions
in the parity fixture:

- agent T: the logged reply for the exact prompt (by prompt hash);
- agent U: the decision the study made for the same term and sentence, mapped onto the skills and passages shown
  in this prompt (by skill label and passage title);
- anything else: a fixed, cautious answer (term unresolvable, inference not supported, profile with only the
  first line as the name).

    SCREENING_ENV=local python -m screening.fake_llm [--port 8090]
    curl -X POST localhost:8090/v1/__outage -d '{"on": true}'     # answer 503 until switched off again
"""
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from screening.llm import prompt_hash

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "parity"
MODEL = "qwen/qwen3-14b"
U_PROMPT = re.compile(r"<term>(.*?)</term>\n<context>(.*?)</context>\n", re.S)
SKILL = re.compile(r'<skill id="(s\d+)">(.*?): ', re.S)
PASSAGE = re.compile(r'<passage id="(p\d+)" title="(.*?)">', re.S)


class Replies:
    def __init__(self, fixture=FIXTURE):
        self.t, self.u = {}, {}
        with open(fixture / "t_replies.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                self.t[r["hash"]] = r["reply"]
        with open(fixture / "u_calls.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                self.u[(r["term"], r["context"])] = (r["reply"], r["chosen"])

    def answer(self, system, user):
        from screening.handlers import P_SYSTEM
        from screening.mechanisms import T_SYSTEM, U_SYSTEM
        if system == T_SYSTEM:
            return self.t.get(prompt_hash(system, user)) or {"supported": False, "evidence_id": None, "quote": "",
                                                              "confidence": "low"}
        if system == U_SYSTEM:
            m = U_PROMPT.match(user)
            passages = {title: pid for pid, title in PASSAGE.findall(user)}
            skills = {label: sid for sid, label in SKILL.findall(user)}
            known = self.u.get(m.groups()) if m else None
            if known is None:
                return {"outcome": "unresolvable", "esco_id": None,
                        "passage_id": next(iter(passages.values()), None), "confidence": "low"}
            reply, chosen = known
            return {"outcome": reply["outcome"], "esco_id": skills.get(chosen["skill"]),
                    "passage_id": passages.get(chosen["passage"]) or next(iter(passages.values()), None),
                    "confidence": reply.get("confidence") or "low"}
        if system == P_SYSTEM:
            text = re.sub(r"^<resume>|</resume>$", "", user).strip()
            first = text.splitlines()[0].strip() if text else None
            return {"fullName": first, "phone": None, "location": None, "headline": None, "academic": [],
                    "experience": [], "projects": []}
        return {}

    def completion(self, body):
        system, user = body["messages"][0]["content"], body["messages"][1]["content"]
        return {"id": f"gen-{prompt_hash(system, user)}", "provider": "DeepInfra", "service_tier": "default",
                "model": body.get("model", MODEL),
                "choices": [{"message": {"role": "assistant", "content": json.dumps(self.answer(system, user))}}],
                "usage": {"prompt_tokens": len(user) // 4, "completion_tokens": 32, "cost": 0.0,
                          "completion_tokens_details": {"reasoning_tokens": 0}}}


ENDPOINT = {"provider_name": "DeepInfra", "quantization": "fp8", "model_id": MODEL, "safety_retention": False,
            "pricing": {"prompt": "0.00000012", "completion": "0.00000024"}}


def make_handler(replies, state):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if state["outage"]:
                return self._send(503, {"error": {"code": 503, "message": "no provider available"}})
            if self.path.endswith("/endpoints/zdr"):
                return self._send(200, {"data": [ENDPOINT]})
            if self.path.endswith("/endpoints"):
                return self._send(200, {"data": {"id": MODEL, "endpoints": [ENDPOINT]}})
            if self.path.endswith("/models"):
                return self._send(200, {"data": [{"id": MODEL}]})
            self._send(404, {"error": {"code": 404}})

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path.endswith("/__outage"):
                state["outage"] = bool(body.get("on"))
                return self._send(200, {"outage": state["outage"]})
            if state["outage"]:
                return self._send(503, {"error": {"code": 503, "message": "no provider available"}})
            state["calls"] += 1
            self._send(200, replies.completion(body))

        def log_message(self, *args):  # requests carry resume text; nothing is logged
            pass

    return Handler


def serve(port=8090, replies=None):
    """Start the server in a background thread; returns (server, state). `state["outage"]` switches 503s on."""
    state = {"outage": False, "calls": 0}
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(replies or Replies(), state))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, state


def main(argv):
    from screening.settings import is_development
    if not is_development():
        sys.exit("refused: the stand-in LLM runs only in a local or test environment")
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8090
    server, _ = serve(port)
    print(f"stand-in LLM at http://127.0.0.1:{port}/v1", flush=True)
    threading.Event().wait()


if __name__ == "__main__":
    main(sys.argv[1:])
