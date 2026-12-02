"""The LLM gateway against a fake endpoint: request bodies, pinning, error classes and call records."""
import io
import json
import urllib.error

import pytest

from screening.llm import BudgetStop, Gateway, LLMError, Outage, valid
from screening.mechanisms import u_schema

PINS = {"provider": "openrouter", "model": "qwen/qwen3-14b", "endpoint": "deepinfra", "quantization": "fp8",
        "service_tier": "default", "temperature": 0, "seed": 13, "reasoning": "none",
        "max_price": {"prompt": 1.2e-07, "completion": 2.4e-07}}
SCHEMA = u_schema(["s0"], ["p0"])
GOOD = {"outcome": "esco_skill", "esco_id": "s0", "passage_id": "p0", "confidence": "high"}
ENDPOINTS = {"data": {"endpoints": [{"provider_name": "DeepInfra", "quantization": "fp8",
                                     "pricing": {"prompt": "0.00000012", "completion": "0.00000024"}}]}}
ZDR = {"data": [{"provider_name": "DeepInfra", "quantization": "fp8", "model_id": "qwen/qwen3-14b-04-28",
                 "safety_retention": False}]}


class Resp(io.BytesIO):
    def __init__(self, status, payload, headers=None):
        super().__init__(json.dumps(payload).encode())
        self.status, self.headers = status, headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def completion(reply=GOOD, provider="DeepInfra", tier="default", reasoning=0):
    return {"id": "gen-1", "provider": provider, "service_tier": tier,
            "choices": [{"message": {"content": json.dumps(reply) if not isinstance(reply, str) else reply}}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 32, "cost": 0.0001,
                      "completion_tokens_details": {"reasoning_tokens": reasoning}}}


class Fake:
    """Answers GET pinning requests from fixed lists and POSTs from a queue of (status, payload, headers)."""

    def __init__(self, *posts, endpoints=ENDPOINTS, zdr=ZDR):
        self.posts, self.endpoints, self.zdr, self.sent = list(posts), endpoints, zdr, []

    def __call__(self, req, timeout):
        assert timeout == 60
        if req.get_method() == "GET":
            if req.full_url.endswith("/models"):
                return Resp(200, {"data": [{"id": "Qwen/Qwen3-14B-AWQ"}]})
            payload = self.endpoints if req.full_url.endswith("/endpoints") else self.zdr
            return Resp(200, payload)
        self.sent.append((dict(req.header_items()), json.loads(req.data)))
        status, payload, headers = self.posts.pop(0)
        if isinstance(status, Exception):
            raise status
        if status != 200:
            raise urllib.error.HTTPError(req.full_url, status, "x", headers, io.BytesIO(json.dumps(payload).encode()))
        return Resp(status, payload, headers)


class Rows:
    def __init__(self):
        self.rows = []
        self.llm_calls = self

    def insert_one(self, row):
        self.rows.append(row)


def gateway(fake, db=None, **pins):
    return Gateway({**PINS, **pins}, key="k", db=db, opener=fake, sleep=lambda s: None)


def test_openrouter_request_body_and_headers():
    fake = Fake((200, completion(), {}))
    assert gateway(fake).json("sys", "user", SCHEMA, name="resolution", max_tokens=120) == GOOD
    headers, body = fake.sent[0]
    assert headers["X-openrouter-metadata"] == "enabled" and headers["Authorization"] == "Bearer k"
    assert body["provider"] == {"only": ["deepinfra"], "quantizations": ["fp8"], "allow_fallbacks": False,
                                "zdr": True, "data_collection": "deny", "require_parameters": True}
    assert body["service_tier"] == "default" and body["reasoning"] == {"effort": "none"}
    assert (body["temperature"], body["seed"], body["max_tokens"]) == (0, 13, 120)
    assert body["response_format"]["json_schema"] == {"name": "resolution", "strict": True, "schema": SCHEMA}


def test_vllm_request_carries_the_study_settings_and_no_routing_fields():
    fake = Fake((200, completion(provider=None, tier=None), {}))
    g = Gateway({"provider": "vllm", "model": "Qwen/Qwen3-14B-AWQ", "url": "http://gpu:8000/v1"}, opener=fake)
    assert g.json("s", "u", SCHEMA, max_tokens=200) == GOOD
    _, body = fake.sent[0]
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["seed"] == 13
    assert not {"provider", "service_tier", "reasoning"} & set(body)
    other = Gateway({"provider": "vllm", "model": "Qwen/Qwen3-14B", "url": "http://gpu:8000/v1"}, opener=Fake())
    with pytest.raises(Outage, match="does not serve"):  # the self-hosted server must serve the pinned build
        other.check_endpoint()


def test_a_reply_from_another_provider_or_tier_is_discarded():
    with pytest.raises(Outage, match="not the pinned endpoint"):
        gateway(Fake((200, completion(provider="Together"), {}))).json("s", "u", SCHEMA)
    with pytest.raises(Outage):
        gateway(Fake((200, completion(tier="flex"), {}))).json("s", "u", SCHEMA)


def test_unusable_replies_are_llm_errors():
    with pytest.raises(LLMError, match="not JSON"):
        gateway(Fake((200, completion(reply="not json"), {}))).json("s", "u", SCHEMA)
    with pytest.raises(LLMError, match="schema"):
        gateway(Fake((200, completion(reply={**GOOD, "esco_id": "s7"}), {}))).json("s", "u", SCHEMA)


def test_rate_limits_and_server_errors_are_retried_then_become_an_outage():
    fake = Fake((429, {}, {"Retry-After": "2"}), (502, {}, {}), (200, completion(), {}))
    assert gateway(fake).json("s", "u", SCHEMA) == GOOD
    fake = Fake(*[(503, {}, {})] * 4)
    with pytest.raises(Outage):
        gateway(fake).json("s", "u", SCHEMA)
    assert len(fake.sent) == 4  # one try and three retries
    with pytest.raises(Outage):
        gateway(Fake(*[(urllib.error.URLError("refused"), None, None)] * 4)).json("s", "u", SCHEMA)


def test_credits_and_budget_stops_halt_without_retrying():
    fake = Fake((402, {"error": {"code": 402, "message": "insufficient credits"}}, {}))
    with pytest.raises(BudgetStop):
        gateway(fake).json("s", "u", SCHEMA)
    budget = {"error": {"code": 403, "metadata": {"limit_source": "openrouter_key_limit"}}}
    with pytest.raises(BudgetStop, match="openrouter_key_limit"):
        gateway(Fake((403, budget, {}))).json("s", "u", SCHEMA)
    fake = Fake((402, {"error": {"metadata": {"limit_source": "openrouter_in_flight_budget"}}}, {"Retry-After": "1"}),
                (200, completion(), {}))
    assert gateway(fake).json("s", "u", SCHEMA) == GOOD  # a 402 with Retry-After is waited out


def test_endpoint_pinning_check():
    gateway(Fake()).check_endpoint()
    pricier = {"data": {"endpoints": [{**ENDPOINTS["data"]["endpoints"][0],
                                       "pricing": {"prompt": "0.0000002", "completion": "0.00000024"}}]}}
    with pytest.raises(Outage, match="price"):
        gateway(Fake(endpoints=pricier)).check_endpoint()
    with pytest.raises(Outage, match="not listed"):
        gateway(Fake(endpoints={"data": {"endpoints": []}})).check_endpoint()
    retained = {"data": [{**ZDR["data"][0], "safety_retention": True}]}
    with pytest.raises(Outage, match="zero-retention"):
        gateway(Fake(zdr=retained)).check_endpoint()
    with pytest.raises(Outage, match="zero-retention"):  # a failing check stops calls before any is sent
        gateway(Fake((200, completion(), {}), zdr={"data": []})).json("s", "u", SCHEMA)


def test_every_call_writes_a_record_without_prompt_text():
    db = Rows()
    g = gateway(Fake((200, completion(), {}), (503, {}, {}), (503, {}, {}), (503, {}, {}), (503, {}, {})), db=db)
    g.context = {"task_id": "t1", "pipeline_version": "v1"}
    g.json("secret system", "secret resume text", SCHEMA, name="resolution")
    with pytest.raises(Outage):
        g.json("secret system", "secret resume text", SCHEMA, name="resolution")
    ok, failed = db.rows
    assert ok["status"] == "ok" and failed["status"] == "outage"
    assert (ok["provider"], ok["service_tier"], ok["generation_id"]) == ("DeepInfra", "default", "gen-1")
    assert (ok["input_tokens"], ok["output_tokens"], ok["reasoning_tokens"], ok["cost"]) == (900, 32, 0, 0.0001)
    assert ok["task_id"] == "t1" and ok["pipeline_version"] == "v1" and ok["purpose"] == "resolution"
    assert "secret" not in json.dumps(db.rows, default=str)


def test_schema_check():
    assert valid(GOOD, SCHEMA)
    assert not valid({**GOOD, "extra": 1}, SCHEMA)
    assert not valid({k: v for k, v in GOOD.items() if k != "confidence"}, SCHEMA)
