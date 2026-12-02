"""Synthetic transport replies must obey the requested response schema."""

import json

import pytest

from services.screening_worker.llm_client import LLMError, OpenAICompatibleClient


def test_timed_out_generation_is_not_silently_resubmitted(monkeypatch):
    import services.screening_worker.llm_client as transport

    attempts = []

    def timeout(*args, **kwargs):
        attempts.append(True)
        raise TimeoutError("synthetic ambiguous delivery")

    monkeypatch.setattr(transport.urllib.request, "urlopen", timeout)
    monkeypatch.setattr(transport.time, "sleep", lambda seconds: None)
    client = OpenAICompatibleClient(base_url="http://synthetic.invalid/v1", model="synthetic")
    with pytest.raises(TimeoutError):
        client._post({})
    assert len(attempts) == 1


@pytest.mark.parametrize("supported", ["false", 0, None, [], True])
def test_llm_reply_is_validated_before_any_support_is_accepted(monkeypatch, supported):
    client = OpenAICompatibleClient(base_url="http://synthetic.invalid/v1", model="synthetic")
    reply = {"supported": supported}
    monkeypatch.setattr(
        client, "_post", lambda body: {"choices": [{"message": {"content": json.dumps(reply)}}]}
    )
    schema = {
        "type": "object",
        "required": ["supported"],
        "properties": {"supported": {"type": "boolean"}},
    }
    if supported is True:
        result, call_id = client.json_call("synthetic", "synthetic", schema)
        assert result == {"supported": True}
        assert call_id and client.failures == 0
    else:
        with pytest.raises(LLMError):
            client.json_call("synthetic", "synthetic", schema)
        assert client.failures == 1


def test_anthropic_messages_api_tool_use_and_schema_validation(monkeypatch):
    client = OpenAICompatibleClient(
        base_url="http://127.0.0.1:9999/v1",
        model="claude-haiku-4-5",
        api_key="sk-ant-test-key",
    )
    headers = client._headers()
    assert headers["x-api-key"] == "sk-ant-test-key"
    assert headers["anthropic-version"] == "2023-06-01"
    assert "Authorization" not in headers

    captured = {}

    def fake_post(body, path="chat/completions"):
        captured["path"] = path
        captured["body"] = body
        return {
            "content": [{"type": "tool_use", "name": "transfer", "input": {"supported": True}}],
            "usage": {"input_tokens": 120, "output_tokens": 25},
        }

    monkeypatch.setattr(client, "_post", fake_post)
    schema = {
        "type": "object",
        "required": ["supported"],
        "properties": {"supported": {"type": "boolean"}},
    }
    reply, call_id = client.json_call("sys", "usr", schema, name="transfer")
    assert captured["path"] == "messages"
    assert captured["body"]["tool_choice"] == {"type": "tool", "name": "transfer"}
    assert reply == {"supported": True}
    assert call_id and client.prompt_tokens == 120 and client.completion_tokens == 25

    # Invalid boolean string from Anthropic tool_use is still rejected by jsonschema
    monkeypatch.setattr(
        client,
        "_post",
        lambda body, path="chat/completions": {
            "content": [{"type": "tool_use", "name": "transfer", "input": {"supported": "false"}}]
        },
    )
    with pytest.raises(LLMError):
        client.json_call("sys", "usr", schema, name="transfer")
    assert client.failures == 1
