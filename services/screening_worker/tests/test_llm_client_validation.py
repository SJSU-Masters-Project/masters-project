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
