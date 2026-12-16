from __future__ import annotations

import json
from typing import Any

import pytest

from src.config import Settings
from src.llm import (
    LLMCallLimitError,
    LLMClient,
    LLMRequestError,
    LLMResponseError,
    _RetryableRequestError,
    build_llm_client,
    parse_json_object,
)


def fake_settings(*, max_llm_calls: int = 10) -> Settings:
    return Settings(model="fake-model", fake_mode=True, max_llm_calls=max_llm_calls)


def response(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}]}


def test_parse_json_accepts_plain_and_fenced_objects() -> None:
    assert parse_json_object('{"ok": true}') == {"ok": True}
    assert parse_json_object('```json\n{"step": 1}\n```') == {"step": 1}


def test_parse_json_rejects_a_top_level_list() -> None:
    with pytest.raises(LLMResponseError, match="JSON object"):
        parse_json_object("[1, 2, 3]")


def test_real_request_uses_openai_compatible_url_and_bearer_header() -> None:
    captured: dict[str, Any] = {}

    def transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        captured.update(url=url, headers=headers, payload=payload, timeout=timeout)
        return response('{"answer": 42}')

    settings = Settings(
        base_url="https://example.test/v1/",
        api_key="test-key-not-real",
        model="example-model",
        timeout_seconds=12,
        temperature=0,
    )
    client = build_llm_client(settings, transport=transport)

    result = client.complete_json([{"role": "user", "content": "Return JSON."}])

    assert result == {"answer": 42}
    assert client.call_count == 1
    assert captured["url"] == "https://example.test/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer test-key-not-real"
    assert captured["payload"]["model"] == "example-model"
    assert captured["payload"]["temperature"] == 0
    assert captured["timeout"] == 12



def test_provider_reported_token_usage_is_accumulated() -> None:
    def transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        result = response('{"ok": true}')
        result["usage"] = {
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "total_tokens": 14,
        }
        return result

    settings = Settings(api_key="test-key-not-real", model="example-model")
    client = build_llm_client(settings, transport=transport)

    client.complete_json([{"role": "user", "content": "Return JSON."}])
    client.complete_json([{"role": "user", "content": "Return JSON again."}])

    assert client.usage_calls == 2
    assert client.usage == {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}

def test_invalid_json_is_retried_once_then_succeeds() -> None:
    client = LLMClient(fake_settings(), fake_responses=["not json", {"ok": True}])

    result = client.complete_json([{"role": "user", "content": "Return JSON."}])

    assert result == {"ok": True}
    assert client.call_count == 2


def test_invalid_json_fails_after_one_retry() -> None:
    client = LLMClient(fake_settings(), fake_responses=["not json", "still not json"])

    with pytest.raises(LLMResponseError, match="not valid JSON"):
        client.complete_json([{"role": "user", "content": "Return JSON."}])

    assert client.call_count == 2


def test_temporary_network_failure_is_retried_once() -> None:
    def transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        if not hasattr(transport, "already_failed"):
            transport.already_failed = True  # type: ignore[attr-defined]
            raise _RetryableRequestError("temporary failure")
        return response('{"ok": true}')

    settings = Settings(api_key="test-key-not-real", model="example-model")
    client = build_llm_client(settings, transport=transport)

    assert client.complete_json([{"role": "user", "content": "Return JSON."}]) == {"ok": True}
    assert client.call_count == 2


def test_timeout_twice_returns_a_clear_error() -> None:
    def transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
        raise TimeoutError("timed out")

    settings = Settings(api_key="test-key-not-real", model="example-model")
    client = build_llm_client(settings, transport=transport)

    with pytest.raises(LLMRequestError, match="failed after 2 attempt"):
        client.complete_json([{"role": "user", "content": "Return JSON."}])

    assert client.call_count == 2


def test_call_limit_is_enforced_before_a_request() -> None:
    client = LLMClient(fake_settings(max_llm_calls=1), fake_responses=["not json", {"ok": True}])

    with pytest.raises(LLMCallLimitError, match="1-call limit"):
        client.complete_json([{"role": "user", "content": "Return JSON."}])

    assert client.call_count == 1


def test_fake_mode_returns_deterministic_json_without_network() -> None:
    client = LLMClient(fake_settings())

    first = client.complete_json([{"role": "user", "content": "Anything."}])
    second = client.complete_json([{"role": "user", "content": "Anything else."}])

    assert first == {"mock": "ok"}
    assert second == {"mock": "ok"}
    assert client.call_count == 2


def test_messages_are_serializable_request_data() -> None:
    messages = [{"role": "system", "content": "Return JSON."}]
    json.dumps(messages)

