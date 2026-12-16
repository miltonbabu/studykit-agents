"""Small OpenAI-compatible JSON client with bounded retry and call accounting."""

from __future__ import annotations

import json
import re
import socket
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

from src.config import Settings

Message = dict[str, str]
Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]
Validator = Callable[[dict[str, Any]], Any]
FakeResponse = str | dict[str, Any] | Exception | Callable[[Sequence[Message]], Any]


class LLMError(RuntimeError):
    """Base class for readable LLM failures."""


class LLMCallLimitError(LLMError):
    """Raised before a request would exceed the configured call budget."""


class LLMRequestError(LLMError):
    """Raised when the provider cannot return a usable response."""


class LLMResponseError(LLMError):
    """Raised when the provider response is missing or is not a JSON object."""


class _RetryableRequestError(LLMError):
    """Internal marker for temporary network or provider failures."""


def _urllib_transport(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_seconds: float,
) -> dict[str, Any]:
    """Send one HTTP request using only the Python standard library."""

    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        if exc.code in {408, 409, 429} or exc.code >= 500:
            raise _RetryableRequestError(f"The LLM provider returned HTTP {exc.code}.") from exc
        raise LLMRequestError(f"The LLM provider rejected the request with HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        raise _RetryableRequestError("The LLM request timed out or could not connect.") from exc

    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMResponseError("The LLM provider returned a non-JSON HTTP response.") from exc
    if not isinstance(decoded, dict):
        raise LLMResponseError("The LLM provider returned an unexpected response shape.")
    return decoded


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object, accepting an optional Markdown code fence."""

    cleaned = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMResponseError("The LLM response was not valid JSON. Please retry or check the model.") from exc
    if not isinstance(parsed, dict):
        raise LLMResponseError("The LLM response must be a JSON object with named fields.")
    return parsed


class LLMClient:
    """Call one OpenAI-compatible endpoint and return a validated JSON object."""

    def __init__(
        self,
        settings: Settings,
        *,
        transport: Transport | None = None,
        fake_responses: Sequence[FakeResponse] | None = None,
    ) -> None:
        self._settings = settings
        self._transport = transport or _urllib_transport
        self._fake_responses = list(fake_responses) if fake_responses is not None else None
        self.call_count = 0
        self._usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.usage_calls = 0

    @property
    def usage(self) -> dict[str, int]:
        """Totals reported by the provider; empty counters mean usage was not returned."""

        return dict(self._usage)

    def _record_usage(self, response: dict[str, Any]) -> None:
        raw = response.get("usage")
        if not isinstance(raw, dict):
            return
        values: dict[str, int] = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = raw.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                return
            values[key] = value
        for key, value in values.items():
            self._usage[key] += value
        self.usage_calls += 1

    @property
    def endpoint(self) -> str:
        base = self._settings.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def complete_json(
        self,
        messages: Sequence[Message],
        *,
        max_attempts: int = 2,
        validator: Validator | None = None,
    ) -> Any:
        """Return parsed JSON; invalid JSON or invalid structure is retried at most once."""

        if max_attempts not in {1, 2}:
            raise ValueError("max_attempts must be 1 or 2.")
        if not messages:
            raise ValueError("messages cannot be empty.")

        last_error: Exception | None = None
        for attempt in range(max_attempts):
            self._reserve_call()
            try:
                response = self._receive_response(messages)
                self._record_usage(response)
                content = self._extract_content(response)
                parsed = parse_json_object(content)
                return validator(parsed) if validator is not None else parsed
            except (LLMResponseError, _RetryableRequestError, TimeoutError, socket.timeout) as exc:
                last_error = exc
                if attempt + 1 == max_attempts:
                    break

        if isinstance(last_error, LLMResponseError):
            raise last_error
        raise LLMRequestError(
            f"The LLM request failed after {max_attempts} attempt(s). Check the connection and provider, then retry."
        ) from last_error

    def _reserve_call(self) -> None:
        if self.call_count >= self._settings.max_llm_calls:
            raise LLMCallLimitError(
                f"The {self._settings.max_llm_calls}-call limit for this run was reached."
            )
        self.call_count += 1

    def _receive_response(self, messages: Sequence[Message]) -> dict[str, Any]:
        if not self._settings.fake_mode:
            headers = {
                "Authorization": f"Bearer {self._settings.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self._settings.model,
                "messages": list(messages),
                "temperature": self._settings.temperature,
            }
            return self._transport(self.endpoint, headers, payload, self._settings.timeout_seconds)

        if self._fake_responses is None:
            return {"choices": [{"message": {"content": json.dumps({"mock": "ok"})}}]}
        if not self._fake_responses:
            raise LLMResponseError("No scripted fake response remains for this call.")

        item = self._fake_responses.pop(0)
        if callable(item):
            item = item(messages)
        if isinstance(item, Exception):
            raise item
        content = item if isinstance(item, str) else json.dumps(item)
        return {"choices": [{"message": {"content": content}}]}

    @staticmethod
    def _extract_content(response: dict[str, Any]) -> str:
        try:
            content = response["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMResponseError("The LLM provider response did not contain assistant content.") from exc
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("The LLM returned an empty response.")
        return content


def build_llm_client(
    settings: Settings,
    *,
    transport: Transport | None = None,
    fake_responses: Sequence[FakeResponse] | None = None,
) -> LLMClient:
    """Create the one client used by a workflow run."""

    return LLMClient(settings, transport=transport, fake_responses=fake_responses)

