"""Application settings loaded from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from pathlib import Path


class ConfigError(ValueError):
    """Raised when required configuration is missing or invalid."""


MAX_DEMO_RUNS = 3


def load_dotenv(
    path: Path, env: MutableMapping[str, str] | None = None, *, override: bool = False
) -> bool:
    """Load simple KEY=VALUE pairs from a local file.

    Existing environment values are kept unless override is true. This intentionally
    supports only the simple syntax used by this project's .env file.
    """

    target = os.environ if env is None else env
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return False

    loaded = False
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key.isidentifier():
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if override or key not in target:
            target[key] = value
            loaded = True
    return loaded


def _read_bool(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{name} must be true or false.")


def _read_float(value: str, name: str, *, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number.") from exc
    if not minimum <= number <= maximum:
        raise ConfigError(f"{name} must be between {minimum} and {maximum}.")
    return number


def _read_int(value: str, name: str, *, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a whole number.") from exc
    if not minimum <= number <= maximum:
        raise ConfigError(f"{name} must be between {minimum} and {maximum}.")
    return number


@dataclass(frozen=True, slots=True)
class Settings:
    """Runtime configuration. The API key is excluded from object representations."""

    base_url: str = "https://api.openai.com/v1"
    api_key: str = field(default="", repr=False)
    model: str = ""
    timeout_seconds: float = 45.0
    temperature: float = 0.2
    fake_mode: bool = False
    demo_mode: bool = False
    max_llm_calls: int = 10
    rate_limit_user_actions: int = 5
    rate_limit_ip_actions: int = 20
    rate_limit_window_seconds: int = 600

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ConfigError("LLM_BASE_URL cannot be empty.")
        if not self.model.strip():
            raise ConfigError("LLM_MODEL cannot be empty.")
        if not 0 < self.timeout_seconds <= 300:
            raise ConfigError("LLM_TIMEOUT_SECONDS must be between 0 and 300.")
        if not 0 <= self.temperature <= 2:
            raise ConfigError("LLM_TEMPERATURE must be between 0 and 2.")
        if self.max_llm_calls < 1:
            raise ConfigError("max_llm_calls must be at least 1.")
        if self.rate_limit_user_actions < 1:
            raise ConfigError("RATE_LIMIT_USER_ACTIONS must be at least 1.")
        if self.rate_limit_ip_actions < 1:
            raise ConfigError("RATE_LIMIT_IP_ACTIONS must be at least 1.")
        if self.rate_limit_window_seconds < 1:
            raise ConfigError("RATE_LIMIT_WINDOW_SECONDS must be at least 1.")
        if not self.fake_mode and not self.api_key.strip():
            raise ConfigError("LLM_API_KEY is required when fake mode is off.")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        """Read settings from environment variables without exposing their values."""

        source = os.environ if env is None else env
        fake_mode = _read_bool(source.get("LLM_FAKE_MODE", "false"), "LLM_FAKE_MODE")
        demo_mode = _read_bool(source.get("DEMO_MODE", "false"), "DEMO_MODE")
        model = source.get("LLM_MODEL", "").strip()
        if fake_mode and not model:
            model = "fake-model"

        return cls(
            base_url=source.get("LLM_BASE_URL", "https://api.openai.com/v1").strip(),
            api_key=source.get("LLM_API_KEY", "").strip(),
            model=model,
            timeout_seconds=_read_float(
                source.get("LLM_TIMEOUT_SECONDS", "45"),
                "LLM_TIMEOUT_SECONDS",
                minimum=0.1,
                maximum=300,
            ),
            temperature=_read_float(
                source.get("LLM_TEMPERATURE", "0.2"),
                "LLM_TEMPERATURE",
                minimum=0,
                maximum=2,
            ),
            fake_mode=fake_mode,
            demo_mode=demo_mode,
            rate_limit_user_actions=_read_int(
                source.get("RATE_LIMIT_USER_ACTIONS", "5"),
                "RATE_LIMIT_USER_ACTIONS",
                minimum=1,
                maximum=1_000,
            ),
            rate_limit_ip_actions=_read_int(
                source.get("RATE_LIMIT_IP_ACTIONS", "20"),
                "RATE_LIMIT_IP_ACTIONS",
                minimum=1,
                maximum=10_000,
            ),
            rate_limit_window_seconds=_read_int(
                source.get("RATE_LIMIT_WINDOW_SECONDS", "600"),
                "RATE_LIMIT_WINDOW_SECONDS",
                minimum=1,
                maximum=86_400,
            ),
        )

