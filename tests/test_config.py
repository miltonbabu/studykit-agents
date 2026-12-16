from __future__ import annotations

import pytest

from src.config import ConfigError, Settings, load_dotenv


def test_fake_mode_does_not_require_a_key() -> None:
    settings = Settings.from_env({"LLM_FAKE_MODE": "true"})

    assert settings.fake_mode is True
    assert settings.model == "fake-model"
    assert settings.max_llm_calls == 10


def test_real_mode_reads_environment() -> None:
    settings = Settings.from_env(
        {
            "LLM_BASE_URL": "https://example.test/v1/",
            "LLM_API_KEY": "test-key-not-real",
            "LLM_MODEL": "example-model",
            "LLM_TIMEOUT_SECONDS": "30",
            "LLM_TEMPERATURE": "0",
        }
    )

    assert settings.base_url == "https://example.test/v1/"
    assert settings.model == "example-model"
    assert settings.timeout_seconds == 30
    assert settings.temperature == 0
    assert "test-key-not-real" not in repr(settings)


def test_real_mode_requires_a_key() -> None:
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        Settings.from_env({"LLM_MODEL": "example-model"})


@pytest.mark.parametrize("value", ["sometimes", "", "2"])
def test_invalid_boolean_is_rejected(value: str) -> None:
    with pytest.raises(ConfigError, match="LLM_FAKE_MODE"):
        Settings.from_env({"LLM_MODEL": "example-model", "LLM_API_KEY": "x", "LLM_FAKE_MODE": value})


def test_temperature_outside_supported_range_is_rejected() -> None:
    with pytest.raises(ConfigError, match="LLM_TEMPERATURE"):
        Settings.from_env(
            {"LLM_FAKE_MODE": "true", "LLM_TEMPERATURE": "3"}
        )



def test_dotenv_loads_without_overriding_existing_environment(tmp_path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "LLM_BASE_URL=https://api.deepseek.com\n"
        "LLM_API_KEY=test-key-not-real\n"
        "LLM_MODEL=deepseek-chat\n",
        encoding="utf-8",
    )
    env = {"LLM_MODEL": "override-model"}

    assert load_dotenv(dotenv, env) is True
    assert env["LLM_BASE_URL"] == "https://api.deepseek.com"
    assert env["LLM_MODEL"] == "override-model"
    assert env["LLM_API_KEY"] == "test-key-not-real"


def test_settings_can_be_read_from_a_dotenv_file(tmp_path) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text(
        "LLM_BASE_URL=https://api.deepseek.com\n"
        "LLM_API_KEY=test-key-not-real\n"
        "LLM_MODEL=deepseek-chat\n"
        "LLM_FAKE_MODE=false\n",
        encoding="utf-8",
    )
    env = {}

    load_dotenv(dotenv, env)
    settings = Settings.from_env(env)

    assert settings.base_url == "https://api.deepseek.com"
    assert settings.model == "deepseek-chat"
    assert settings.fake_mode is False


def test_demo_mode_reads_flag_and_defaults_off() -> None:
    assert Settings.from_env({"LLM_FAKE_MODE": "true"}).demo_mode is False
    assert Settings.from_env({"LLM_FAKE_MODE": "true", "DEMO_MODE": "true"}).demo_mode is True


def test_invalid_demo_mode_is_rejected() -> None:
    with pytest.raises(ConfigError, match="DEMO_MODE"):
        Settings.from_env({"LLM_FAKE_MODE": "true", "DEMO_MODE": "sometimes"})


def test_rate_limit_settings_are_read_from_environment() -> None:
    settings = Settings.from_env(
        {
            "LLM_FAKE_MODE": "true",
            "RATE_LIMIT_USER_ACTIONS": "7",
            "RATE_LIMIT_IP_ACTIONS": "40",
            "RATE_LIMIT_WINDOW_SECONDS": "900",
        }
    )

    assert settings.rate_limit_user_actions == 7
    assert settings.rate_limit_ip_actions == 40
    assert settings.rate_limit_window_seconds == 900


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("RATE_LIMIT_USER_ACTIONS", "0"),
        ("RATE_LIMIT_IP_ACTIONS", "many"),
        ("RATE_LIMIT_WINDOW_SECONDS", "86401"),
    ],
)
def test_invalid_rate_limit_settings_are_rejected(name: str, value: str) -> None:
    with pytest.raises(ConfigError, match=name):
        Settings.from_env({"LLM_FAKE_MODE": "true", name: value})
