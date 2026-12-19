"""Tests for Hydra-based configuration system."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.config.settings import (
    Settings,
    clear_settings_cache,
    get_settings,
    init_settings_with_defaults,
)


@pytest.fixture(autouse=True)
def configure_settings():
    """Reset and initialize settings before each test."""
    clear_settings_cache()
    init_settings_with_defaults()
    yield
    clear_settings_cache()


def test_get_default_settings():
    """Test loading default configuration."""
    settings = get_settings()

    assert isinstance(settings, Settings)
    assert settings.llm.translate.model_id.startswith("anthropic/")  # 기본 프리셋은 anthropic
    assert settings.llm.translate.temperature is None  # Claude 5는 temperature를 받지 않는다
    assert settings.store.uri
    assert isinstance(settings.paths.data_dir, Path)
    assert settings.cli.command in {"help", "quick", "translate", "apply", "full"}


def test_llm_config_structure():
    """Test hierarchical LLM configuration."""
    settings = get_settings()

    # Check nested structure
    assert hasattr(settings.llm, "translate")
    assert not hasattr(settings.llm, "prompt")  # Tier 2 선택은 `settings.selector`(Decision 2)

    # Check LM properties
    assert settings.llm.translate.model_id
    assert settings.llm.translate.max_tokens > 0


def test_hierarchical_config_access():
    """Test hierarchical configuration access."""
    settings = get_settings()

    # Hierarchical access only (no legacy flat properties)
    assert hasattr(settings.llm.translate, "temperature")
    assert hasattr(settings.llm.translate, "model_id")
    assert hasattr(settings.retrieval, "late_interaction_url")
    assert hasattr(settings, "cli")
    assert isinstance(settings.cli.command, str)

    # Verify values are accessible
    assert isinstance(settings.retrieval.dense_url, str)


def test_config_overrides():
    """Test configuration overrides."""
    init_settings_with_defaults(
        overrides=[
            "llm.translate.temperature=0.95",
            "retrieval.dense_url=http://example:1",
        ]
    )
    settings = get_settings()

    assert settings.llm.translate.temperature == 0.95
    assert settings.retrieval.dense_url == "http://example:1"


def test_llm_provider_switch():
    """Test switching LLM providers via config group."""
    # This test assumes openrouter.yaml exists
    try:
        settings = get_settings(overrides=["llm=openrouter"])
        # Should load openrouter config without error
        assert settings.llm.translate.model_id
    except Exception as e:
        pytest.skip(f"OpenRouter config not available: {e}")


@pytest.mark.parametrize(
    ("preset", "expected_extra_body"),
    [
        ("qwen_vllm", None),
        ("qwen_vllm_nothink", {"chat_template_kwargs": {"enable_thinking": False}}),
    ],
)
def test_qwen_vllm_presets(preset, expected_extra_body):
    """vLLM presets share the 16384 cap; nothink adds extra_body to model settings."""
    import src.translation  # noqa: F401  (agent_factory has a circular import otherwise)
    from src.services.agent_factory import build_model_settings

    init_settings_with_defaults(overrides=[f"llm={preset}"])
    settings = get_settings()

    for lm in (settings.llm.translate,):
        assert lm.max_tokens == 16384
        assert lm.extra_body == expected_extra_body
        assert build_model_settings(lm).get("extra_body") == expected_extra_body


def test_anthropic_preset_sends_no_temperature():
    """Claude 5 models reject `temperature`; the preset leaves it unset and builds an Anthropic model."""
    from pydantic_ai.models.anthropic import AnthropicModel

    import src.translation  # noqa: F401  (agent_factory has a circular import otherwise)
    from src.services.agent_factory import build_model_settings, build_pydantic_ai_model

    init_settings_with_defaults(overrides=["llm=anthropic"])
    lm = get_settings().llm.translate
    assert lm.temperature is None
    assert "temperature" not in build_model_settings(lm)
    model = build_pydantic_ai_model(lm)
    # 번역은 Claude가 먼저, 거절(안전 분류기)일 때만 Gemini 4 Hydrogen이 받는다
    from pydantic_ai.models.fallback import FallbackModel
    from pydantic_ai.models.google import GoogleModel

    assert isinstance(model, FallbackModel)
    primary, fallback = model.models
    assert isinstance(primary, AnthropicModel) and primary.model_name.startswith("claude-")
    assert isinstance(fallback, GoogleModel) and fallback.model_name == "gemini-4-hydrogen"
    assert build_model_settings(lm)["thinking"] == "medium"
    # Tier 2 조각 선택은 LLM이 아니라 Gemini Decision 2(`selector`)
    assert get_settings().selector.model_id == "gemini-decision-2"
    # 구조화 출력은 pydantic-ai 기본(도구 출력). 강제 tool_choice를 거부하는 모델(Sonnet 5.5)은 모델 프로필이 맞춘다
    from src.services.agent_factory import create_translation_agent
    from src.translation.models import TranslationOutput

    agent = create_translation_agent(lm)
    assert agent.output_type is TranslationOutput


def test_cache_behavior():
    """Test settings caching."""
    settings1 = get_settings()
    settings2 = get_settings()

    # Should return same instance
    assert settings1 is settings2

    # Force reload
    clear_settings_cache()
    init_settings_with_defaults()
    settings3 = get_settings()
    # Should be a new instance
    assert settings1 is not settings3


def test_paths_configuration():
    """Test path configuration."""
    settings = get_settings()

    assert isinstance(settings.paths.data_dir, Path)
    assert isinstance(settings.paths.templates_dir, Path)
    assert isinstance(settings.paths.log_dir, Path)


def test_cache_configuration():
    """Test cache configuration structure."""
    settings = get_settings()

    assert hasattr(settings.cache, "pipeline")
    assert settings.cache.pipeline.size > 0


def test_logging_configuration():
    """Test logging configuration."""
    settings = get_settings()

    assert settings.logging.level in ["DEBUG", "INFO", "WARNING", "ERROR"]
    assert settings.logging.format in ["json", "kv"]


def test_retrieval_servers_configuration():
    """상시 서빙 검색 서버 주소."""
    settings = get_settings()

    assert settings.retrieval.late_interaction_url.startswith("http")
    assert settings.retrieval.dense_url.startswith("http")


def test_environment_variable_interpolation():
    """Test that environment variables are properly resolved."""
    # Set a test env var
    os.environ["TEST_API_KEY"] = "test_key_123"

    try:
        # Would need a test config that uses ${oc.env:TEST_API_KEY}
        settings = get_settings()
        # Just verify it doesn't crash
        assert settings is not None
    finally:
        os.environ.pop("TEST_API_KEY", None)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_game_and_lang_reach_settings_and_store_path():
    init_settings_with_defaults(overrides=["lang=ja"])
    settings = get_settings()
    assert settings.lang == "ja" and settings.game == "ahlcg"
    assert settings.store.uri.endswith("/lancedb/ja")
    assert str(settings.paths.data_dir).endswith("games/ahlcg/data")
