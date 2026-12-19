"""Factory functions for constructing pydantic-ai translation agents."""

from __future__ import annotations

import os
from typing import Any

from pydantic_ai import Agent
from pydantic_ai.exceptions import ContentFilterError
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.settings import ModelSettings

from src.config.settings import LMConfig
from src.translation.models import TranslationOutput
from src.translation.validators import TranslationValidationContext, attach_output_validator

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")  # 실행마다 찍히는 pydantic-ai 안내 배너를 끈다


def build_pydantic_ai_model(lm_config: LMConfig) -> Any:
    """LMConfig로 pydantic-ai 모델을 만든다. `fallback_model_id`가 있으면 거절(안전 분류기)일 때만 그 모델로 넘어가는
    `FallbackModel`이다(2026-12-05: Sonnet 5.5·5가 단어를 거꾸로 쓴 카드 플레이버를 'bio'로 거절했다)."""
    primary = _single_model(lm_config.model_id, lm_config.api_key, lm_config.base_url)
    if not lm_config.fallback_model_id:
        return primary
    fallback = _single_model(lm_config.fallback_model_id, lm_config.fallback_api_key, None)
    return FallbackModel(primary, fallback, fallback_on=(ContentFilterError,))


def _single_model(model_id: str | None, api_key: str | None, base_url: str | None) -> Any:
    """모델 이름(접두어로 공급자 판별)과 키로 pydantic-ai 모델 하나를 만든다."""
    model_id = (model_id or "").strip()
    if not model_id:
        raise ValueError("LMConfig.model_id is required to construct a pydantic-ai model")

    api_key = api_key or "no-key"

    if model_id.startswith(("openrouter/", "openrouter:")):
        # pydantic-ai의 OpenRouter 모델: thinking을 OpenRouter reasoning으로 옮긴다. 공급자 제한은 extra_body.provider
        clean_name = model_id.removeprefix("openrouter/").removeprefix("openrouter:")
        return OpenRouterModel(clean_name, provider=OpenRouterProvider(api_key=api_key))

    if base_url:
        clean_name = model_id
        for prefix in ("openrouter/", "openai/"):
            if clean_name.startswith(prefix):
                clean_name = clean_name[len(prefix) :]
                break
        provider = OpenAIProvider(base_url=base_url, api_key=api_key)
        return OpenAIChatModel(clean_name, provider=provider)

    if model_id.startswith(("anthropic/", "anthropic:", "claude-")):
        clean_name = model_id.removeprefix("anthropic/").removeprefix("anthropic:")
        return AnthropicModel(clean_name, provider=AnthropicProvider(api_key=api_key))

    if model_id.startswith(("gemini/", "gemini-", "google-gla:")):
        clean_name = model_id
        for prefix in ("gemini/", "google-gla:"):
            if clean_name.startswith(prefix):
                clean_name = clean_name[len(prefix) :]
                break
        provider = GoogleProvider(api_key=api_key)
        return GoogleModel(clean_name, provider=provider)

    clean_name = model_id.removeprefix("openai/")
    provider = OpenAIProvider(api_key=api_key)
    return OpenAIChatModel(clean_name, provider=provider)


def build_model_settings(lm_config: LMConfig) -> ModelSettings:
    """Build pydantic-ai ModelSettings from LMConfig."""
    settings = ModelSettings(max_tokens=lm_config.max_tokens)
    if lm_config.temperature is not None:
        settings["temperature"] = lm_config.temperature
    if lm_config.reasoning_effort:
        effort = lm_config.reasoning_effort.lower()
        settings["thinking"] = False if effort in ("disable", "none", "off") else effort
    if lm_config.extra_body:
        settings["extra_body"] = lm_config.extra_body
    if lm_config.extra_headers:
        settings["extra_headers"] = lm_config.extra_headers
    return settings


def create_translation_agent(
    lm_config: LMConfig | None = None,
    *,
    model: Any | None = None,
    retries: int = 2,
    output_type: type = TranslationOutput,
) -> Agent[TranslationValidationContext | None, TranslationOutput]:
    """Create the primary translation Agent with structured output and structural validator.

    `output_type=SegmentedTranslationOutput`: 블록 태그로 나눈 원문용(조각 목록). 검증기가 붙은 에이전트는 실행마다
    출력 형식을 바꿀 수 없어서 따로 만든다.
    """
    resolved_model = model or (build_pydantic_ai_model(lm_config) if lm_config else None)
    if resolved_model is None:
        raise ValueError("Either lm_config or model must be provided to create_translation_agent")

    model_settings = build_model_settings(lm_config) if lm_config else None
    agent: Agent[TranslationValidationContext | None, TranslationOutput] = Agent(
        resolved_model,
        output_type=output_type,
        deps_type=TranslationValidationContext | None,  # type: ignore[arg-type]
        model_settings=model_settings,
        retries=retries,
    )
    attach_output_validator(agent)
    return agent
