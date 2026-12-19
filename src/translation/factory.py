"""Factory entrypoint for constructing the translation pipeline."""

from __future__ import annotations

from typing import Any

import httpx

from src.config.settings import Settings
from src.retrieval.retrieve import Retriever, RetrieveSettings, open_retriever
from src.retrieval.serving import serving_vectors
from src.services.agent_factory import (
    build_model_settings,
    build_pydantic_ai_model,
    create_translation_agent,
)
from src.translation.models import SegmentedTranslationOutput
from src.translation.pipeline import TranslationPipeline
from src.translation.preprocess import load_preprocess_config
from src.translation.prompt.builder import PromptBuilder
from src.translation.prompt.selector import DecisionClient, PromptSelector

__all__ = [
    "build_model_settings",
    "build_prompt_selector",
    "build_pydantic_ai_model",
    "build_retriever",
    "build_translation_pipeline",
    "create_translation_agent",
]


def build_retriever(
    settings: Settings, retrieve_settings: RetrieveSettings | None = None
) -> Retriever:
    """공용 LanceDB와 상시 서빙 검색 서버(`settings.retrieval`)로 `Retriever`를 만든다."""
    servers = settings.retrieval
    return open_retriever(
        retrieve_settings or RetrieveSettings(target_lang=settings.lang),
        store_uri=settings.store.uri,
        vectors=serving_vectors(httpx.Client(), servers.late_interaction_url, servers.dense_url),
    )


def build_prompt_selector(settings: Settings, prompt_builder: PromptBuilder) -> PromptSelector:
    """Tier 2 조각 선택기(Gemini Decision 2, `settings.selector`)."""
    cfg = settings.selector
    client = DecisionClient(
        httpx.Client(timeout=cfg.timeout_seconds),
        model_id=cfg.model_id,
        api_key=cfg.api_key,
        price_per_mtok_input=cfg.price_per_mtok_input,
    )
    return PromptSelector(registry=prompt_builder.registry, client=client)


def build_translation_pipeline(
    settings: Settings,
    *,
    translation_agent: Any | None = None,
    segmented_agent: Any | None = None,
    prompt_selector: PromptSelector | None = None,
    retriever: Any | None = None,
    game_id: str | None = None,
) -> TranslationPipeline:
    """Assemble a ready-to-run ``TranslationPipeline`` from global settings."""
    prompt_builder = PromptBuilder(
        templates_dir=settings.paths.templates_dir,
        game_id=game_id or settings.game,
    )
    preprocess_config = load_preprocess_config(
        settings.paths.data_dir,
        settings.paths.generated_dir,
        extra_traits_files=settings.paths.extra_traits,
        proper_noun_scope=prompt_builder.registry.profile.term_scope.get("proper_noun", ()),
    )

    resolved_translation_agent = translation_agent or create_translation_agent(
        settings.llm.translate
    )
    return TranslationPipeline(
        preprocess_config=preprocess_config,
        settings=settings,
        prompt_builder=prompt_builder,
        prompt_selector=prompt_selector or build_prompt_selector(settings, prompt_builder),
        translation_agent=resolved_translation_agent,
        segmented_agent=segmented_agent
        or create_translation_agent(settings.llm.translate, output_type=SegmentedTranslationOutput),
        retriever=retriever or build_retriever(settings),
    )


def with_own_agents(pipeline: TranslationPipeline, settings: Settings) -> TranslationPipeline:
    """같은 검색기·전처리 사전·프롬프트 템플릿·조각 선택기를 쓰고 번역 에이전트만 새로 만든 파이프라인(동시 실행 스레드용).
    조각 선택기는 상태 없는 HTTP 호출이라 스레드끼리 나눠 쓴다."""
    return TranslationPipeline(
        preprocess_config=pipeline.preprocess_config,
        settings=settings,
        prompt_builder=pipeline.prompt_builder,
        prompt_selector=pipeline.prompt_selector,
        translation_agent=create_translation_agent(settings.llm.translate),
        segmented_agent=create_translation_agent(
            settings.llm.translate, output_type=SegmentedTranslationOutput
        ),
        retriever=pipeline.retriever,
    )
