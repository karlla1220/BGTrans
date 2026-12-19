"""Hydra-based configuration management for BGTrans.

This module provides a Hydra-integrated Settings class that:
1. Loads hierarchical YAML configurations
2. Supports variable interpolation and cross-references
3. Maintains backward compatibility with pydantic BaseSettings
4. Allows environment variable overrides

Usage:
    # Load default configuration
    settings = get_settings()

    # Load with specific overrides
    settings = get_settings(overrides=["llm=openrouter", "llm.translate.temperature=0.3"])

    # Access nested config
    print(settings.llm.translate.temperature)
    print(settings.store.uri)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class LMConfig(BaseModel):
    """Language model configuration."""

    model_id: str
    api_key: str | None = None
    base_url: str | None = None
    temperature: float | None = 0.6  # None: 보내지 않는다(Claude 5 계열은 거부)
    max_tokens: int = 8192
    # 추론(thinking) 정도: disable/low/medium/high/xhigh/max. pydantic-ai의 공통 `thinking` 설정으로 보낸다
    # (Anthropic은 output_config.effort, Google은 thinkingConfig로 옮겨진다). None이면 모델 기본값
    reasoning_effort: str | None = None
    # 거절(안전 분류기, finish_reason content_filter)일 때만 이어 받는 모델. 같은 설정으로 부른다
    fallback_model_id: str | None = None
    fallback_api_key: str | None = None
    # Extra JSON body for OpenAI-compatible servers, e.g. vLLM
    # {"chat_template_kwargs": {"enable_thinking": False}} to disable Qwen thinking
    extra_body: dict | None = None
    # 추가 HTTP 헤더(예: Anthropic 베타 기능 `anthropic-beta`)
    extra_headers: dict[str, str] | None = None


class LLMConfig(BaseModel):
    """All LM configurations."""

    translate: LMConfig


class SelectorConfig(BaseModel):
    """Tier 2 조각 선택기: Gemini Decisions API (`src.translation.prompt.selector`)."""

    model_id: str
    api_key: str
    price_per_mtok_input: float  # 입력 100만 토큰당 USD. 출력은 무료
    timeout_seconds: float = 60.0


class RetrievalServersConfig(BaseModel):
    """상시 서빙 검색 서버 주소 (`src.retrieval.serving`)."""

    late_interaction_url: str
    dense_url: str


class StoreConfig(BaseModel):
    """공용 LanceDB 설정 (`src.store.open_store`)."""

    uri: str


class PathsConfig(BaseModel):
    """Path configuration."""

    data_dir: Path = Field(default_factory=lambda: Path("games/ahlcg/data"))
    generated_dir: Path  # $DATA/generated (config/paths/default.yaml)
    templates_dir: Path = Field(default_factory=lambda: Path("markdown_and_prompt"))
    log_dir: Path = Field(default_factory=lambda: Path("logs"))
    # 공식 목록에 없는 특성 파일(data_dir 기준). 팬메이드 프로젝트를 번역할 때만 준다
    extra_traits: list[str] = Field(default_factory=list)


class PipelineCacheConfig(BaseModel):
    """Pipeline cache configuration."""

    size: int = 1024
    ttl_seconds: int = 0


class CacheConfig(BaseModel):
    """Cache configuration."""

    pipeline: PipelineCacheConfig = Field(default_factory=PipelineCacheConfig)


class LoggingConfig(BaseModel):
    """Logging configuration."""

    level: str = "INFO"
    format: str = "json"


class CLIConfig(BaseModel):
    """CLI command configuration."""

    command: str = "help"
    input: str | None = None
    reference: str | None = None

    class Config:
        extra = "allow"


class Settings(BaseModel):
    """Main settings class integrating Hydra configuration.

    Hierarchical configuration only. Legacy flat compatibility properties
    have been removed — access nested values via the structured attributes
    (e.g. settings.llm.translate.temperature, settings.store.uri).
    """

    game: str = "ahlcg"  # 게임 팩 id (games/<game>/)
    lang: str = "ko"  # 대상 언어

    # Hierarchical configs
    llm: LLMConfig
    selector: SelectorConfig
    store: StoreConfig
    retrieval: RetrievalServersConfig
    paths: PathsConfig
    cache: CacheConfig
    logging: LoggingConfig
    cli: CLIConfig


def _load_hydra_config(
    config_name: str = "config",
    config_path: str | None = None,
    overrides: list[str] | None = None,
) -> DictConfig:
    """Load Hydra configuration.

    Args:
        config_name: Name of the config file (without .yaml)
        config_path: Absolute path to config directory
        overrides: List of config overrides (e.g., ["llm=openrouter"])

    Returns:
        DictConfig: Loaded configuration
    """
    # Clear any existing Hydra instance
    GlobalHydra.instance().clear()

    # Determine config path
    if config_path is None:
        config_path = str(PROJECT_ROOT / "config")

    # Initialize Hydra
    with initialize_config_dir(
        config_dir=config_path,
        version_base=None,
    ):
        cfg = compose(
            config_name=config_name,
            overrides=overrides or [],
        )

    return cfg


def _omega_to_dict(cfg: DictConfig) -> dict[str, Any]:
    """Convert OmegaConf DictConfig to plain dict, resolving interpolations."""
    return OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)


def _build_settings_from_hydra(cfg: DictConfig) -> Settings:
    """Build Settings instance from Hydra config."""
    cfg_dict = _omega_to_dict(cfg)

    data = {
        "llm": cfg_dict["llm"],
        "selector": cfg_dict["selector"],
        "store": cfg_dict["store"],
        "retrieval": cfg_dict["retrieval"],
        "paths": cfg_dict["paths"],
        "cache": cfg_dict["cache"],
        "logging": cfg_dict["logging"],
        "cli": cfg_dict.get("cli", {}),
        "game": cfg_dict["game"],
        "lang": cfg_dict["lang"],
    }

    if hasattr(Settings, "model_validate"):
        return Settings.model_validate(data)

    return Settings(**data)


# Global cache - initialized once by main.py @hydra.main
_CACHED_SETTINGS: Settings | None = None


def init_settings_from_hydra(cfg: DictConfig) -> Settings:
    """Initialize global settings from Hydra config (called by main.py).

    This should be called once at application startup from @hydra.main.
    After initialization, all modules can use get_settings() without arguments.

    Args:
        cfg: Hydra DictConfig from @hydra.main decorator

    Returns:
        Settings: Configured settings instance
    """
    global _CACHED_SETTINGS
    _CACHED_SETTINGS = _build_settings_from_hydra(cfg)
    return _CACHED_SETTINGS


def init_settings_with_defaults(overrides: list[str] | None = None) -> Settings:
    """Initialize settings with default configuration for standalone scripts/notebooks.

    This is a convenience function for scripts and notebooks that need settings
    without @hydra.main. For the main application, use init_settings_from_hydra().

    Args:
        overrides: Optional list of config overrides (e.g., ["llm=openrouter"])

    Returns:
        Settings: Configured settings instance

    Examples:
        >>> # In a standalone script or notebook
        >>> settings = init_settings_with_defaults()
        >>> print(settings.llm.translate.temperature)

        >>> # With overrides
        >>> settings = init_settings_with_defaults(overrides=["llm=gemini"])
    """
    cfg = _load_hydra_config(overrides=overrides)
    return init_settings_from_hydra(cfg)


def get_settings() -> Settings:
    """Get the globally initialized settings instance.

    Must be called after init_settings_from_hydra() in main.py.
    No argument drilling needed - all modules access the same instance.

    Returns:
        Settings: The global settings instance

    Raises:
        RuntimeError: If called before init_settings_from_hydra()

    Examples:
        >>> # In main.py with @hydra.main
        >>> @hydra.main(version_base=None, config_path="../config", config_name="config")
        >>> def main(cfg: DictConfig):
        ...     settings = init_settings_from_hydra(cfg)
        ...     # Now all modules can use get_settings()

        >>> # In any other module
        >>> settings = get_settings()
        >>> print(settings.llm.translate.temperature)
    """
    if _CACHED_SETTINGS is None:
        raise RuntimeError(
            "Settings not initialized. Call init_settings_from_hydra() or init_settings_with_defaults() "
            "in main.py @hydra.main before using get_settings()."
        )
    return _CACHED_SETTINGS


def clear_settings_cache() -> None:
    """Clear cached settings (useful for testing)."""
    global _CACHED_SETTINGS
    _CACHED_SETTINGS = None
