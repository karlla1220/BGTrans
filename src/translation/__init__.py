"""Translation package exports for the 2-Tier pydantic-ai translation pipeline."""

from src.translation.factory import (
    build_translation_pipeline,
    create_translation_agent,
)
from src.translation.models import TranslationOutput
from src.translation.pipeline import TranslationPipeline
from src.translation.prompt import (
    FragmentRegistry,
    FragmentSelection,
    GameProfile,
    PromptBuilder,
    PromptFragment,
    PromptSelector,
    SourceFeatures,
    detect_source_features,
)
from src.translation.validators import (
    TranslationValidationContext,
    attach_output_validator,
    validate_translation_output,
)

__all__ = [
    "FragmentRegistry",
    "FragmentSelection",
    "GameProfile",
    "PromptBuilder",
    "PromptFragment",
    "PromptSelector",
    "SourceFeatures",
    "TranslationOutput",
    "TranslationPipeline",
    "TranslationValidationContext",
    "attach_output_validator",
    "build_translation_pipeline",
    "create_translation_agent",
    "detect_source_features",
    "validate_translation_output",
]
