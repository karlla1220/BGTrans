"""2-Tier Prompt Assembly package (Core + Tier 1 deterministic + Tier 2 chosen by Decision 2 questions)."""

from src.translation.prompt.builder import PromptBuilder
from src.translation.prompt.features import (
    SourceFeatures,
    detect_source_features,
    extract_html_tags,
    extract_icon_placeholders,
    extract_keyword_markers,
    extract_protected_nouns,
    normalize_text_type,
)
from src.translation.prompt.fragments import FragmentRegistry, GameProfile, PromptFragment
from src.translation.prompt.selector import (
    DecisionClient,
    FragmentSelection,
    PromptSelector,
    should_fast_path_skip,
)

__all__ = [
    "DecisionClient",
    "FragmentRegistry",
    "FragmentSelection",
    "GameProfile",
    "PromptBuilder",
    "PromptFragment",
    "PromptSelector",
    "SourceFeatures",
    "detect_source_features",
    "extract_html_tags",
    "extract_icon_placeholders",
    "extract_keyword_markers",
    "extract_protected_nouns",
    "normalize_text_type",
    "should_fast_path_skip",
]
