from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class TranslationItem:
    """Single source string to be translated alongside contextual metadata."""

    id: str
    text: str
    text_type: str  # rules | flavor | story | name | keywords | other
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RAGEntry:
    """Structured representation of a retrieved terminology/reference entry."""

    source: str
    translation: str
    score: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RAGContext:
    """Aggregated retrieval context grouped by category."""

    game_terms: list[RAGEntry] = field(default_factory=list)
    rules: list[RAGEntry] = field(default_factory=list)  # 관련 규칙(참고): raw["rule_text"]에 규칙 설명
    # 원문에 걸린 규칙 문형의 번역 틀: source = 영어 틀, translation = 대상 언어 틀, raw["note"]
    patterns: list[RAGEntry] = field(default_factory=list)
    tm: list[RAGEntry] = field(default_factory=list)
    proper_nouns: list[RAGEntry] = field(default_factory=list)
    nouns: list[RAGEntry] = field(default_factory=list)
    keywords: list[RAGEntry] = field(default_factory=list)
    used_ids: list[str] = field(default_factory=list)
    # TM 몫 보고: {"quota": {요소: TM id}, "over_cap": [몫 상한에 걸린 요소], "no_candidate": [후보가 없는 요소]}
    tm_report: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class PromptComponents:
    """Dynamic prompt ingredients produced before final translation."""

    system_prompt: str
    user_prompt: str
    directives: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TranslationResult:
    """Normalized pipeline output for a single translation item."""

    item_id: str
    translated_text: str | None
    text_type: str
    error: str | None = None
    rag_refs: dict[str, int] = field(default_factory=dict)
    prompt: PromptComponents | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
