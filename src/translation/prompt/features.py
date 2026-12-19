"""Deterministic feature detection for Tier 1 prompt fragments and output validation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.core.types import RAGContext, RAGEntry

ICON_PLACEHOLDER_RE = re.compile(r"\[ICON_\d+\]|<ICON_\d+>")
PROTECTED_NOUN_RE = re.compile(r"<<([^<>]+)>>|‹‹([^‹›]+)››|《([^《》]+)》")
DOUBLE_BRACKET_KW_RE = re.compile(r"\[\[([^\[\]]+)\]\]")
ASTERISK_UNDERSCORE_KW_RE = re.compile(r"_\*([^_*]+)\*_")
HTML_TAG_RE = re.compile(r"<(/?[a-zA-Z][a-zA-Z0-9:-]*(?:\s+[^>]*?)?/?)>")


def normalize_text_type(text_type: str | None) -> str:
    """Normalize arbitrary text_type hints into canonical categories."""
    if not text_type:
        return "rules"
    lowered = text_type.strip().lower()
    if lowered in {"rules", "rule", "text", "real_text", "back_text", "real_back_text", "ability"}:
        return "rules"
    if lowered in {"flavor", "back_flavor", "flavour"}:
        return "flavor"
    if lowered in {"story", "campaign", "scenario", "resolution", "intro", "interlude"}:
        return "story"
    if lowered in {
        "name",
        "subname",
        "sub_name",
        "back_name",
        "back_subname",
        "real_name",
        "title",
    }:
        return "name"
    if lowered in {"keywords", "keyword", "traits", "trait"}:
        return "keywords"
    return "other"


def extract_icon_placeholders(text: str) -> list[str]:
    """Extract all [ICON_N] / <ICON_N> placeholders in order of appearance."""
    if not text:
        return []
    return [
        m.group(0).replace("<", "[").replace(">", "]") for m in ICON_PLACEHOLDER_RE.finditer(text)
    ]


def extract_protected_nouns(text: str) -> list[str]:
    """Extract inner text of <<...>> / 《...》 proper noun markers."""
    if not text:
        return []
    results: list[str] = []
    for match in PROTECTED_NOUN_RE.finditer(text):
        inner = next((g for g in match.groups() if g is not None), "")
        if inner:
            results.append(inner)
    return results


def extract_keyword_markers(text: str) -> list[str]:
    """Extract full [[...]] and _*...*_ markers."""
    if not text:
        return []
    markers = [m.group(0) for m in DOUBLE_BRACKET_KW_RE.finditer(text)]
    markers.extend(m.group(0) for m in ASTERISK_UNDERSCORE_KW_RE.finditer(text))
    return markers


def extract_html_tags(text: str) -> list[str]:
    """Extract normalized HTML tag names (e.g. '<b>', '</b>') while ignoring <<...>> markers."""
    if not text:
        return []
    # Strip protected proper noun markers first so ASCII <<Roland>> is never matched as <roland>
    scrubbed = PROTECTED_NOUN_RE.sub("", text)
    tags: list[str] = []
    for match in HTML_TAG_RE.finditer(scrubbed):
        raw_inner = match.group(1).strip()
        if raw_inner.upper().startswith("ICON_"):
            continue
        tag_name = raw_inner.split()[0].lower()
        if raw_inner.endswith("/") and not tag_name.endswith("/"):
            tag_name = f"{tag_name}/"
        tags.append(f"<{tag_name}>")
    return tags


@dataclass(slots=True)
class SourceFeatures:
    """Detected structural features and RAG signals for a single translation item."""

    normalized_type: str = "rules"
    icon_placeholders: list[str] = field(default_factory=list)
    protected_nouns: list[str] = field(default_factory=list)
    keyword_markers: list[str] = field(default_factory=list)
    html_tags: list[str] = field(default_factory=list)
    context_lines: list[str] = field(default_factory=list)
    has_rag_p1: bool = False
    has_rag_p2_tm: bool = False
    has_rag_p3_nouns: bool = False
    has_related_rules: bool = False
    has_statement_patterns: bool = False

    @property
    def has_icon_placeholders(self) -> bool:
        return bool(self.icon_placeholders)

    @property
    def has_protected_nouns(self) -> bool:
        return bool(self.protected_nouns)

    @property
    def has_keyword_markers(self) -> bool:
        return bool(self.keyword_markers)

    @property
    def has_html_tags(self) -> bool:
        return bool(self.html_tags)

    @property
    def has_context_info(self) -> bool:
        return bool(self.context_lines)


FIELD_LABELS = {
    "name": "card title",
    "subname": "card subtitle",
    "back_name": "back-side title",
    "text": "front-side card text",
    "flavor": "front-side flavor text",
    "traits": "traits line",
    "back_text": "back-side card text",
    "back_flavor": "back-side story/flavor text",
}


def _card_context_lines(card: dict[str, Any], target_field: str | None) -> list[str]:
    """카드 로더가 붙인 `metadata["card"]`(영어 원문)를 문맥 줄로. 같은 카드의 다른 칸 본문도 넣는다.

    이 카드 이름의 번역은 `Card Name` 줄에 둔다(고유명사 칸에서는 뺀다). 같은 문서의 다른 카드 이름 번역은 용어집
    고유명사 칸에 둔다(`pipeline.add_card_names`, 검색 결과와 중복 없이 한 곳).
    같은 카드에서 이미 번역된 칸(이번 실행에서 먼저 번역한 것 `card.translated`, 공식 번역 `card.official`)은 따로 보인다:
    이름 → 앞면 → 뒷면 → 플레이버 순으로 번역할 때 뒤 칸이 앞 칸의 용어·표현을 따르게 한다."""
    lines: list[str] = []
    labels = (
        ("name", "Card Name"),
        ("subname", "Subtitle"),
        ("back_name", "Back-side Name"),
        ("type_code", "Card Type"),
        ("traits", "Traits"),
        ("encounter_code", "Encounter Set"),
    )
    for key, label in labels:
        if card.get(key):
            # 이 카드 이름의 번역은 여기 한 곳에 둔다(고유명사 칸에서는 뺀다, `pipeline.add_card_names`)
            tgt = card.get("name_translation") if key == "name" and target_field != "name" else None
            lines.append(f"- **{label}**: {card[key]}" + (f" → {tgt}" if tgt else ""))
    if target_field in FIELD_LABELS:
        lines.append(f"- **Translating**: {FIELD_LABELS[target_field]}")
    others = [(f, t) for f, t in (card.get("body") or {}).items() if f != target_field]
    if others:
        lines.append("- **Other text on this card** (source language, for context only; do not translate it here):")
        lines += [f"  - {FIELD_LABELS.get(f, f)}: {t}".replace("\n", " / ") for f, t in others]
    done = {**(card.get("official") or {}), **(card.get("translated") or {})}
    done = {f: t for f, t in done.items() if f != target_field and f not in ("name", "subname", "back_name") and t}
    if done:
        lines.append("- **Already translated on this card** (keep the same terms and wording; do not repeat them in your output):")
        lines += [f"  - {FIELD_LABELS.get(f, f)}: {t}".replace("\n", " / ") for f, t in done.items()]
    return lines


def _extract_context_lines(metadata: dict[str, Any] | None) -> list[str]:
    if not metadata:
        return []
    if isinstance(metadata.get("card"), dict):
        return _card_context_lines(metadata["card"], metadata.get("target_field"))
    lines: list[str] = []
    context_keys = (
        ("card_name", "Card Name"),
        ("name", "Name"),
        ("subname", "Subtitle"),
        ("type_code", "Card Type"),
        ("type_name", "Card Type"),
        ("traits", "Traits"),
        ("faction_code", "Faction"),
        ("pack_code", "Pack"),
        ("scenario", "Scenario"),
        ("section", "Section"),
    )
    seen_labels: set[str] = set()
    for key, label in context_keys:
        val = metadata.get(key)
        if val and isinstance(val, str | int | float) and str(val).strip():
            if label not in seen_labels:
                seen_labels.add(label)
                lines.append(f"- **{label}**: {str(val).strip()}")
    return lines


def split_keywords(
    rag: RAGContext, preprocessed_text: str
) -> tuple[list[RAGEntry], list[RAGEntry], list[RAGEntry]]:
    """프롬프트에 보일 키워드 칸: (표지 있는 특성 중 전처리가 아직 바꾸지 못한 것, 표지 없는 특성, 대치되지 않은 능력 키워드).

    표지 있는 특성은 전처리가 `[[번역]]`으로 바꿔 원문에 이미 들어 있으므로 다시 보이지 않는다.
    """
    certain: list[RAGEntry] = []
    traits: list[RAGEntry] = []
    abilities: list[RAGEntry] = []
    for e in rag.keywords:
        raw = e.raw or {}
        if raw.get("marked", True):
            if not (e.translation and f"[[{e.translation}]]" in preprocessed_text):
                certain.append(e)
        elif raw.get("keyword_kind") == "ability":
            abilities.append(e)
        else:
            traits.append(e)
    return certain, traits, abilities


def detect_source_features(
    preprocessed_text: str,
    text_type: str | None = "rules",
    rag: RAGContext | None = None,
    metadata: dict[str, Any] | None = None,
) -> SourceFeatures:
    """Inspect preprocessed source text, RAGContext, and metadata in 0ms."""
    norm_type = normalize_text_type(text_type)
    icons = extract_icon_placeholders(preprocessed_text)
    protected = extract_protected_nouns(preprocessed_text)
    keywords = extract_keyword_markers(preprocessed_text)
    html_tags = extract_html_tags(preprocessed_text)
    context_lines = _extract_context_lines(metadata)

    has_p1 = bool(
        rag and (rag.game_terms or rag.proper_nouns or any(split_keywords(rag, preprocessed_text)))
    )
    has_p2 = bool(rag and rag.tm)
    has_p3 = bool(rag and rag.nouns)

    return SourceFeatures(
        normalized_type=norm_type,
        icon_placeholders=icons,
        protected_nouns=protected,
        keyword_markers=keywords,
        html_tags=html_tags,
        context_lines=context_lines,
        has_rag_p1=has_p1,
        has_rag_p2_tm=has_p2,
        has_rag_p3_nouns=has_p3,
        has_related_rules=bool(rag and rag.rules),
        has_statement_patterns=bool(rag and rag.patterns),
    )
