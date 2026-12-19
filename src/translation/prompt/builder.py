"""2-Tier PromptBuilder assembling Core + Tier 1 (deterministic) + Tier 2 (situational)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.core.games import DEFAULT_GAME
from src.core.types import PromptComponents, RAGContext, RAGEntry
from src.language_mapping import get_language_name
from src.translation.preprocess import SOURCE_ANNOTATION_LANGS, strip_source_annotations
from src.translation.prompt.features import (
    SourceFeatures,
    detect_source_features,
    normalize_text_type,
    split_keywords,
)
from src.translation.prompt.fragments import (
    FragmentRegistry,
    render_template_vars,
)

# TM 예문의 서식(HTML 태그, 마크다운 강조)은 사람 번역자마다 달라 원문과 어긋난다(태그 있는 TM 행의 약 23%).
# 서식은 번역할 원문에서만 오게 하려고 프롬프트에 넣을 때 지운다. `<<이름>>`, `[[특성]]`, `_*키워드*_`는 남긴다.
_TM_HTML_RE = re.compile(r"(?<!<)</?[a-zA-Z][^<>]*>(?!>)")
_TM_BOLD_MD_RE = re.compile(r"\*\*([^*\n]+)\*\*")
_TM_ITALIC_MD_RE = re.compile(r"(?<![\w*])_(?!\*)([^_\n]+?)(?<!\*)_(?!\w)")


def strip_tm_markup(text: str) -> str:
    """TM 예문에서 서식만 지운다(`<br>`은 줄바꿈으로)."""
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = _TM_HTML_RE.sub("", text)
    text = _TM_BOLD_MD_RE.sub(r"\1", text)
    return _TM_ITALIC_MD_RE.sub(r"\1", text)


_CORE_FILE_BY_TYPE: dict[str, str] = {
    "rules": "core_rules.md",
    "keywords": "core_rules.md",
    "flavor": "core_flavor.md",
    "story": "core_story.md",
    "name": "core_name.md",
    "other": "core_generic.md",
}


# 표지 없이 걸린 특성 낱말(rules에서 대소문자까지 같은 것만 검색이 남긴다). 입력이 늘 표지를 달고 오지는 않으므로 조건부로 준다
CONDITIONAL_TRAITS = (
    "Card text marks trait references as `[[Trait]]`; these words appear in the source without that marker. "
    "Use the listed translation only where the word names a card trait, typically directly before a card type "
    "(e.g. `Cultist enemy`, `non-Elite enemy`). If it is part of a card, location or character name, a title or "
    "role, or an ordinary word, ignore the entry and translate from context."
)
# 전처리가 대치하지 못한 능력 키워드 낱말(대소문자까지 같은 것만)
CONDITIONAL_ABILITIES = (
    "Keyword abilities written as keywords are already replaced in the source (`<<...>>`); these words match a "
    "keyword name but were not replaced. Use the listed translation only where the word names that keyword "
    "ability (e.g. `gains Hunter`, `ignoring its surge keyword`, `advanced signature card`); otherwise ignore "
    "the entry and translate from context."
)

# 원문에 대소문자까지 같은 꼴로는 없는 고유명사(소문자 보통 낱말에 걸렸거나 점수로만 걸린 후보)
CONDITIONAL_NAMES = (
    "These names were matched to words that do not appear in the source in the same form (for example an "
    "ordinary lowercase word such as `the locals` or `the end`). Use the listed translation only where the source "
    "refers to that named card, place, character or set; otherwise ignore the entry and translate the word from "
    "context. Never add a place or name that the source does not mention."
)


def _resolve_lang_name(code: str) -> str:
    try:
        return get_language_name(code)
    except ValueError:
        return code.upper()


class PromptBuilder:
    """Assembles lean, context-specific system and user prompts from 2-Tier markdown fragments."""

    def __init__(
        self,
        templates_dir: Path | str = Path("markdown_and_prompt"),
        *,
        game_id: str = DEFAULT_GAME,
    ) -> None:
        self.templates_dir = Path(templates_dir)
        self.game_id = game_id
        self.registry = FragmentRegistry(self.templates_dir, game_id=game_id)
        self._core_cache: dict[str, str] = {}

    def build(
        self,
        *,
        source_text: str,
        prompt_type: str = "rules",
        rag: RAGContext | None = None,
        metadata: dict[str, Any] | None = None,
        lang_src: str = "en",
        lang_tgt: str = "ko",
        tier2_fragments: list[str] | None = None,
        features: SourceFeatures | None = None,
        segments: list[str] | None = None,
    ) -> PromptComponents:
        """Assemble system_prompt, user_prompt, and active directive names.

        `segments`: 블록 태그로 나눈 원문 조각. 주면 사용자 프롬프트가 번호 붙은 조각을 보이고 조각마다 번역을 받는다.
        """
        rag = rag or RAGContext()
        norm_type = normalize_text_type(prompt_type)
        detected = features or detect_source_features(
            source_text,
            text_type=norm_type,
            rag=rag,
            metadata=metadata,
        )

        variables = self._build_template_variables(
            detected=detected,
            rag=rag,
            source_text=source_text,
            lang_src=lang_src,
            lang_tgt=lang_tgt,
        )

        # 1. Core Prompt
        core_text = self._render_core(norm_type, variables)
        sections: list[str] = [core_text]
        active_directives: list[str] = [f"core:{norm_type}"]

        # 2. Tier 1 Deterministic Fragments
        for frag in self.registry.select_tier1(detected):
            rendered = frag.render(variables)
            if rendered:
                sections.append(rendered)
                active_directives.append(frag.name)

        # 3. Tier 2 Situational Fragments
        for frag in self.registry.resolve_tier2(tier2_fragments or [], detected):
            rendered = frag.render(variables)
            if rendered:
                sections.append(rendered)
                active_directives.append(frag.name)

        # 선택기의 즉석 메모는 넣지 않는다(docs/DESIGN.md 5.3절): 모델이 짐작한 번역 힌트가 검색 자료와 섞여 틀린 힌트도 따라간다
        # (`experiments/translation_attribution/`). 메모는 결과 메타데이터에만 남는다.

        system_prompt = "\n\n".join(sections).strip()
        user_prompt = self._build_user_prompt(
            source_text=source_text,
            lang_src=lang_src,
            lang_tgt=lang_tgt,
            segments=segments,
        )

        return PromptComponents(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            directives=active_directives,
        )

    def _render_core(self, norm_type: str, variables: dict[str, Any]) -> str:
        filename = _CORE_FILE_BY_TYPE.get(norm_type, "core_generic.md")
        if filename not in self._core_cache:
            core_path = self.templates_dir / "core" / filename
            if not core_path.exists():
                core_path = self.templates_dir / "core" / "core_generic.md"
            self._core_cache[filename] = (
                core_path.read_text(encoding="utf-8") if core_path.exists() else ""
            )
        return render_template_vars(self._core_cache[filename], variables)

    def _build_template_variables(
        self,
        *,
        detected: SourceFeatures,
        rag: RAGContext,
        source_text: str,
        lang_src: str,
        lang_tgt: str,
    ) -> dict[str, Any]:
        profile = self.registry.profile
        return {
            "lang_src": lang_src,
            "lang_src_name": _resolve_lang_name(lang_src),
            "lang_tgt": lang_tgt,
            "lang_tgt_name": _resolve_lang_name(lang_tgt),
            "game_id": profile.game_id,
            "game_name": profile.game_name,
            "genre_tone": profile.genre_tone,
            "default_register": profile.register_for(lang_tgt),
            "detected_icon_placeholders": ", ".join(dict.fromkeys(detected.icon_placeholders)),
            "detected_html_tags": ", ".join(dict.fromkeys(detected.html_tags)),
            "context_info_block": "\n".join(detected.context_lines),
            "rag_p1_block": self._format_p1_block(rag, source_text),
            "rag_p2_tm_block": self._format_p2_tm_block(rag, lang_src=lang_src, lang_tgt=lang_tgt),
            "rag_p3_nouns_block": self._format_entries(rag.nouns),
            "statement_patterns_block": "\n".join(
                "- Pattern: "
                + "; ".join((e.raw or {}).get("patterns") or [f"{e.source} ⇒ {e.translation}"])
                + (f" | Note: {(e.raw or {})['note']}" if (e.raw or {}).get("note") else "")
                for e in rag.patterns
            ),
            "related_rules_block": "\n".join(
                f"- {e.translation} ({e.source}): {(e.raw or {}).get('rule_text')}"
                for e in rag.rules
                if (e.raw or {}).get("rule_text")
            ),
        }

    @staticmethod
    def _format_entry_line(entry: RAGEntry) -> str:
        """한 줄 공통 형식: `- 원문 = 번역 | Pattern: 영어 틀 ⇒ 대상 틀; … | Note: …`.

        틀과 메모는 검색이 나눠 둔 것(`raw["patterns"]`, `raw["note"]`)을 그대로 잇는다."""
        line = f"- {entry.source} = {entry.translation}"
        raw = entry.raw or {}
        if raw.get("patterns"):
            line += " | Pattern: " + "; ".join(raw["patterns"])
        if raw.get("note"):
            line += f" | Note: {raw['note']}"
        return line

    def _format_entries(self, entries: list[RAGEntry]) -> str:
        return "\n".join(self._format_entry_line(e) for e in entries if e.source and e.translation)

    def _format_p1_block(self, rag: RAGContext, source_text: str) -> str:
        parts: list[str] = []
        if rag.game_terms:
            parts.append("**Game Terms (Glossary)**:\n" + self._format_entries(rag.game_terms))
        certain, traits, abilities = split_keywords(rag, source_text)
        if certain:
            parts.append("**Keywords & Traits**:\n" + self._format_entries(certain))
        if traits:
            parts.append(
                f"**Unmarked Trait Words (conditional, not mandatory)**:\n{CONDITIONAL_TRAITS}\n"
                + self._format_entries(traits)
            )
        if abilities:
            parts.append(
                f"**Unreplaced Keyword Names (conditional, not mandatory)**:\n{CONDITIONAL_ABILITIES}\n"
                + self._format_entries(abilities)
            )
        names = [e for e in rag.proper_nouns if (e.raw or {}).get("name_case", True)]
        loose = [e for e in rag.proper_nouns if not (e.raw or {}).get("name_case", True)]
        if names:
            parts.append("**Proper Nouns**:\n" + self._format_entries(names))
        if loose:
            parts.append(
                f"**Possible Names (conditional, not mandatory)**:\n{CONDITIONAL_NAMES}\n"
                + self._format_entries(loose)
            )
        return "\n\n".join(parts)

    @staticmethod
    def _format_p2_tm_block(rag: RAGContext, *, lang_src: str, lang_tgt: str) -> str:
        src_label = lang_src.upper()
        tgt_label = lang_tgt.upper()
        doc: list[str] = []
        blocks: list[str] = []
        for entry in rag.tm:
            if not entry.source or not entry.translation:
                continue
            tgt = entry.translation
            if lang_tgt in SOURCE_ANNOTATION_LANGS:  # 병기는 후처리가 붙인다. 예문에서 보이면 모델이 따라 써 두 번 붙는다
                tgt = strip_source_annotations(tgt)
            pair = f"[{src_label}] {strip_tm_markup(entry.source)}\n[{tgt_label}] {strip_tm_markup(tgt)}"
            (doc if (entry.raw or {}).get("slot") == "document" else blocks).append(pair)
        if not doc:
            return "\n\n".join(blocks)
        head = (
            "**Earlier translations in this document** (same set of cards; where the source wording matches, "
            "use the same wording so the cards read consistently):"
        )
        tail = ["**Official precedents**:", *blocks] if blocks else []
        return "\n\n".join([head, *doc, *tail])

    @staticmethod
    def _build_user_prompt(
        *, source_text: str, lang_src: str, lang_tgt: str, segments: list[str] | None = None
    ) -> str:
        src_name = _resolve_lang_name(lang_src)
        tgt_name = _resolve_lang_name(lang_tgt)
        if segments:
            numbered = "\n\n".join(f"--- Segment {i} ---\n{seg}" for i, seg in enumerate(segments, 1))
            return (
                f"Translate the following {src_name} ({lang_src}) text into {tgt_name} ({lang_tgt}). "
                f"It is one text split into {len(segments)} numbered segments; translate them as one text, "
                f"but return `segments` with exactly {len(segments)} items, one per segment, in order "
                "(without the segment headers):\n\n"
                f"{numbered}"
            )
        return (
            f"Translate the following {src_name} ({lang_src}) text into {tgt_name} ({lang_tgt}):\n\n"
            f"{source_text}"
        )
