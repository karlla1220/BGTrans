"""Output validators for pydantic-ai translation agents with automatic ModelRetry."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai import ModelRetry, RunContext

from src.translation.models import SegmentedTranslationOutput, TranslationOutput
from src.translation.preprocess import block_segments, join_blocks
from src.translation.prompt.features import (
    ASTERISK_UNDERSCORE_KW_RE,
    DOUBLE_BRACKET_KW_RE,
    PROTECTED_NOUN_RE,
    extract_html_tags,
    extract_icon_placeholders,
)

# 한글·가나·한자. 이 글자에 바로 붙은 소문자 섞인 라틴 낱말은 음역 중 끊긴 것이다(앰brose, 이such, revenant가)
_CJK = "\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3"
_GLUED_LATIN_RE = re.compile(
    rf"(?<=[{_CJK}])[A-Za-z]*[a-z][A-Za-z]*(?![0-9A-Za-z])|(?<![0-9A-Za-z])[A-Za-z]*[a-z][A-Za-z]*(?=[{_CJK}])"
)
_MARKUP_RE = re.compile(r"<[^>]*>|\[[^\]]*\]")
_BLOCK_TAG_RE = re.compile(r"</?blockquote>|<hr\s*/?>", re.IGNORECASE)
_VOID_TAGS = frozenset({"br", "hr", "img"})
_BR_RE = re.compile(r"[ \t]*<br\s*/?>[ \t]*", re.IGNORECASE)


def _tag_names(text: str) -> list[tuple[bool, str]]:
    """(닫는 태그인지, 이름). `extract_html_tags`를 따른다(<<이름>>·[ICON_N]은 태그가 아니다)."""
    return [(t.startswith("</"), t.strip("</>").lower()) for t in extract_html_tags(text)]


def tags_added_to_plain_lines(source: str, translated: str) -> list[str]:
    """원문 줄에 없던 태그 종류가 번역의 같은 줄에 생긴 곳(`줄 N: <b>`). 줄 수가 다르면 비교하지 않는다."""
    src, out = source.strip().split("\n"), translated.strip().split("\n")
    if len(src) != len(out):
        return []
    added = []
    for n, (s, o) in enumerate(zip(src, out, strict=True), 1):
        have = {name for _, name in _tag_names(s)}
        added += [f"line {n}: <{name}>" for name in sorted({name for _, name in _tag_names(o)} - have)]
    return added


def self_nested_tags(text: str) -> set[str]:
    """자기 안에 다시 열린 태그 종류(`<i>…<i>…</i>…</i>`)."""
    depth: Counter[str] = Counter()
    nested = set()
    for closing, name in _tag_names(text):
        if name in _VOID_TAGS:
            continue
        if closing:
            depth[name] = max(0, depth[name] - 1)
        else:
            if depth[name]:
                nested.add(name)
            depth[name] += 1
    return nested


def unbalanced_tags(text: str) -> set[str]:
    """짝이 안 맞는 태그 종류: 열지 않고 닫았거나(`…진행합니다.</b>`) 열고 닫지 않은 것."""
    depth: Counter[str] = Counter()
    bad = set()
    for closing, name in _tag_names(text):
        if name in _VOID_TAGS:
            continue
        if not closing:
            depth[name] += 1
        elif depth[name]:
            depth[name] -= 1
        else:
            bad.add(name)
    return bad | {name for name, d in depth.items() if d}


# 짝을 이루는 큰따옴표류. 원문(영어)의 큰따옴표는 " “ ”
_QUOTE_PAIRS = ("“”", "「」", "『』")
_SOURCE_DOUBLE_QUOTES = frozenset('"“”')


def unpaired_quotes(text: str) -> list[str]:
    """짝 없는 큰따옴표(열지 않고 닫은 것, 열고 닫지 않은 것)."""
    out = []
    for opener, closer in _QUOTE_PAIRS:
        depth = 0
        for ch in text:
            if ch == opener:
                depth += 1
            elif ch == closer:
                if depth:
                    depth -= 1
                else:
                    out.append(closer)
        out += [opener] * depth
    return out


@dataclass(slots=True)
class TranslationValidationContext:
    """Per-item structural expectations and dynamic instructions for a pydantic-ai run."""

    source_text: str
    lang_tgt: str = "ko"
    system_prompt: str = ""
    expected_icons: list[str] = field(default_factory=list)
    expected_html_tags: list[str] = field(default_factory=list)
    has_protected_nouns: bool = False
    has_keyword_markers: bool = False
    keyword_mapping: dict[str, str] = field(default_factory=dict)
    # 전처리가 `<<번역>>`으로 대치한 고유명사·능력 키워드. 출력에 글자 그대로(공백 무시) 있어야 한다.
    # 플레이버는 비운다: 인용(책 제목 The Dream-Quest of Unknown Kadath 등)과 시적 표현에서 잘못 걸린 대치가 많다
    replaced_terms: list[str] = field(default_factory=list)
    # `split_blocks(source_text)`. 있으면 모델은 조각 목록(`SegmentedTranslationOutput`)으로 답한다
    block_parts: list[str] = field(default_factory=list)

    @classmethod
    def from_source(
        cls,
        source_text: str,
        *,
        lang_tgt: str = "ko",
        system_prompt: str = "",
        keyword_mapping: dict[str, str] | None = None,
        check_replaced_terms: bool = True,
        block_parts: list[str] | None = None,
    ) -> TranslationValidationContext:
        icons = extract_icon_placeholders(source_text)
        tags = extract_html_tags(source_text)
        has_pn = bool(PROTECTED_NOUN_RE.search(source_text))
        has_kw = bool(
            DOUBLE_BRACKET_KW_RE.search(source_text)
            or ASTERISK_UNDERSCORE_KW_RE.search(source_text)
        )
        replaced = (
            [next(g for g in m.groups() if g) for m in PROTECTED_NOUN_RE.finditer(source_text)]
            if check_replaced_terms
            else []
        )
        return cls(
            replaced_terms=list(dict.fromkeys(t.strip() for t in replaced if t.strip())),
            source_text=source_text,
            lang_tgt=lang_tgt,
            system_prompt=system_prompt,
            expected_icons=icons,
            expected_html_tags=tags,
            has_protected_nouns=has_pn,
            has_keyword_markers=has_kw,
            keyword_mapping=keyword_mapping or {},
            block_parts=block_parts or [],
        )


def join_segmented_output(
    output: SegmentedTranslationOutput, ctx: TranslationValidationContext
) -> TranslationOutput:
    """조각 개수를 맞춰 보고 블록 태그 자리에 다시 끼운다. 맞지 않으면 ModelRetry."""
    expected = len(block_segments(ctx.block_parts))
    if len(output.segments) != expected:
        raise ModelRetry(
            f"Segment count mismatch: the source has {expected} numbered segment(s), "
            f"but `segments` has {len(output.segments)}. Return exactly one translation per source segment, in order."
        )
    leaked = [i + 1 for i, s in enumerate(output.segments) if _BLOCK_TAG_RE.search(s)]
    if leaked:
        raise ModelRetry(
            f"Segments {leaked} contain block tags (<blockquote>, <hr>). The block structure is restored "
            "automatically: return only the text of each segment."
        )
    return TranslationOutput(
        translated_text=join_blocks(ctx.block_parts, [s.strip() for s in output.segments]),
        reasoning=output.reasoning,
    )


def validate_translation_output(
    output: TranslationOutput | SegmentedTranslationOutput | str,
    ctx: TranslationValidationContext,
) -> TranslationOutput:
    """Validate structural parity of the translated output or raise ModelRetry."""
    if isinstance(output, SegmentedTranslationOutput):
        output = join_segmented_output(output, ctx)
    translated = output.translated_text if isinstance(output, TranslationOutput) else str(output)
    # 원문에 없는 <br>은 줄바꿈으로 고친다(검사 전에: 2026-12-09 Gemma 4가 줄바꿈 대신 <br>을 써 줄 수 검사에 걸렸다)
    if not _BR_RE.search(ctx.source_text):
        translated = _BR_RE.sub("\n", translated)
    # 원문에 없는 빈 줄은 지운다(2026-12-18 Gemma 4가 문단 사이에 빈 줄을 넣어 줄 수 검사에 세 번 걸렸다, 04046 back_flavor)
    if "\n\n" not in ctx.source_text.strip():
        translated = re.sub(r"\n[ \t]*(?:\n[ \t]*)+", "\n", translated.strip())
    errors: list[str] = []

    if not translated or not translated.strip():
        raise ModelRetry("Translated text cannot be empty. Provide the complete translation.")

    # 1. Check [ICON_N] multiset parity
    actual_icons = extract_icon_placeholders(translated)
    if Counter(actual_icons) != Counter(ctx.expected_icons):
        errors.append(
            f"Icon placeholder mismatch: source requires {ctx.expected_icons}, "
            f"but output has {actual_icons}. Preserve every [ICON_N] token verbatim."
        )

    # 2. Check <<...>> / 《...》 proper noun bracket leakage
    if "<<" in translated or ">>" in translated or "《" in translated or "》" in translated:
        errors.append(
            "Do not leave '<<...>>' or '《...》' brackets in the final output. "
            "Keep the proper noun inside unchanged, but strip the angle brackets."
        )

    # 3. Check [[...]] and _*...*_ keyword marker counts & untranslated source check
    src_brackets = DOUBLE_BRACKET_KW_RE.findall(ctx.source_text)
    out_brackets = DOUBLE_BRACKET_KW_RE.findall(translated)
    if len(src_brackets) != len(out_brackets):
        errors.append(
            f"Double-bracket keyword marker count mismatch: source has {len(src_brackets)} "
            f"[[...]] marker(s), but output has {len(out_brackets)}."
        )

    src_ast = ASTERISK_UNDERSCORE_KW_RE.findall(ctx.source_text)
    out_ast = ASTERISK_UNDERSCORE_KW_RE.findall(translated)
    if len(src_ast) != len(out_ast):
        errors.append(
            f"Asterisk-underscore keyword marker count mismatch: source has {len(src_ast)} "
            f"_*...*_ marker(s), but output has {len(out_ast)}."
        )

    if ctx.keyword_mapping and (src_brackets or src_ast):
        lower_map = {
            k.strip().lower(): v.strip() for k, v in ctx.keyword_mapping.items() if k and v
        }
        out_kw_lower = {k.strip().lower() for k in (*out_brackets, *out_ast)}
        for src_kw in (*src_brackets, *src_ast):
            norm_src = src_kw.strip().lower()
            expected_tgt = lower_map.get(norm_src)
            if expected_tgt and expected_tgt.lower() != norm_src and norm_src in out_kw_lower:
                errors.append(
                    f"Keyword '{src_kw}' was left untranslated inside markers; "
                    f"use canonical translation '{expected_tgt}'."
                )

    # 5. 대치한 고유명사·능력 키워드가 빠졌거나 다른 말로 바뀌었는지(2026-12-07: べたつく足 자리에 자기 카드 이름).
    # 공백은 무시한다(勝利ポイント 1 点 / 勝利ポイント1 点). 활용 어미·조사는 이름 뒤에 붙으므로 걸리지 않는다
    squeezed = re.sub(r"\s+", "", translated)
    missing_terms = [t for t in ctx.replaced_terms if re.sub(r"\s+", "", t) not in squeezed]
    if missing_terms:
        errors.append(
            f"Replaced terms missing from the output: {missing_terms}. Each <<term>> in the source is a fixed "
            "translation (a card name or keyword): keep it exactly as given (without the angle brackets), "
            "in the place the source puts it; do not replace it with another name."
        )

    # 6. 줄 수(2026-12-07: Haiku가 본문 줄바꿈을 공백으로 합친 칸이 15~19%, Sonnet은 0.1%).
    # 공식 번역도 99%가 원문과 줄 수가 같다(ko 본문 2,186 대 24)
    src_lines = ctx.source_text.strip().count("\n") + 1
    out_lines = translated.strip().count("\n") + 1
    if src_lines != out_lines:
        errors.append(
            f"Line count mismatch: source has {src_lines} line(s), output has {out_lines}. "
            "Keep every line break of the source: translate line by line, one output line per source line."
        )

    # 7. 대상 문자에 붙은 라틴 낱말(2026-12-08: 앰brose 비어스, 이such 방식, revenant가). 대문자 약어(VIP와)와
    # 숫자가 붙은 것(2a로)은 두고, 원문에 있어도 잡는다(such는 원문 낱말을 그대로 흘린 것)
    glued = [
        m.group()
        for m in _GLUED_LATIN_RE.finditer(_MARKUP_RE.sub(" ", translated))
        if len(m.group()) > 1
    ]
    if glued:
        errors.append(
            f"English letters glued to translated text: {glued}. Translate or transliterate each word fully "
            "in the target script; do not mix Latin letters into a target-language word."
        )

    # 4. Check inline HTML tag types (no dropped or invented types).
    # Counts are not compared: the target language may split one tagged span into
    # several or merge several into one. Meaning within each tag's scope is a prompt rule.
    actual_tags = extract_html_tags(translated)
    src_tag_types = set(ctx.expected_html_tags)
    out_tag_types = set(actual_tags)
    missing_tags = src_tag_types - out_tag_types
    if missing_tags:
        errors.append(
            f"Missing inline HTML tag types from source: {sorted(missing_tags)}. "
            f"Source tags: {ctx.expected_html_tags}, output tags: {actual_tags}."
        )
    invented_tag_types = out_tag_types - src_tag_types
    if invented_tag_types:
        errors.append(
            f"Output contains HTML tags not present in source: {sorted(invented_tag_types)}. "
            "Do not copy HTML tags from Translation Memory unless they exist in the source text."
        )

    # 8. 원문에서 서식이 없던 줄에 새로 붙은 태그, 자기 안에 다시 연 태그(2026-12-09: 키워드 줄 `<b>위험</b>. 숨김.`,
    # 기울임 문단 안의 `<i>부기맨</i>`). 개수 차이는 허용하므로(4) 따로 본다
    added = tags_added_to_plain_lines(ctx.source_text, translated)
    if added:
        errors.append(
            f"Tags added where the source line has none: {added}. Keep text that is plain in the source plain."
        )
    nested = self_nested_tags(translated) - self_nested_tags(ctx.source_text)
    if nested:
        errors.append(
            f"Tags opened inside the same tag: {sorted(nested)}. The text is already inside that tag; "
            "do not wrap part of it again."
        )

    # 9. 짝 없는 태그·따옴표(2026-12-16 Curtain Call: 줄 끝에 남은 `</b>`, 따옴표 없는 원문 끝에 붙은 `”`).
    # 따옴표는 원문에 큰따옴표가 없을 때만 본다(여러 문단에 걸친 인용은 문단마다 여는 따옴표만 둔다)
    unbalanced = unbalanced_tags(translated) - unbalanced_tags(ctx.source_text)
    if unbalanced:
        errors.append(
            f"Unbalanced tags: {sorted(unbalanced)}. Every tag you close must be opened before it and every "
            "tag you open must be closed, as in the source."
        )
    if not _SOURCE_DOUBLE_QUOTES & set(ctx.source_text) and (stray := unpaired_quotes(translated)):
        errors.append(
            f"Unpaired quotation marks: {stray}. The source has no double quotes; do not add an opening or "
            "closing quotation mark without its pair."
        )

    if errors:
        raise ModelRetry("Structural validation failed:\n- " + "\n- ".join(errors))

    reasoning = output.reasoning if isinstance(output, TranslationOutput) else None
    return TranslationOutput(translated_text=translated, reasoning=reasoning)


def attach_output_validator(agent: Any) -> Any:
    """Attach dynamic system instructions and structural output validator to a pydantic-ai Agent."""

    @agent.instructions
    def _dynamic_instructions(ctx: RunContext[TranslationValidationContext | None]) -> str:
        if ctx.deps is not None and ctx.deps.system_prompt:
            return ctx.deps.system_prompt
        return ""

    @agent.output_validator
    def _validate(
        ctx: RunContext[TranslationValidationContext | None],
        output: TranslationOutput | SegmentedTranslationOutput | str,
    ) -> TranslationOutput | str:
        if ctx.deps is None:
            return output
        validated = validate_translation_output(output, ctx.deps)
        return validated.translated_text if isinstance(output, str) else validated

    return agent
