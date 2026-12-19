"""Unit tests for 2-Tier PromptBuilder, feature detection, and game profiles."""

from __future__ import annotations

from pathlib import Path

from src.core.types import RAGContext, RAGEntry
from src.translation.prompt.builder import PromptBuilder
from src.translation.prompt.features import detect_source_features, extract_html_tags


def test_ascii_protected_noun_not_detected_as_html_tag():
    """<<Roland>> must not be falsely matched as an HTML tag <roland>."""
    tags = extract_html_tags("<<Roland>> investigates <b>the attic</b>.")
    assert tags == ["<b>", "</b>"]

    features = detect_source_features("<<Roland>> attacks.", text_type="rules")
    assert features.has_protected_nouns is True
    assert features.has_html_tags is False


def test_tier1_fragments_only_included_when_triggered():
    builder = PromptBuilder(Path("markdown_and_prompt"), game_id="ahlcg")

    # Minimal plain rules sentence -> only core:rules, zero Tier 1 fragments
    plain_prompt = builder.build(
        source_text="Draw 1 card.",
        prompt_type="rules",
        lang_src="en",
        lang_tgt="ko",
    )
    assert plain_prompt.directives == ["core:rules"]
    assert "Icon Placeholders" not in plain_prompt.system_prompt
    assert "Priority 1" not in plain_prompt.system_prompt

    # Rich item with icons, proper nouns, keywords, HTML, metadata, and RAG P1+P2
    rag = RAGContext(
        game_terms=[RAGEntry(source="investigate", translation="조사하다")],
        tm=[RAGEntry(source="<i>Investigate</i> now.", translation="지금 <i>조사합니다</i>.")],
    )
    rich_prompt = builder.build(
        source_text="[ICON_0] <<롤랑>> uses [[사냥꾼]] and <b>fights</b>.",
        prompt_type="rules",
        rag=rag,
        metadata={"card_name": "Roland Banks", "type_code": "investigator"},
        tier2_fragments=["tier2_logic_and_modifiers"],
    )
    assert "core:rules" in rich_prompt.directives
    assert "tier1_context_info" in rich_prompt.directives
    assert "tier1_icon_placeholders" in rich_prompt.directives
    assert "tier1_protected_proper_nouns" in rich_prompt.directives
    assert "tier1_keyword_markers" in rich_prompt.directives
    assert "tier1_markup_mirroring" in rich_prompt.directives
    assert "tier1_rag_p1_glossary" in rich_prompt.directives
    assert "tier1_rag_p2_tm" in rich_prompt.directives
    # TM markup is stripped before it reaches the prompt, so no tag-guard fragment is needed
    assert "tier1_tm_tag_guard" not in rich_prompt.directives
    assert "tier2_logic_and_modifiers" in rich_prompt.directives
    assert "- investigate = 조사하다" in rich_prompt.system_prompt


def test_name_and_case_insensitive_prompt_routing():
    builder = PromptBuilder(Path("markdown_and_prompt"), game_id="ahlcg")

    name_prompt = builder.build(source_text="Roland Banks", prompt_type="NAME")
    assert "core:name" in name_prompt.directives
    assert "Canonical Naming" in name_prompt.system_prompt

    flavor_prompt = builder.build(source_text='"It watches."', prompt_type="Back_Flavor")
    assert "core:flavor" in flavor_prompt.directives
    assert "Atmospheric Parity" in flavor_prompt.system_prompt


def test_register_follows_target_language_from_game_profile():
    builder = PromptBuilder(Path("markdown_and_prompt"), game_id="ahlcg")
    ko = builder.build(
        source_text="You find a key.", prompt_type="story", lang_src="en", lang_tgt="ko"
    )
    assert "-ㅂ니다/-습니다" in ko.system_prompt
    es = builder.build(
        source_text="You find a key.", prompt_type="story", lang_src="en", lang_tgt="es"
    )
    assert "-ㅂ니다" not in es.system_prompt
    assert builder.registry.profile.default_register in es.system_prompt


def test_usage_pattern_and_related_rules_section():
    builder = PromptBuilder(Path("markdown_and_prompt"), game_id="ahlcg")
    rag = RAGContext(
        game_terms=[RAGEntry(source="Test", translation="테스트하다",
                             raw={"cls": "game_term", "patterns": ["Test [skill] (N) ⇒ [skill] (N)를 테스트합니다"]})],
        rules=[RAGEntry(source="Search", translation="찾다", raw={"cls": "game_term", "rule_text": "덱에서 카드를 찾습니다."})],
    )  # fmt: skip
    p = builder.build(
        source_text="Test [willpower] (3).",
        prompt_type="rules",
        rag=rag,
        lang_src="en",
        lang_tgt="ko",
    )
    assert (
        "- Test = 테스트하다 | Pattern: Test [skill] (N) ⇒ [skill] (N)를 테스트합니다"
        in p.system_prompt
    )
    assert "tier1_related_rules" in p.directives
    assert "- 찾다 (Search): 덱에서 카드를 찾습니다." in p.system_prompt
    plain = builder.build(
        source_text="Draw 1 card.", prompt_type="rules", lang_src="en", lang_tgt="ko"
    )
    assert "tier1_related_rules" not in plain.directives


def test_statement_pattern_templates_section():
    builder = PromptBuilder(Path("markdown_and_prompt"), game_id="ahlcg")
    rag = RAGContext(patterns=[
        RAGEntry(source="When X would Y", translation="X가 Y하려 할 때",
                 raw={"id": "when_would", "patterns": ["When X would Y ⇒ X가 Y하려 할 때"], "note": "When과 구분한다."}),
        RAGEntry(source="Take N damage", translation="피해를 N 받습니다",
                 raw={"id": "take_dmg", "patterns": ["Take N damage ⇒ 피해를 N 받습니다", "Take N horror ⇒ 공포를 N 받습니다"],
                      "note": None}),
    ])  # fmt: skip
    p = builder.build(source_text="When you would take 1 damage, take 1 horror instead.", prompt_type="rules", rag=rag,
                      lang_src="en", lang_tgt="ko")  # fmt: skip
    assert "tier1_statement_patterns" in p.directives
    assert "- Pattern: When X would Y ⇒ X가 Y하려 할 때 | Note: When과 구분한다.\n" in p.system_prompt
    assert "- Pattern: Take N damage ⇒ 피해를 N 받습니다; Take N horror ⇒ 공포를 N 받습니다\n" in p.system_prompt + "\n"
    plain = builder.build(
        source_text="Draw 1 card.", prompt_type="rules", lang_src="en", lang_tgt="ko"
    )
    assert "tier1_statement_patterns" not in plain.directives


def test_keyword_sections_split_by_marker_and_kind():
    builder = PromptBuilder(Path("markdown_and_prompt"), game_id="ahlcg")

    def kw(source, translation, marked, kind="trait"):
        raw = {"cls": "keyword", "marked": marked, "keyword_kind": kind}
        return RAGEntry(source=source, translation=translation, raw=raw)

    rag = RAGContext(
        keywords=[
            kw(
                "Innocent", "무고한", True
            ),  # 전처리가 이미 [[무고한]]으로 바꿨다 → 다시 보이지 않는다
            kw("Ghoul", "구울", True),  # 확정 번역이 없어 영어로 남았다 → 확정 칸
            kw("Warden", "파수꾼", False),
            kw("Hunter", "사냥꾼", False, "ability"),
        ]
    )
    p = builder.build(
        source_text="An [[무고한]] or [[Ghoul]] enemy. The Warden is a Hunter.",
        prompt_type="rules",
        rag=rag,
        lang_src="en",
        lang_tgt="ko",
    )
    sp = p.system_prompt
    certain, rest = sp.split("**Unmarked Trait Words (conditional, not mandatory)**")
    traits, abilities = rest.split("**Unreplaced Keyword Names (conditional, not mandatory)**")
    assert "- Ghoul = 구울" in certain and "Innocent" not in sp
    assert "- Warden = 파수꾼" in traits and "directly before a card type" in traits
    assert "- Hunter = 사냥꾼" in abilities and "already replaced" in abilities
    assert "conditional, not mandatory* are the exception" in sp
