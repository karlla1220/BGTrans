"""Unit tests for structural output validators and ModelRetry."""

from __future__ import annotations

import pytest
from pydantic_ai import ModelRetry

from src.translation.models import TranslationOutput
from src.translation.validators import (
    TranslationValidationContext,
    validate_translation_output,
)


def test_valid_translation_passes():
    src = "[ICON_0] <<롤랑>> deals 1 damage to [[사냥꾼]] and _*괴물*_ in <b>the study</b>."
    ctx = TranslationValidationContext.from_source(src, lang_tgt="ko")
    out = TranslationOutput(
        translated_text="[ICON_0] 롤랑이 <b>서재</b>에서 [[사냥꾼]]과 _*괴물*_에게 피해를 1 줍니다."
    )
    validated = validate_translation_output(out, ctx)
    assert validated.translated_text == out.translated_text


def test_missing_icon_placeholder_raises_model_retry():
    src = "[ICON_0] [ICON_0] Deal 1 damage."
    ctx = TranslationValidationContext.from_source(src)
    with pytest.raises(ModelRetry, match="Icon placeholder mismatch"):
        validate_translation_output(
            TranslationOutput(translated_text="[ICON_0] 피해를 1 줍니다."), ctx
        )


def test_leaked_proper_noun_brackets_raises_model_retry():
    src = "<<롤랑>> attacks."
    ctx = TranslationValidationContext.from_source(src)
    with pytest.raises(ModelRetry, match="brackets"):
        validate_translation_output(
            TranslationOutput(translated_text="《롤랑》이 공격합니다."), ctx
        )


def test_keyword_marker_mismatch_raises_model_retry():
    src = "[[사냥꾼]] and _*괴물*_ attack."
    ctx = TranslationValidationContext.from_source(src)
    with pytest.raises(ModelRetry, match="Asterisk-underscore keyword marker count mismatch"):
        validate_translation_output(
            TranslationOutput(translated_text="[[사냥꾼]]과 괴물이 공격합니다."),
            ctx,
        )


def test_invented_or_missing_html_tags_raise_model_retry():
    src = "<b>Action</b>: Draw 1 card."
    ctx = TranslationValidationContext.from_source(src)
    with pytest.raises(ModelRetry, match="Missing inline HTML tag types"):
        validate_translation_output(
            TranslationOutput(translated_text="행동: 카드를 1장 뽑습니다."), ctx
        )

    with pytest.raises(ModelRetry, match="not present in source"):
        validate_translation_output(
            TranslationOutput(translated_text="<b>행동</b>: <i>카드를 1장 뽑습니다.</i>"),
            ctx,
        )


def test_replaced_terms_must_stay_in_output():
    import pytest
    from pydantic_ai import ModelRetry

    from src.translation.validators import TranslationValidationContext, validate_translation_output

    ctx = TranslationValidationContext.from_source(
        "Attach to <<べたつく足>>. <<勝利ポイント 1 点>>.", lang_tgt="ja"
    )
    assert validate_translation_output(
        "べたつく足にアタッチする。勝利ポイント1 点。", ctx
    )  # 공백 차이는 괜찮다
    with pytest.raises(ModelRetry, match="べたつく足"):
        validate_translation_output("複製する異形にアタッチする。勝利ポイント 1 点。", ctx)
    # 플레이버는 검사하지 않는다
    flavor = TranslationValidationContext.from_source(
        "<<夢>> of <<未知>>", lang_tgt="ja", check_replaced_terms=False
    )
    assert validate_translation_output("未知なるカダスを夢に求めて", flavor)


def test_line_breaks_must_be_kept():
    ctx = TranslationValidationContext.from_source(
        "Hunter.\n<b>Forced</b> - After it attacks: Draw 1 card."
    )
    assert validate_translation_output(
        "사냥꾼.\n<b>강제</b> - 이 적이 공격한 후: 카드를 1장 뽑습니다.\n", ctx
    )
    with pytest.raises(ModelRetry, match="Line count mismatch"):
        validate_translation_output(
            "사냥꾼. <b>강제</b> - 이 적이 공격한 후: 카드를 1장 뽑습니다.", ctx
        )


def test_latin_glued_to_target_script():
    ctx = TranslationValidationContext.from_source("- Ambrose Bierce, VIP Room, Act 2a")
    assert validate_translation_output("- 앰브로즈 비어스, VIP실, 막 2a로", ctx)
    for bad in ("- 앰brose 비어스, VIP실, 막 2a로", "이such 방식으로", "revenant가 모습을"):
        with pytest.raises(ModelRetry, match="glued"):
            validate_translation_output(bad, ctx)


def test_split_or_merged_html_tags_pass():
    """Tag counts may change with target-language word order; only tag types are checked."""
    ctx = TranslationValidationContext.from_source("<b>Bold</b> and <b>strong</b>.")
    validate_translation_output(TranslationOutput(translated_text="<b>볼드하고 강한</b>."), ctx)

    ctx = TranslationValidationContext.from_source(
        "<i>Little did you understand what the music was for.</i>"
    )
    validate_translation_output(
        TranslationOutput(
            translated_text="<i>음악이 무엇을 위한 것이었는지</i> 당신은 <i>알지 못했다.</i>"
        ),
        ctx,
    )


def test_tags_added_to_plain_line_or_nested_raise_model_retry():
    """2026-12-09 Dark Matter: a bolded keyword line, an italic span opened inside an italic paragraph."""
    ctx = TranslationValidationContext.from_source("Peril. Hidden.\n<b>Revelation</b> - Add this card to your hand.")
    with pytest.raises(ModelRetry, match="line 1: <b>"):
        validate_translation_output("<b>위험</b>. 숨김.\n<b>폭로</b> - 이 카드를 손에 듭니다.", ctx)
    validate_translation_output("위험. 숨김.\n<b>폭로</b> - 이 카드를 손에 듭니다.", ctx)

    ctx = TranslationValidationContext.from_source("<i>You know what it is. This is the Boogeyman.</i>")
    with pytest.raises(ModelRetry, match="inside the same tag"):
        validate_translation_output("<i>당신은 압니다. 이것이 바로 <i>부기맨</i>입니다.</i>", ctx)


def test_br_without_source_br_becomes_line_break():
    """2026-12-09 Gemma 4 wrote <br> for line breaks; fixed before the line-count check instead of a retry."""
    ctx = TranslationValidationContext.from_source("Line one.\nLine two.")
    out = validate_translation_output(TranslationOutput(translated_text="첫 줄. <br/> 둘째 줄.", reasoning="r"), ctx)
    assert out.translated_text == "첫 줄.\n둘째 줄." and out.reasoning == "r"
    ctx = TranslationValidationContext.from_source("Line one.<br>Line two.")
    assert validate_translation_output("첫 줄.<br>둘째 줄.", ctx).translated_text == "첫 줄.<br>둘째 줄."


def test_unbalanced_tags_and_unpaired_quotes_raise_model_retry():
    # 2026-12-16 Curtain Call 03048, 03044: 줄 끝에 남은 </b>, 따옴표 없는 원문 끝에 붙은 ”
    src = "<b>Forced</b> - At the end of the round: Place 1 horror.\n<b>Objective</b> - If each investigator has resigned, advance."
    ctx = TranslationValidationContext.from_source(src)
    good = "<b>강제</b> - 라운드 끝에: 공포를 1개 놓습니다.\n<b>목표</b> - 모든 조사자가 후퇴했다면, 진행합니다."
    assert validate_translation_output(TranslationOutput(translated_text=good), ctx)
    with pytest.raises(ModelRetry, match="Unbalanced tags"):
        validate_translation_output(TranslationOutput(translated_text=good + "</b>"), ctx)
    ctx = TranslationValidationContext.from_source("Spawn it in the Theatre.")
    with pytest.raises(ModelRetry, match="Unpaired quotation marks"):
        validate_translation_output(TranslationOutput(translated_text="그 적을 공연장에 출현시킵니다.”"), ctx)
    # 원문에 큰따옴표가 있으면 따옴표 짝은 보지 않는다(여러 문단 인용은 문단마다 여는 따옴표만 둔다)
    ctx = TranslationValidationContext.from_source('"It came from below.')
    assert validate_translation_output(TranslationOutput(translated_text="“그것은 아래에서 왔다."), ctx)


def test_blank_lines_without_source_blank_lines_are_dropped():
    # 2026-12-18 Gemma 4: 두 문단 원문에 빈 줄을 넣어 줄 수 검사에 걸렸다
    ctx = TranslationValidationContext.from_source("First paragraph.\nSecond paragraph.")
    out = validate_translation_output(TranslationOutput(translated_text="첫 문단.\n\n둘째 문단."), ctx)
    assert out.translated_text == "첫 문단.\n둘째 문단."
    ctx = TranslationValidationContext.from_source("First.\n\nSecond.")  # 원문에 빈 줄이 있으면 그대로 둔다
    assert validate_translation_output(TranslationOutput(translated_text="첫째.\n\n둘째."), ctx).translated_text == "첫째.\n\n둘째."
