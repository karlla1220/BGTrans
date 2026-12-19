"""블록 태그 분할: 조각만 번역하고 `<blockquote>`·`<hr>`는 제자리에 다시 끼운다."""

from __future__ import annotations

import pytest
from pydantic_ai import ModelRetry

from src.translation.models import SegmentedTranslationOutput
from src.translation.preprocess import block_segments, join_blocks, split_blocks
from src.translation.validators import TranslationValidationContext, validate_translation_output

SRC = (
    "<b>If X:</b>\n<blockquote><i>Story one.</i></blockquote>\nDeal 1 damage.\n"
    "<hr><blockquote><i>Story two.</i></blockquote>"
)


def test_split_and_join_round_trip():
    parts = split_blocks(SRC)
    segs = block_segments(parts)
    assert segs == ["<b>If X:</b>", "<i>Story one.</i>", "Deal 1 damage.", "<i>Story two.</i>"]
    assert join_blocks(parts, segs) == SRC
    assert join_blocks(parts, ["A", "B", "C", "D"]) == (
        "A\n<blockquote>B</blockquote>\nC\n<hr><blockquote>D</blockquote>"
    )


def test_text_without_block_tags_is_one_part():
    assert split_blocks("<b>Forced</b> - Deal 1 damage.") == ["<b>Forced</b> - Deal 1 damage."]


def _ctx():
    return TranslationValidationContext.from_source(SRC, block_parts=split_blocks(SRC))


def test_segments_are_joined_back_into_the_block_structure():
    out = SegmentedTranslationOutput(
        segments=["<b>X라면:</b>", "<i>이야기 하나.</i>", "피해를 1 줍니다.", "<i>이야기 둘.</i>"]
    )
    assert validate_translation_output(out, _ctx()).translated_text == (
        "<b>X라면:</b>\n<blockquote><i>이야기 하나.</i></blockquote>\n피해를 1 줍니다.\n"
        "<hr><blockquote><i>이야기 둘.</i></blockquote>"
    )


def test_wrong_segment_count_retries():
    with pytest.raises(ModelRetry, match="Segment count mismatch"):
        validate_translation_output(SegmentedTranslationOutput(segments=["하나", "둘"]), _ctx())


def test_block_tag_inside_a_segment_retries():
    out = SegmentedTranslationOutput(
        segments=["<b>X라면:</b>", "<blockquote><i>이야기.</i></blockquote>", "피해.", "<i>둘.</i>"]
    )
    with pytest.raises(ModelRetry, match="contain block tags"):
        validate_translation_output(out, _ctx())
