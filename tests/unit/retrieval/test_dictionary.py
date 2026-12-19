
"""E1(표제어 열 매칭)과 E3(템플릿 매칭)의 단위 테스트. DB 없이 행 목록으로 사전을 만든다."""

from __future__ import annotations

import re

import pytest

from src.retrieval.dictionary import (
    build_dictionary,
    dictionary_head,
    match_dictionary,
    match_templates,
    template_pattern,
)
from src.retrieval.normalize import (
    TEMPLATE_RX,
    lemma_keys,
    norm_tokens,
    snowball_key,
    suffix_key,
)


def row(gid: str, cls: str, src: str) -> dict:
    return {
        "id": gid,
        "cls": cls,
        "source_text": src,
        "lemma_key": lemma_keys(src, snowball_key),
        "lemma_key_suffix": lemma_keys(src, suffix_key),
        "is_template": bool(TEMPLATE_RX.search(src)),
    }


ROWS = [
    row("gp", "proper_noun", "Ghoul Priest"),
    row("pr", "proper_noun", "Priest"),
    row("dr", "proper_noun", "Dr. Henry Armitage"),
    row("hn", "keyword", "Hunter"),
    row("dw", "game_term", "Draw"),
    row("in", "game_term", "Investigator"),
    row("dd", "game_term", "Deal X damage"),
    row("fg", "game_term", "Fight [...]"),
    row("ds", "game_term", "Discard..."),
]


def ids(hits) -> list[str]:
    return [h.id for h in hits]


def test_inflected_forms_match_through_either_key_space():
    d = build_dictionary(ROWS)
    assert "dw" in ids(match_dictionary("You are Drawing 2 cards.", d))
    assert "in" in ids(match_dictionary("Each investigators may move.", d))
    # Snowball은 접미사 규칙이 못 잡는 굴절형도 잡는다(investigation -> investig)
    assert "in" in ids(match_dictionary("Investigation begins.", d))
    only_suffix = build_dictionary(ROWS, ("suffix",))
    assert "in" not in ids(match_dictionary("Investigation begins.", only_suffix))


def test_longest_match_drops_contained_hits_only_when_asked():
    d = build_dictionary(ROWS)
    text = "The Ghoul Priest waits."
    assert ids(match_dictionary(text, d)) == ["gp"]
    assert set(ids(match_dictionary(text, d, drop_contained=False))) == {"gp", "pr"}
    # 따로 나오는 짧은 용어는 남는다
    assert set(ids(match_dictionary("A Priest meets the Ghoul Priest.", d))) == {"gp", "pr"}


def test_hits_are_ordered_by_length_then_position_and_deterministic():
    d = build_dictionary(ROWS)
    hits = match_dictionary("Hunter and Dr. Henry Armitage draw.", d)
    assert ids(hits) == ["dr", "hn", "dw"]
    assert [h.length for h in hits] == [3, 1, 1]
    assert match_dictionary("Hunter and Dr. Henry Armitage draw.", d) == hits


def test_template_matching():
    d = build_dictionary(ROWS)
    assert ids(match_templates("Deal 3 damage to it.", d)) == ["dd"]
    assert ids(match_templates("Fight the Ghoul Priest.", d)) == ["fg"]
    assert ids(match_templates("Discard all of them.", d)) == [
        "ds"
    ]  # 끝이 ...면 뒤 경계를 두지 않는다
    assert ids(match_templates("Nothing here.", d)) == []
    pat, prefix = template_pattern("Discard...")
    assert prefix and pat == "discard"


def test_templates_are_not_in_the_e1_index():
    d = build_dictionary(ROWS)
    assert "dd" not in ids(match_dictionary("Deal X damage", d))


def test_dictionary_head_orders_templates_first_per_class():
    d = build_dictionary(ROWS)
    e3, e1 = dictionary_head("Deal 2 damage. Draw a card.", d, "game_term")
    assert e3 == ["dd"] and e1 == ["dw"]


def test_key_recompute_is_stable():
    assert snowball_key(norm_tokens("Drawing cards")) == ("draw", "card")
    assert suffix_key(norm_tokens("Drawing cards")) == ("draw", "card")
    assert lemma_keys("Deal X damage", snowball_key) == []


def test_missing_key_column_fails_loudly():
    bad = {k: v for k, v in ROWS[0].items() if k != "lemma_key"}
    with pytest.raises(KeyError):
        build_dictionary([bad])


def test_plus_x_template_takes_numbers_only():
    pat, _ = template_pattern("+X fight")
    assert re.search(pat, "sadie sheldon gets 1 fight for each damage")
    assert re.search(pat, "gets x fight")
    assert not re.search(pat, "you may choose to fight the enemy")
