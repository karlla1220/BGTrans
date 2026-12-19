import pytest

from games.ahlcg.adapters.proper_noun_proposals import (
    apply_proposal,
    components,
    make_groups,
    needs_proposal,
    parse_response,
    seed_curation,
)
from src.data_generation.keywords import CURATED_FLAG, approve_certain


def _pn(src, ko=None, **meta):
    tr = {"en": src, **({"ko": ko} if ko else {})}
    return {
        "id": f"id-{src}",
        "source_lang": "en",
        "source_text": src,
        "translations": tr,
        "metadata": meta,
    }


def test_seed_adds_only_missing_and_keeps_existing():
    gen = [_pn("Arkham", "아컴"), _pn("Julia Stern"), _pn("Crossfire")]
    existing = [
        {**_pn("Crossfire"), "translations": {"en": "Crossfire", "ko": ["십자포화", CURATED_FLAG]}}
    ]
    out = seed_curation(gen, existing, "ko")
    assert [x["source_text"] for x in out] == ["Crossfire", "Julia Stern"]
    assert out[0]["translations"]["ko"] == ["십자포화", CURATED_FLAG]
    assert not needs_proposal(out[0], "ko") and needs_proposal(out[1], "ko")


def test_groups_by_pack_and_split():
    items = [_pn(f"N{i:03d}", pack_code="cob", category="card_name") for i in range(150)]
    items.append(_pn("Set", category="encounter_sets"))
    groups = make_groups(items)
    assert [k for k, _ in groups] == ["meta:encounter_sets", "pack:cob#1", "pack:cob#2"]
    assert [len(xs) for _, xs in groups] == [1, 100, 50]


def test_components_longest_and_not_self():
    known = {"Julia Stern": "줄리아 스턴", "Julia": "줄리아", "Fate": "운명", "the": "그"}
    assert components("The Fate of Julia Stern", known) == {
        "Julia Stern": "줄리아 스턴",
        "Fate": "운명",
    }
    assert components("Julia Stern", known) == {"Julia": "줄리아"}  # 이름 자체는 빼고 부분은 남긴다


def test_parse_requires_every_name():
    good = '{"items": [{"name": "A", "best": "가", "confidence": "certain", "candidates": []}]}'
    props, missing = parse_response(good, ["A", "B"])
    assert props["A"]["best"] == "가" and missing == ["B"]
    with pytest.raises(ValueError):
        parse_response(good, ["B"])  # 묻지 않은 이름
    with pytest.raises(ValueError):
        parse_response(good.replace("certain", "maybe"), ["A"])


def test_apply_then_approve_certain():
    a = apply_proposal(
        _pn("A"), "ko", {"best": "가", "confidence": "certain", "candidates": [{"term": "가"}]}, "m"
    )
    b = apply_proposal(_pn("B"), "ko", {"best": "나", "confidence": "ambiguous",
                                        "candidates": [{"term": "나"}, {"term": "너"}]}, "m")  # fmt: skip
    data = [a, b]
    assert approve_certain(data, "ko") == [("A", "가")]
    assert data[0]["translations"]["ko"] == ["가", CURATED_FLAG]
    assert data[1]["translations"]["ko"] == ["나", "너"]


def test_review_lowers_component_mismatch_and_duplicates():
    from games.ahlcg.adapters.proper_noun_proposals import review

    def gen(src, best):
        return apply_proposal(
            _pn(src),
            "ko",
            {"best": best, "confidence": "certain", "candidates": [{"term": best}]},
            "m",
        )

    items = [gen("Drive Off the Mi-Go", "미 고 격퇴"), gen("Zealot", "광신도"), gen("Cultists", "광신도"),
             gen("Arkham Streets", "아컴 거리")]  # fmt: skip
    mats = {"id-Drive Off the Mi-Go": {"established_components": {"Mi-Go": "미고"}},
            "id-Arkham Streets": {"recurring_name_parts": {"Arkham": "아컴"}}}  # fmt: skip
    assert review(items, "ko", mats, {"Mi-Go Incursion": "미고의 침공"}) == 3
    conf = {x["source_text"]: x["metadata"]["generated"]["ko"]["confidence"] for x in items}
    assert conf == {"Drive Off the Mi-Go": "ambiguous", "Zealot": "ambiguous", "Cultists": "ambiguous",
                    "Arkham Streets": "certain"}  # fmt: skip
