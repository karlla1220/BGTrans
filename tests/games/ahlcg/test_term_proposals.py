from games.ahlcg.adapters.term_proposals import (
    Sources,
    apply_proposal,
    build_bundle,
    build_user_message,
    collect_confirmed,
    collect_used_terms,
    collisions,
    parse_response,
    render_system,
    unknown_traits,
)


def pair(code, field, en, ko=None, status="translated", type_code="enemy"):
    return {"source": "arkhamdb_card", "key": code, "field": field, "en": en,
            "translations": {"ko": ko} if ko else {}, "status": {"ko": status if ko else "missing"},
            "metadata": {"type_code": type_code}}  # fmt: skip


def sources(**kw):
    base = dict(
        pairs=[pair("1", "name", "Hungry Thing", "굶주린 것"), pair("1", "text", "Predator. Hunter.\nIt bites."),
               pair("2", "name", "Blob", "덩어리"), pair("2", "traits", "Monster. Oozified.", "괴물. Oozified.")],
        tm=[{"source_text": "Each enemy with the predator keyword moves.", "translations": {"ko": "포식 적이 이동합니다."}}],
        rulebook_en={"Hunter": "Hunter is a keyword ability."},
        campaign_rules=[("cob/core.json", "", "Predator is a keyword ability. It deals 1 damage.")],
        used_terms={"사냥꾼": "Hunter", "위기": "Hazard"},
        confirmed={"Hunter": "사냥꾼", "Fast": "신속"},
    )  # fmt: skip
    base.update(kw)
    return Sources(**base)


def test_used_terms_take_selected_value_and_skip_copies():
    items = [{"source_text": "Hazard", "translations": {"ko": ["위기", "Hazard", "__CURATED__"]}},
             {"source_text": "Ooze", "translations": {"ko": "Ooze"}},
             {"source_text": "Hunter", "translations": {"ko": "사냥꾼"}}]  # fmt: skip
    assert collect_used_terms("ko", [items]) == {"위기": "Hazard", "사냥꾼": "Hunter"}
    assert collect_confirmed("ko", items) == {"Hazard": "위기", "Hunter": "사냥꾼"}


def test_bundle_collects_rules_cards_tm_for_keyword():
    b = build_bundle("Predator", "keyword", sources(), "ko")
    assert any("Predator is a keyword" in r for r in b.rules)
    assert [c["code"] for c in b.cards] == ["1"]
    assert b.tm and "predator" in b.tm[0]["en"]


def test_bundle_for_trait_uses_traits_line():
    b = build_bundle("Oozified", "trait", sources(), "ko")
    assert [c["code"] for c in b.cards] == ["2"]


def test_system_prompt_is_stable_and_term_free(tmp_path):
    prof = tmp_path / "profile.json"
    prof.write_text('{"game_name": "G", "genre_tone": "horror", "default_register": "dry"}', encoding="utf-8")
    src = sources()
    s1 = render_system(prof, src, "Korean")
    s2 = render_system(prof, sources(used_terms=dict(reversed(list(src.used_terms.items())))), "Korean")
    assert s1 == s2  # 입력 순서가 달라도 같다(캐시 접두부 고정)
    assert "위기 (Hazard)" in s1 and "Hunter → '사냥꾼'" in s1 and "Predator" not in s1
    user = build_user_message(build_bundle("Predator", "keyword", src, "ko"), "Korean")
    assert "'Predator'" in user and "Predator is a keyword" in user


def test_apply_proposal_orders_collisions_last_and_keeps_curated():
    prop = parse_response('```json\n{"best": "위기", "candidates": [{"term": "위기"}, {"term": "위험"}]}\n```')
    item = {"source_text": "Peril", "translations": {"en": "Peril"}}
    out = apply_proposal(item, "ko", prop, "m", {"위기": "Hazard"})
    assert out["translations"]["ko"] == ["위험", "위기"]
    assert out["metadata"]["generated"]["ko"]["collisions"] == {"위기": "Hazard"}
    cur = {"source_text": "X", "translations": {"ko": ["가", "__CURATED__"]}}
    assert apply_proposal(cur, "ko", prop, "m", {}) == cur
    assert collisions(["사냥꾼"], {"사냥꾼": "Hunter"}, "Hunter") == {}


def test_proper_noun_overlap_is_recorded_but_not_reordered():
    prop = {"best": "늪지대", "candidates": [{"term": "늪지대"}, {"term": "늪"}]}
    out = apply_proposal({"source_text": "Bayou", "translations": {}}, "ko", prop, "m", {}, {"늪지대": "The Bayou"})
    assert out["translations"]["ko"] == ["늪지대", "늪"]
    assert out["metadata"]["generated"]["ko"]["proper_noun_overlap"] == {"늪지대": "The Bayou"}
    same = apply_proposal({"source_text": "Cosmos", "translations": {}}, "ko",
                          {"best": "우주", "candidates": []}, "m", {}, {"우주": "Cosmos"})  # fmt: skip
    assert same["metadata"]["generated"]["ko"]["proper_noun_overlap"] == {}  # 같은 영어 이름은 겹침이 아니다


def test_card_bundle_gives_types_and_mentions_for_new_terms():
    cards = [
        {"code": "a", "name": "Cargo Hold", "type_code": "location", "traits": "Ship. Tatterdemalion.", "text": "x"},
        {"code": "b", "name": "Engine Room", "type_code": "location", "traits": "Tatterdemalion."},
        {"code": "c", "name": "Escape", "type_code": "act", "text": "<b>Resign.</b> Return to the Tatterdemalion.",
         "flavor": "Each [[Tatterdemalion]] location shakes."},
    ]  # fmt: skip
    b = build_bundle("Tatterdemalion", "trait", sources(cards=cards), "ko")
    assert b.card_types == {"location": 2}
    assert [c["code"] for c in b.cards] == ["a", "b"]
    assert b.mentions == ["Resign. Return to the Tatterdemalion."]  # 태그와 [[특성]] 표시는 빼고
    assert '"card_types"' in build_user_message(b, "Korean")


def test_unknown_traits_skip_known_case_insensitively():
    cards = [{"traits": "Monster. Alien."}, {"traits": "ship."}, {}]
    assert unknown_traits(cards, ["monster", "Ship"]) == ["Alien"]
