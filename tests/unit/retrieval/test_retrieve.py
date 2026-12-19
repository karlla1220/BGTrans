"""`retrieve(text, text_type, metadata) -> RAGContext`의 단위 테스트.

`tests/unit/store`의 가짜 raw 데이터(용어 5개, TM 6행)로 작은 LanceDB를 만들어 끝까지 돌린다.
평가 사본과 공용 DB는 쓰지 않는다.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src.core.types import RAGContext
from src.retrieval.normalize import query_clauses
from src.retrieval.retrieve import (
    MissingQueryVectors,
    QueryVectors,
    RetrieveSettings,
    cached_vectors,
    drop_subsumed,
    inside_literal_drop,
    open_retriever,
    rule_text,
    scored_pool,
)
from src.store.product_tm import manual_items

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "store_fixture", ROOT / "tests" / "unit" / "store" / "test_lancedb_store.py"
)
store_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(store_fixture)

PN1, PN2, PN3, KW1, GT1, GT2 = (
    store_fixture.PN1,
    store_fixture.PN2,
    store_fixture.PN3,
    store_fixture.KW1,
    store_fixture.GT1,
    store_fixture.GT2,
)
T1, T2, T5 = store_fixture.T1, store_fixture.T2, store_fixture.T5
TEXT = "Calvin Wright and the Ghoul Priest wait. Deal 3 damage; the Hunter will Draw."
TOKEN, DENSE = store_fixture.TOKEN, store_fixture.DENSE
TERMS_ONLY = {"tm_channels": ("terms",), "rules_top": 0, "tm_clause_depth": 0}


@pytest.fixture(scope="module")
def store_uri(tmp_path_factory) -> str:
    data_dir = tmp_path_factory.mktemp("retrieve_data")
    cur = store_fixture.make_inputs(data_dir)
    assert store_fixture.build.main(store_fixture.build_args(data_dir, cur, "--skip-hash")) == 0
    return str(data_dir / "lancedb" / "ko")


def vectors_for(text: str) -> QueryVectors:
    rng = np.random.default_rng(len(text))
    dense = rng.random(DENSE).astype(np.float32)
    clauses = rng.random((len(query_clauses(text)), DENSE)).astype(np.float32)
    return QueryVectors(
        tokens=rng.random((6, TOKEN)).astype(np.float16),
        dense=dense / np.linalg.norm(dense),
        clauses=clauses / np.linalg.norm(clauses, axis=1, keepdims=True),
    )


def ids_of(entries) -> list[str]:
    return [e.raw["id"] for e in entries]


def test_dictionary_mode_returns_only_dictionary_hits_and_tm(store_uri):
    r = open_retriever(RetrieveSettings(mode="dictionary", **TERMS_ONLY), store_uri=store_uri)
    ctx = r.retrieve(TEXT, "rules")
    assert isinstance(ctx, RAGContext)
    assert set(ids_of(ctx.proper_nouns)) == {PN1, PN2}
    assert ids_of(ctx.keywords) == [KW1]
    assert set(ids_of(ctx.game_terms)) == {GT1, GT2}  # 템플릿(E3)과 Draw(E1)
    assert all(e.raw["origin"] == "dictionary" for e in ctx.proper_nouns)
    assert ctx.proper_nouns[0].translation in {"캘빈 라이트", "구울 사제"}
    # 두 고유명사를 각각 가진 TM이 고유명사 몫으로 들어온다
    assert {(e.raw["id"], e.raw["slot"], tuple(e.raw["elements"])) for e in ctx.tm} >= {
        (T1, "quota", (f"proper_noun:{PN1}",)),
        (T2, "quota", (f"proper_noun:{PN2}",)),
    }
    every = ctx.proper_nouns + ctx.keywords + ctx.game_terms + ctx.tm
    assert sorted(ctx.used_ids) == sorted(ids_of(every))


def test_tm_excludes_eval_rows_and_exclude_ids(store_uri):
    r = open_retriever(RetrieveSettings(mode="dictionary", **TERMS_ONLY), store_uri=store_uri)
    only_t2 = r.retrieve(TEXT, "story", {"exclude_ids": [T1]})
    assert ids_of(only_t2.tm) == [T2]
    also = r.retrieve(TEXT, "story", exclude_ids=[T1, T2])
    assert also.tm == []
    # 평가 쿼리 행은 필터가 항상 뺀다(쿼리와 같은 항목이 되돌아오지 않는다)
    assert store_fixture.Q1 not in ids_of(r.retrieve(TEXT, "story").tm)


def test_cross_encoder_mode_fills_pool_from_scores(store_uri):
    text = "A sentence with no term hits."
    no_threshold = {"proper_noun": None, "keyword": None, "game_term": None}
    r = open_retriever(
        RetrieveSettings(mode="cross_encoder", pool_min_z=no_threshold),
        store_uri=store_uri,
        vectors=cached_vectors({text: vectors_for(text)}),
    )
    ctx = r.retrieve(text, "rules")
    # 사전 적중이 없어도 점수 순위가 클래스별 풀을 채운다(문턱 없이, 용어가 6개뿐이라 전부 들어온다)
    assert set(ids_of(ctx.proper_nouns)) == {PN1, PN2, PN3}
    assert set(ids_of(ctx.game_terms)) == {GT1, GT2}
    assert all(e.raw["origin"] == "ranked" for e in ctx.proper_nouns)


def test_default_settings_use_three_tm_channels(store_uri):
    s = RetrieveSettings()
    assert s.tm_channels == ("terms", "bm25", "dense") and s.tm_tiebreak == "bm25"
    assert (s.tm_quota_max, s.tm_general_max) == (6, 14)
    r = open_retriever(s, store_uri=store_uri, vectors=vectors_for)
    tm = r.retrieve(TEXT, "rules").tm
    manual_id = manual_items([{"en": store_fixture.MANUAL_EN}])[0]["id"]
    # 검색 대상 TM 5행(카드 3, 규칙 짝 1, 손으로 쓴 예문 1)이 모두 후보다
    assert {e.raw["id"] for e in tm} == {T1, T2, T5, store_fixture.R1, manual_id}
    assert all(e.raw["slot"] in ("quota", "general") for e in tm)


def test_pattern_and_proper_noun_slots(store_uri):
    s = RetrieveSettings(
        mode="dictionary",
        tm_channels=("terms", "bm25"),
        tm_general_max=0,
        rules_top=0,
        tm_clause_depth=0,
    )
    r = open_retriever(s, store_uri=store_uri)
    ctx = r.retrieve("Deal 1 damage to Calvin Wright.", "rules")
    taken = {e.raw["id"]: e.raw["elements"] for e in ctx.tm}
    assert "pattern:deal_dmg" in taken[T5]  # 문형 deal_dmg를 가진 TM(요소별 BM25로 모은 후보)
    assert f"proper_noun:{PN1}" in taken[T1]
    assert all(e.raw["slot"] == "quota" for e in ctx.tm)  # 일반 자리 0이면 몫만
    assert ctx.tm_report["quota"]["pattern:deal_dmg"] == T5 and ctx.tm_report["over_cap"] == []
    # 걸린 문형의 번역 틀(사양 파일의 형태별 짝, 대상 언어 note)
    pat = {e.raw["id"]: e for e in ctx.patterns}
    assert pat["deal_dmg"].raw["patterns"] == ["Deal N damage to X ⇒ X에게 피해를 N 줍니다"]
    assert pat["deal_dmg"].source == "Deal N damage to X" and pat["deal_dmg"].raw["note"] is None


def test_tm_term_classes_control_which_terms_gather_tm(store_uri):
    kw_only = RetrieveSettings(
        mode="dictionary",
        tm_tiebreak="none",
        tm_term_classes=("keyword",),
        tm_quota_max=0,
        **TERMS_ONLY,
    )
    r = open_retriever(kw_only, store_uri=store_uri)
    # 몫 없이 문장 단위 경로만 본다. 가짜 TM에서 키워드 Hunter를 가진 행은 T2뿐(T1은 Hunter가 없다)
    assert ids_of(r.retrieve(TEXT, "rules").tm) == [T2]


def test_missing_vectors_fail_loudly_instead_of_degrading(store_uri):
    with pytest.raises(MissingQueryVectors):
        open_retriever(RetrieveSettings(mode="cross_encoder"), store_uri=store_uri)
    with pytest.raises(MissingQueryVectors):  # TM dense 경로도 질의 벡터가 있어야 한다
        open_retriever(RetrieveSettings(mode="dictionary"), store_uri=store_uri)
    with pytest.raises(MissingQueryVectors):  # 규칙 설명 검색도 질의 벡터가 있어야 한다
        open_retriever(
            RetrieveSettings(mode="dictionary", **TERMS_ONLY | {"rules_top": 3}),
            store_uri=store_uri,
        )
    r = open_retriever(
        RetrieveSettings(mode="cross_encoder"), store_uri=store_uri, vectors=cached_vectors({})
    )
    with pytest.raises(MissingQueryVectors):
        r.retrieve(TEXT, "rules")
    r2 = open_retriever(
        RetrieveSettings(mode="cross_encoder"),
        store_uri=store_uri,
        vectors=lambda text: QueryVectors(),
    )
    with pytest.raises(MissingQueryVectors):
        r2.retrieve(TEXT, "rules")
    tokens_only = vectors_for(TEXT).tokens
    r3 = open_retriever(
        RetrieveSettings(), store_uri=store_uri, vectors=lambda t: QueryVectors(tokens=tokens_only)
    )
    with pytest.raises(MissingQueryVectors, match="Dense"):
        r3.retrieve(TEXT, "rules")


def test_text_type_filter_is_opt_in(store_uri):
    r = open_retriever(
        RetrieveSettings(
            mode="dictionary",
            tm_filter_by_text_type=True,
            tm_channels=("terms", "bm25"),
            tm_clause_depth=0,
            rules_top=0,
        ),
        store_uri=store_uri,
    )
    # 가짜 TM의 source_key는 모두 arkhamcards_tm이라 name 필터에서는 후보가 없다
    assert r.retrieve(TEXT, "name").tm == []


def test_scored_pool_keeps_all_hits_and_caps_thresholded_fill():
    ranked = [("a", 5.0), ("b", 3.5), ("c", 2.9), ("d", 4.0)]
    assert scored_pool(["h1", "b"], ranked, extra=5, min_z=3.0) == ["h1", "b", "a", "d"]
    assert scored_pool(["h1"], ranked, extra=1, min_z=3.0) == ["h1", "a"]
    assert scored_pool([], ranked, extra=2, min_z=None) == ["a", "b"]
    assert scored_pool(["h1", "h2", "h3"], ranked, extra=0, min_z=None) == ["h1", "h2", "h3"]


def test_drop_subsumed_removes_ranked_terms_inside_dictionary_hits():
    keys = {"dmg": ["damag"], "direct": ["direct damag"], "horror": ["horror"], "x": ["engag"]}
    keys["eng"] = ["engag action", "engag"]
    # 문장에 Direct Damage가 있으면(사전 적중) 점수로 들어온 Damage는 뺀다
    assert drop_subsumed(["direct", "dmg", "horror"], keys, keep=["direct"]) == ["direct", "horror"]
    # 긴 쪽이 점수 채움이면 둘 다 추측이라 남긴다
    assert drop_subsumed(["direct", "dmg"], keys, keep=[]) == ["direct", "dmg"]
    # 사전 적중은 더 긴 사전 적중이 있어도 남긴다
    assert drop_subsumed(["dmg", "direct"], keys, keep=["dmg", "direct"]) == ["dmg", "direct"]
    # 변형 표기(engage)와 길이가 같으면 빼지 않고, 더 긴 표기(engage action)에 들어 있으면 뺀다
    assert drop_subsumed(["eng", "x"], keys, keep=["eng"]) == ["eng"]
    assert drop_subsumed(["a", "b"], {"a": ["engag"], "b": ["engag"]}, keep=["a"]) == ["a", "b"]
    # 반대 방향(사전 적중을 품은 점수 채움)은 빼지 않는다
    k2 = {"h": ["horror"], "dh": ["direct horror"]}
    assert drop_subsumed(["h", "dh"], k2, keep=["h"]) == ["h", "dh"]


def test_inside_literal_drop_removes_short_rule_inside_literal_long_term():
    keys = {"each": ["each investig"], "inv": ["investig"], "ea": ["evad action", "evad"],
            "ev": ["evad"], "mt": ["mental trauma"], "tr": ["trauma"]}  # fmt: skip
    q = "each investig s play area".split()
    # 원문에 each investigator가 있으면 설명 검색으로 들어온 Investigator는 뺀다
    assert inside_literal_drop(["inv", "each"], keys, q, ["each"]) == ["each"]
    # 짧은 쪽이 사전 적중이면(원문 다른 자리에 따로 나온다) 남긴다
    assert inside_literal_drop(["inv", "each"], keys, q, ["each", "inv"]) == ["inv", "each"]
    # 긴 쪽이 변형으로만 걸렸으면(원문에 evade action이 없다) 남긴다
    assert inside_literal_drop(["ev", "ea"], keys, "1 evad".split(), ["ea"]) == ["ev", "ea"]
    # 긴 쪽이 설명 검색으로 들어왔어도 원문에 그대로 있으면 짧은 쪽을 뺀다
    assert inside_literal_drop(["tr", "mt"], keys, "suffer 1 mental trauma".split()) == ["mt"]


def test_query_clauses():
    text = "If Wolf is at your location, it immediately attacks you. Take 1 damage."
    assert query_clauses(text) == [
        "If Wolf is at your location",
        "it immediately attacks you",
        "Take 1 damage",
    ]
    # 쉼표 나열은 자르지 않고, 괄호 안은 따로 떼며, 세 낱말 미만은 버린다
    listing = "Search for a random [[Injury]], [[Flaw]], or [[Curse]] weakness. Discard it (and resolve its effects)."
    assert query_clauses(listing) == [
        "Search for a random Injury, Flaw, or Curse weakness",
        "and resolve its effects",
    ]


def test_default_settings_search_clauses_and_cap_slots(store_uri):
    r = open_retriever(RetrieveSettings(tm_general_max=2), store_uri=store_uri, vectors=vectors_for)
    tm = r.retrieve(TEXT, "rules").tm
    general = [e for e in tm if e.raw["slot"] == "general"]
    assert len(general) <= 2  # 일반 자리 상한
    assert any(n.startswith("clause_") for e in general for n in e.raw["lists"])  # 절 목록도 후보


def test_related_rules_from_dictionary_hits_and_rule_text(store_uri):
    s = RetrieveSettings(mode="dictionary", **TERMS_ONLY)
    r = open_retriever(s, store_uri=store_uri)
    rules = r.retrieve(TEXT, "rules").rules
    # 사전에 걸린 게임 용어 Draw는 규칙 문장이 없어 영어 정의로 칸에 들어간다
    assert [(e.source, e.raw["origin"], e.raw["rule_text"]) for e in rules] == [
        ("Draw", "dictionary", "Take cards.")
    ]
    assert rule_text(
        {"metadata": {"relevant_rule_ko": "첫 문장입니다. 둘째 문장입니다. 셋째."}}, "ko"
    ) == ("첫 문장입니다. 둘째 문장입니다.")


def test_related_rules_add_description_matches_above_threshold(store_uri):
    text = "A sentence with no term hits."
    base = {"mode": "dictionary", "tm_channels": ("terms",), "tm_clause_depth": 0}
    on = open_retriever(RetrieveSettings(**base, rules_top=3, rules_min_sim=-1.0), store_uri=store_uri,
                        vectors=cached_vectors({text: vectors_for(text)}))  # fmt: skip
    off = open_retriever(RetrieveSettings(**base, rules_top=3, rules_min_sim=1.1), store_uri=store_uri,
                         vectors=cached_vectors({text: vectors_for(text)}))  # fmt: skip
    got = on.retrieve(text, "rules").rules
    assert {e.raw["origin"] for e in got} == {"rule_desc"} and 1 <= len(
        got
    ) <= 2  # 설명이 있는 게임 용어만
    assert off.retrieve(text, "rules").rules == []


def test_traits_follow_text_type_policy(store_uri):
    r = open_retriever(RetrieveSettings(mode="dictionary", **TERMS_ONLY), store_uri=store_uri)

    def got(text, text_type):
        return [(e.source, e.raw["marked"]) for e in r.retrieve(text, text_type).keywords]

    # 규칙문: 표지 있으면 확정, 표지 없이 대소문자까지 같으면 조건부, 소문자 보통 낱말은 뺀다
    assert got("Each [[Hunter]] enemy attacks.", "rules") == [("Hunter", True)]
    assert got("The Hunter waits in the dark.", "rules") == [("Hunter", False)]
    assert got("The hunter waits in the dark.", "rules") == []
    # 캠페인: 표지 있는 것만. 플레이버: 특성 칸 없음. 이름: 규칙문처럼 대소문자까지 같으면 조건부
    assert got("Each [[Hunter]] enemy attacks.", "story") == [("Hunter", True)]
    assert got("The Hunter waits in the dark.", "story") == []
    assert got("Each [[Hunter]] enemy attacks.", "flavor") == []
    assert got("The Hunter", "name") == [("Hunter", False)]
    assert got("The hunter", "name") == []


def test_icons_do_not_hit_terms(store_uri):
    r = open_retriever(RetrieveSettings(mode="dictionary", **TERMS_ONLY), store_uri=store_uri)
    # 아이콘은 번역 때 자리표시로 바뀐다. 아이콘 글자가 고유명사(Ghoul Priest)에 걸리면 안 된다
    assert PN2 in ids_of(r.retrieve("The Ghoul Priest attacks.", "rules").proper_nouns)
    assert PN2 not in ids_of(r.retrieve("The [ghoul_priest] attacks.", "rules").proper_nouns)


def test_flavor_has_no_rule_terms(store_uri):
    r = open_retriever(RetrieveSettings(mode="dictionary", **TERMS_ONLY), store_uri=store_uri)
    flavor = r.retrieve(TEXT, "flavor")
    assert flavor.game_terms == [] and flavor.rules == [] and flavor.patterns == []
    assert set(ids_of(flavor.proper_nouns)) == {PN1, PN2}
    assert r.retrieve(TEXT, "story").game_terms  # 캠페인은 지시문이 섞여 있어 남긴다
