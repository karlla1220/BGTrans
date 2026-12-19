"""TM 조회의 순수 함수 단위 테스트(필터 문자열, 공유 용어 점수, 동점 처리 순서)."""

from __future__ import annotations

import pytest

from src.retrieval.tm_lookup import (
    TmPicks,
    base_filter,
    candidate_filter,
    general_tm,
    minmax,
    quota_tm,
    rank_candidates,
    rrf,
    shared_term_score,
)

PN = "11111111-1111-1111-1111-111111111111"
KW = "22222222-2222-2222-2222-222222222222"
GT = "33333333-3333-3333-3333-333333333333"


def tm_row(i: str, pn=(), kw=(), gt=()):
    return {"id": i, "pn_ids": list(pn), "kw_ids": list(kw), "gt_ids": list(gt)}


def test_filter_is_none_without_terms_and_always_excludes_eval_rows():
    assert candidate_filter({"proper_noun": [], "keyword": []}) is None
    where = candidate_filter({"proper_noun": [PN], "game_term": [GT]}, exclude_ids=["a-b"])
    assert "is_eval_query = false" in where
    assert (
        f"array_has_any(pn_ids, ['{PN}'])" in where and f"array_has_any(gt_ids, ['{GT}'])" in where
    )
    assert " OR " in where and "id NOT IN ('a-b')" in where


def test_filter_rejects_ids_that_could_break_the_query():
    with pytest.raises(ValueError):
        candidate_filter({"proper_noun": ["x' OR 1=1 --"]})


def test_source_key_filter():
    where = candidate_filter({"proper_noun": [PN]}, source_keys=["flavor", "story"])
    assert "source_key IN ('flavor', 'story')" in where


def test_shared_term_score_weights():
    row = tm_row("t", pn=[PN], kw=[KW], gt=[GT])
    q = {"proper_noun": [PN], "keyword": [KW], "game_term": [GT, "other"]}
    assert shared_term_score(row, q) == 1.0 + 0.5 + 0.25
    assert shared_term_score(row, {"proper_noun": ["x"]}) == 0.0


def test_tiebreak_only_reorders_equal_scores():
    rows = [tm_row("a", pn=[PN]), tm_row("b", pn=[PN]), tm_row("c", pn=[PN], gt=[GT])]
    q = {"proper_noun": [PN], "game_term": [GT]}
    # c는 공유 용어가 더 많아 동점 처리 점수가 낮아도 1위
    ranked = rank_candidates(rows, q, tiebreak={"a": 0.1, "b": 0.9, "c": 0.0})
    assert [i for i, _ in ranked] == ["c", "b", "a"]
    # 동점 처리가 없으면 ID 순으로 결정적
    assert [i for i, _ in rank_candidates(rows, q)] == ["c", "a", "b"]
    assert len(rank_candidates(rows, q, top=2)) == 2


def test_minmax_handles_constant_and_empty():
    assert minmax({}) == {}
    assert minmax({"a": 2.0, "b": 2.0}) == {"a": 0.0, "b": 0.0}
    assert minmax({"a": 1.0, "b": 3.0}) == {"a": 0.0, "b": 1.0}


def sel_row(i: str, pn=(), pat=(), key="text"):
    return {"id": i, "pn_ids": list(pn), "pattern_ids": list(pat), "source_key": key, "source_text": f"text {i}"}


def test_rrf_sums_over_channels():
    s = rrf({"a": ["x", "y"], "b": ["y"]}, k=0)
    assert s["y"] == 1 / 2 + 1 / 1 and s["x"] == 1.0


def test_base_filter_always_excludes_eval_rows():
    assert base_filter() == "is_eval_query = false"
    assert "id NOT IN ('t-1')" in base_filter(["t-1"], ["flavor"])


def test_quota_each_element_takes_its_own_top_and_shares_same_tm():
    rows = {i: sel_row(i) for i in "abcd"}
    lists = {"pattern:if": ["a", "b"], f"proper_noun:{PN}": ["a", "c"], "pattern:must": ["d"]}
    picks = TmPicks(rows)
    taken, over, empty = quota_tm(picks, lists, {}, max_tm=6)
    # if와 고유명사는 1위가 같아 TM a 하나를 함께 가져간다. must는 자기 1위 d
    assert taken == {"a": ["pattern:if", f"proper_noun:{PN}"], "d": ["pattern:must"]}
    assert (over, empty) == ([], [])
    assert picks.ids == ["a", "d"]


def test_quota_does_not_skip_because_another_slot_holds_the_element():
    rows = {"a": sel_row("a", pat=["if"]), "b": sel_row("b", pat=["if"])}
    picks = TmPicks(rows)
    picks.add("a")  # 다른 자리가 이미 a(if를 가짐)를 골랐어도
    taken, _, _ = quota_tm(picks, {"pattern:if": ["b", "a"]}, {}, max_tm=6)
    assert taken == {"b": ["pattern:if"]}  # if 몫은 자기 1위 b를 가져간다


def test_quota_cap_gives_rare_elements_first_and_reports_the_rest():
    rows = {i: sel_row(i) for i in "abc"}
    lists = {"pattern:if": ["a"], "pattern:heal": ["b"], f"proper_noun:{PN}": ["c"], "pattern:x_is": []}
    freq = {"pattern:if": 900, "pattern:heal": 30, f"proper_noun:{PN}": 5}
    taken, over, empty = quota_tm(TmPicks(rows), lists, freq, max_tm=2)
    assert taken == {"c": [f"proper_noun:{PN}"], "b": ["pattern:heal"]}
    assert over == ["pattern:if"] and empty == ["pattern:x_is"]


def test_picks_take_one_name_row_and_one_row_per_source_text():
    rows = {"n1": sel_row("n1", key="name"), "n2": sel_row("n2", key="back_name"), "t": sel_row("t"), "u": sel_row("u")}
    rows["u"]["source_text"] = rows["t"]["source_text"]
    picks = TmPicks(rows)
    picks.add("n1")
    picks.add("t")
    assert not picks.fits("n2") and not picks.fits("u") and picks.holder("u") == "t"


def test_general_spreads_over_lists_with_diminishing_returns():
    rows = {i: sel_row(i) for i in "abcxy"}
    lists = {"clause:0": ["a", "b", "c"], "clause:1": ["x", "y"]}
    new = general_tm(TmPicks(rows), lists, max_new=3)
    # 한 목록에서 고르면 그 목록의 기여가 반으로 줄어 두 절이 번갈아 들어온다
    assert new == ["a", "x", "b"]
    assert general_tm(TmPicks(rows), lists, max_new=0) == []
