from games.ahlcg.scripts.curation_report import proper_nouns, state

CUR = "__CURATED__"


def test_state_tells_confirmed_split_candidates_and_missing():
    item = lambda v, votes=None: {"translations": {"ko": v}, "metadata": {"votes": {"ko": votes or {}}}}  # noqa: E731
    assert state(item("조사"), "ko") == "확정"
    assert state(item(["징조", "전조", CUR]), "ko") == "확정"
    assert state(item(["징조", "전조"], {"징조": 3, "전조": 1}), "ko") == "공식 갈림"
    assert state(item(["징조", "전조"]), "ko") == "후보만"
    assert state(item(None), "ko") == "번역 없음"


def test_proper_noun_curation_fills_only_where_official_is_missing():
    gen = [{"id": "a", "translations": {"ko": "현관"}}, {"id": "b", "translations": {}}]
    cur = [{"id": "a", "translations": {"ko": ["입구", CUR]}}, {"id": "b", "translations": {"ko": ["로비", CUR]}}]
    out = proper_nouns(gen, cur, "ko")
    assert out[0]["translations"]["ko"] == "현관" and out[1]["translations"]["ko"] == ["로비", CUR]


def test_same_scope_split_only_when_one_scope_has_two_official_names():
    from games.ahlcg.scripts.curation_report import same_scope_split

    use = lambda e, p, t: {"encounter_code": e, "pack_code": p, "text": t, "n": 1}  # noqa: E731
    by_set = {"metadata": {"scoped": {"ko": [use("tmm", "tmm", "경비실"), use("fof", "fof", "보안실")]}}}
    in_set = {"metadata": {"scoped": {"ko": [use("fof", "fof", "카지노 라운지"), use("fof", "fof", "포커 테이블")]}}}
    by_pack = {"metadata": {"scoped": {"ko": [use(None, "eotp", "절박한 조사"), use("hollow", "fhvc", "필사적인 수색")]}}}
    keys = ["encounter_code", "pack_code"]
    assert not same_scope_split(by_set, "ko", keys) and not same_scope_split(by_pack, "ko", keys)
    assert same_scope_split(in_set, "ko", keys)
    assert same_scope_split(by_set, "ko", [])  # 범위를 나누지 않으면 갈린 이름은 모두 사람이 본다
