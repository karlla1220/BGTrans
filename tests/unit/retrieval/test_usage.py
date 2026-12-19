from src.retrieval.usage import usage_fields


def test_usage_fields_split_patterns_alternatives_and_note():
    # 화살표 조각마다 새 틀, 화살표 없는 조각은 앞 틀의 선택지, 끝의 띄어 쓴 대상 언어 괄호는 메모
    assert usage_fields(
        "Y instead. → 그 대신, Y / Y instead of X → X 대신 Y (instead를 효과 앞으로 옮긴다)"
    ) == (
        ["Y instead. ⇒ 그 대신, Y", "Y instead of X ⇒ X 대신 Y"],
        "instead를 효과 앞으로 옮긴다",
    )
    assert usage_fields("X unless Y → (Y하지 않은 한) X / Y하지 않았다면, X") == (
        ["X unless Y ⇒ (Y하지 않은 한) X / Y하지 않았다면, X"],
        None,
    )
    # 붙여 쓴 괄호와 대상 틀 자체가 괄호인 것은 메모가 아니다
    assert usage_fields("at your location → 당신이 위치한 장소에(서)") == (
        ["at your location ⇒ 당신이 위치한 장소에(서)"],
        None,
    )
    assert usage_fields("(Max once per game.) → (게임당 최대 1번.)")[1] is None
    # 번역 없는 영어 예는 틀이 아니다
    assert usage_fields("Take X horror. Heal X horror.") == ([], None)
