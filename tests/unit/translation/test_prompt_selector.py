"""Unit tests for the Tier 2 PromptSelector (Decision 2 questions + code rules) and its client."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from src.core.types import RAGContext, RAGEntry
from src.translation.prompt.features import detect_source_features
from src.translation.prompt.fragments import FragmentRegistry
from src.translation.prompt.selector import (
    DecisionClient,
    PromptSelector,
    apply_code_rules,
    should_fast_path_skip,
)

LOGIC = "tier2_logic_and_modifiers"
TM_GUARD = "tier2_tm_partial_overlap_guard"
CHAOS = "tier2_chaos_skill_test_idiom"
DIALOGUE = "tier2_dialogue_voice"
RULE_STYLE = "tier2_rule_style_in_story"


class FakeClient:
    """질문 id의 조각 이름으로 확률을 돌려준다(없으면 0). 받은 요청을 기록한다."""

    def __init__(self, probs: dict[str, float]) -> None:
        self.probs = probs
        self.calls: list[tuple[dict, dict[str, str]]] = []

    def ask(self, input_text: str, questions: dict[str, str]) -> tuple[dict[str, float], dict]:
        self.calls.append((json.loads(input_text), questions))
        answers = {qid: self.probs.get(qid.split("__")[0], 0.0) for qid in questions}
        return answers, {"model": "fake", "input": 10, "cost": 0.0}


@pytest.fixture(scope="module")
def registry() -> FragmentRegistry:
    return FragmentRegistry(Path("markdown_and_prompt"), game_id="ahlcg")


def _select(registry, client, text, text_type, rag=None):
    rag = rag or RAGContext()
    features = detect_source_features(text, text_type=text_type, rag=rag)
    return PromptSelector(registry, client).select(
        text, text_type=text_type, features=features, rag=rag
    )


def test_fast_path_skips_names_and_period_separated_keywords():
    assert should_fast_path_skip("Roland Banks", "name") is True
    assert should_fast_path_skip("Fast. Hunter. Retaliate.", "keywords") is True
    assert should_fast_path_skip("Humanoid. Monster. Elite.", "traits") is True
    assert (
        should_fast_path_skip(
            "Forced - After you fail a skill test by 2 or more: Take 1 horror.",
            "rules",
        )
        is False
    )


def test_every_tier2_fragment_has_questions(registry):
    tier2 = [f for f in registry._fragments.values() if f.tier == 2]
    assert len(tier2) == 6
    assert all(f.questions for f in tier2)
    assert set(registry.get(DIALOGUE).questions) == {
        "question_quote",
        "question_speaker",
        "question_speech",
    }


def test_asks_candidate_questions_with_english_state(registry):
    client = FakeClient({CHAOS: 0.9})
    text = "Test [willpower] (3). If you fail, take 1 horror."
    selection = _select(registry, client, text, "rules")

    state, questions = client.calls[0]
    assert state == {
        "game": "Arkham Horror: The Card Game",
        "text_kind": "rules text printed on a card",
        "source_text": text,
    }
    # 규칙 문장 후보: 대사, 논리, 능력 테스트(TM이 없어 TM 겹침은 빠진다)
    assert {qid.split("__")[0] for qid in questions} == {DIALOGUE, LOGIC, CHAOS}
    assert "tier2_chaos_skill_test_idiom__question_test" in questions
    # 능력 테스트는 확률로, 논리는 규칙 문장의 If로 켠다. 후보 순서(priority)를 따른다
    assert selection.selected_fragments == [LOGIC, CHAOS]
    assert selection.answers["tier2_chaos_skill_test_idiom__question_test"] == 0.9
    assert selection.usage == [{"model": "fake", "input": 10, "cost": 0.0}]


def test_undecided_turns_on_and_clear_no_turns_off(registry):
    text = "The wind howls through the broken windows of the old manor."
    on = _select(registry, FakeClient({"tier2_sensory_localization": 0.31}), text, "flavor")
    off = _select(registry, FakeClient({"tier2_sensory_localization": 0.3}), text, "flavor")
    assert "tier2_sensory_localization" in on.selected_fragments
    assert off.selected_fragments == []


def test_tm_examples_go_into_state(registry):
    client = FakeClient({TM_GUARD: 0.8})
    rag = RAGContext(tm=[RAGEntry(source="Discover 1 clue at your location.", translation="x")])
    text = "Discover 2 clues at your location."
    selection = _select(registry, client, text, "rules", rag)
    state, _ = client.calls[0]
    assert state["translation_memory_examples"] == ["Discover 1 clue at your location."]
    assert TM_GUARD in selection.selected_fragments


def test_code_rules():
    # 논리: 스토리에서 끄고, 규칙 문장의 If에서 켠다
    assert apply_code_rules([LOGIC, RULE_STYLE], "If you win...", "story", []) == [RULE_STYLE]
    assert apply_code_rules([], "If you are engaged, draw 1 card.", "rules", []) == [LOGIC]
    assert apply_code_rules([], "Draw 1 card.", "rules", []) == []
    # TM 겹침: TM 예문과 단어 일치율이 0.10 미만이면 끈다
    far = ["Totally unrelated narrative about the ocean"]
    assert apply_code_rules([TM_GUARD], "Draw 1 card.", "rules", far) == []
    near = ["Draw 2 cards."]
    assert apply_code_rules([TM_GUARD], "Draw 1 card.", "rules", near) == [TM_GUARD]


def test_no_client_selects_nothing(registry):
    assert _select(registry, None, "If you fail, take 1 damage.", "rules").selected_fragments == []


def test_fragment_without_questions_fails(registry):
    frag = registry.get(LOGIC)
    saved = frag.questions
    frag.questions = {}
    try:
        with pytest.raises(ValueError, match=LOGIC):
            _select(registry, FakeClient({}), "Draw 1 card, then discard 1 card.", "rules")
    finally:
        frag.questions = saved


def _client(handler) -> DecisionClient:
    return DecisionClient(
        httpx.Client(transport=httpx.MockTransport(handler)),
        model_id="gemini-decision-2",
        api_key="k",
        price_per_mtok_input=0.10,
    )


def test_decision_client_request_and_usage(monkeypatch):
    monkeypatch.setattr("src.translation.prompt.selector.time.sleep", lambda _s: None)
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        assert request.headers["x-goog-api-key"] == "k"
        if len(seen) == 1:
            return httpx.Response(429, json={"error": "slow down"})
        return httpx.Response(
            200,
            json={"answers": {"a__q": {"noul": 0.8}}, "usage": {"total_input_tokens": 2000}},
        )

    answers, usage = _client(handler).ask("{}", {"a__q": "Is it?"})
    assert answers == {"a__q": 0.8}
    assert seen[-1] == {
        "model": "gemini-decision-2",
        "input": "{}",
        "questions": {"a__q": {"type": "noul", "instructions": "Is it?"}},
    }
    assert len(seen) == 2  # 429 뒤 다시 보냈다
    assert usage["input"] == 2000 and usage["cost"] == pytest.approx(0.0002)


def test_decision_client_raises_on_client_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "bad question id"})

    with pytest.raises(httpx.HTTPStatusError):
        _client(handler).ask("{}", {"a.q": "Is it?"})
