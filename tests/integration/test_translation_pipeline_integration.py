"""Integration tests for the 2-Tier pydantic-ai TranslationPipeline (검색은 가짜 Retriever)."""

from __future__ import annotations

import json
import unittest

from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel

from src.config.settings import get_settings, init_settings_with_defaults
from src.core.types import RAGContext, RAGEntry, TranslationResult
from src.translation.models import SegmentedTranslationOutput, TranslationOutput
from src.translation.pipeline import TranslationPipeline
from src.translation.preprocess import PreprocessConfig
from src.translation.prompt.builder import PromptBuilder
from src.translation.prompt.selector import PromptSelector
from src.translation.validators import TranslationValidationContext, attach_output_validator


def _make_preprocess_config() -> PreprocessConfig:
    return PreprocessConfig(
        icon_pattern_str=r"\[action\]|\[willpower\]",
        icon_placeholder_map={"[action]": "[ICON_0]", "[willpower]": "[ICON_1]"},
        placeholder_icon_map={"[ICON_0]": "[action]", "[ICON_1]": "[willpower]"},
        proper_nouns=[{"source_text": "Roland Banks", "translations": {"ko": "롤랑 뱅크스"}}],
        keywords=[{"source_text": "Hunter", "translations": {"ko": "사냥꾼"}}],
    )


class SpyRetriever:
    """`Retriever.retrieve`와 같은 모양의 가짜. 받은 글자를 기록한다."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def retrieve(self, text: str, text_type: str, metadata=None, *, exclude_ids=()) -> RAGContext:
        self.calls.append({"text": text, "text_type": text_type, "exclude_ids": list(exclude_ids)})
        return RAGContext(
            game_terms=[RAGEntry(source="direct damage", translation="직접 피해", score=0.95,
                                 raw={"id": "g-1"})],
            tm=[RAGEntry(source="<b>Action</b>: Deal 1 direct damage.",
                         translation="<b>행동</b>: 직접 피해를 1 줍니다.", score=0.88, raw={"id": "tm-1"})],
            used_ids=["g-1", "tm-1"],
        )  # fmt: skip


class LogicOnlyDecisionClient:
    """논리 조각 질문만 예(0.9), 나머지는 아니오. 받은 입력을 기록한다."""

    def __init__(self) -> None:
        self.inputs: list[dict] = []

    def ask(self, input_text: str, questions: dict[str, str]):
        self.inputs.append(json.loads(input_text))
        answers = {
            q: 0.9 if q.startswith("tier2_logic_and_modifiers__") else 0.0 for q in questions
        }
        return answers, {"model": "fake-decision", "input": 100, "cost": 0.00001}


class ErroringRetriever:
    def retrieve(self, *_args, **_kwargs):
        raise ValueError("forced retrieval failure")


class ErroringTranslationAgent:
    def run_sync(self, *_args, **_kwargs):
        raise RuntimeError("forced translation failure")


class TranslationPipelineIntegrationTest(unittest.TestCase):
    """End-to-end integration tests for TranslationPipeline stage flow."""

    def setUp(self) -> None:
        init_settings_with_defaults()
        self.settings = get_settings()
        self.settings.cache.pipeline.size = 0  # Disable cache by default for per-call assertions
        self.preprocess_config = _make_preprocess_config()
        self.prompt_builder = PromptBuilder(templates_dir=self.settings.paths.templates_dir)
        self.retriever = SpyRetriever()

        self.decision_client = LogicOnlyDecisionClient()
        self.prompt_selector = PromptSelector(
            registry=self.prompt_builder.registry,
            client=self.decision_client,
        )

        def _EchoAgentStub(*, prompt_components, source_text, validation_context):
            cleaned = source_text.replace("<<", "").replace(">>", "")
            return TranslationOutput(
                translated_text=f"TL::{cleaned}",
                reasoning="stub translation",
            )

        self.pipeline = TranslationPipeline(
            preprocess_config=self.preprocess_config,
            settings=self.settings,
            prompt_builder=self.prompt_builder,
            prompt_selector=self.prompt_selector,
            translation_agent=_EchoAgentStub,
            retriever=self.retriever,
        )

    def test_full_pipeline_preprocesses_retrieves_builds_and_restores(self) -> None:
        result = self.pipeline(
            source_text="[action] Roland Banks deals 1 direct damage to [[Hunter]].",
            metadata={"id": "card-01", "card_name": "Roland's .38 Special"},
            hint_type="rules",
        )

        self.assertIsInstance(result, TranslationResult)
        self.assertEqual(result.item_id, "card-01")
        # [action] restored from [ICON_0], <<롤랑 뱅크스>> stripped to 롤랑 뱅크스, [[Hunter]] -> [[사냥꾼]]
        self.assertIn("[action]", result.translated_text)
        self.assertIn("롤랑 뱅크스", result.translated_text)
        self.assertNotIn("<<", result.translated_text)
        self.assertIn("[[사냥꾼]]", result.translated_text)
        self.assertEqual(result.rag_refs["game_terms"], 1)
        self.assertEqual(result.rag_refs["tm"], 1)
        self.assertIn("tier1_icon_placeholders", result.prompt.directives)
        self.assertIn("tier1_protected_proper_nouns", result.prompt.directives)
        self.assertIn("tier1_keyword_markers", result.prompt.directives)
        self.assertIn("tier1_rag_p1_glossary", result.prompt.directives)
        self.assertIn("tier1_rag_p2_tm", result.prompt.directives)
        self.assertIn("tier2_logic_and_modifiers", result.prompt.directives)
        # 조각 선택은 대치 전 영어 원문을 묻고, 질문별 확률과 사용량을 메타데이터에 남긴다
        self.assertEqual(
            self.decision_client.inputs[0]["source_text"],
            "[action] Roland Banks deals 1 direct damage to [[Hunter]].",
        )
        self.assertEqual(
            result.metadata["tier2_answers"]["tier2_logic_and_modifiers__question"], 0.9
        )
        self.assertEqual(result.metadata["llm_usage"]["selector"][0]["model"], "fake-decision")
        # 검색은 대치 전 영어 원문으로 한다
        self.assertEqual(
            self.retriever.calls[0]["text"],
            "[action] Roland Banks deals 1 direct damage to [[Hunter]].",
        )

    def test_scoped_proper_noun_follows_item_scope_and_cache(self) -> None:
        office = {"source_text": "Security Office", "translations": {"ko": "경비실"}, "metadata": {"scoped": {"ko": [
            {"encounter_code": "tmm", "pack_code": "tmm", "text": "경비실", "n": 2},
            {"encounter_code": "fof", "pack_code": "fof", "text": "보안실", "n": 1}]}}}  # fmt: skip
        self.pipeline.preprocess_config = PreprocessConfig(
            "", {}, {}, [office], [], proper_noun_scope=("encounter_code", "pack_code")
        )
        hit = RAGEntry(source="Security Office", translation="경비실")
        self.retriever.retrieve = lambda *_a, **_k: RAGContext(proper_nouns=[hit])
        self.settings.cache.pipeline.size = 8
        text = "Enter the Security Office."
        fof = self.pipeline(text, {"card": {"encounter_code": "fof"}}, hint_type="rules")
        tmm = self.pipeline(text, {"card": {"encounter_code": "tmm"}}, hint_type="rules")
        self.assertIn("보안실", fof.translated_text)
        self.assertIn("보안실", fof.prompt.user_prompt + fof.prompt.system_prompt)
        self.assertIn("경비실", tmm.translated_text)  # 같은 원문이라도 범위가 다르면 캐시를 쓰지 않는다
        self.assertEqual(hit.translation, "경비실")  # 검색 결과는 고치지 않는다

    def test_exclude_tm_id_reaches_retriever(self) -> None:
        self.pipeline(source_text="Deal 1 damage.", hint_type="rules", exclude_tm_id="tm-9")
        self.assertEqual(self.retriever.calls[-1]["exclude_ids"], ["tm-9"])

    def test_fast_path_skips_tier2_selector_for_name(self) -> None:
        result = self.pipeline(
            source_text="Roland Banks",
            metadata={"id": "card-name"},
            hint_type="name",
        )
        self.assertEqual(result.text_type, "name")
        self.assertIn("core:name", result.prompt.directives)
        self.assertEqual(result.metadata["tier2_fragments"], [])

    def test_plain_string_pydantic_ai_agent_with_validator_works(self) -> None:
        """Verify plain Agent(TestModel) with string output and attached validator works."""
        plain_agent: Agent[TranslationValidationContext | None, str] = Agent(
            TestModel(custom_output_text="[ICON_0] 행동: 피해를 1 줍니다."),
            deps_type=TranslationValidationContext | None,  # type: ignore[arg-type]
        )
        attach_output_validator(plain_agent)
        self.pipeline.translation_agent = plain_agent

        result = self.pipeline(
            source_text="[action] Action: Deal 1 damage forever and ever.",
            metadata={"id": "plain-agent"},
            hint_type="rules",
        )
        self.assertEqual(result.translated_text, "[action] 행동: 피해를 1 줍니다.")

    def test_block_tags_are_hidden_and_segments_rejoined(self) -> None:
        """`<blockquote>`·`<hr>`는 모델에 보이지 않고, 조각 목록으로 받아 제자리에 다시 끼운다."""
        agent: Agent[TranslationValidationContext | None, TranslationOutput] = Agent(
            TestModel(custom_output_args=SegmentedTranslationOutput(
                segments=["<b>조사했다면:</b>", "<i>문이 열린다.</i>", "[ICON_0] 피해를 1 줍니다."]
            ).model_dump()),
            output_type=SegmentedTranslationOutput,
            deps_type=TranslationValidationContext | None,  # type: ignore[arg-type]
        )  # fmt: skip
        attach_output_validator(agent)
        self.pipeline.segmented_agent = agent
        captured = {}
        build = self.prompt_builder.build
        self.prompt_builder.build = lambda **kw: captured.setdefault("prompt", build(**kw))

        result = self.pipeline(
            source_text="<b>If you investigated:</b>\n<blockquote><i>The door opens.</i></blockquote>\n"
            "[action] Deal 1 damage.",
            metadata={"id": "blocks"},
            hint_type="rules",
        )
        self.assertEqual(
            result.translated_text,
            "<b>조사했다면:</b>\n<blockquote><i>문이 열린다.</i></blockquote>\n[action] 피해를 1 줍니다.",
        )
        user_prompt = captured["prompt"].user_prompt
        self.assertIn("--- Segment 3 ---", user_prompt)
        self.assertNotIn("blockquote", user_prompt + captured["prompt"].system_prompt)

    def test_empty_text_returns_immediately(self) -> None:
        result = self.pipeline(source_text="", metadata={"id": "empty"}, hint_type="rules")
        self.assertEqual(result.translated_text, "")
        self.assertEqual(len(self.retriever.calls), 0)

    def test_retrieval_errors_bubble_up(self) -> None:
        self.pipeline.retriever = ErroringRetriever()
        with self.assertRaises(ValueError):
            self.pipeline(source_text="Deal 1 damage to an enemy.", hint_type="rules")

    def test_translation_errors_bubble_up(self) -> None:
        self.pipeline.translation_agent = ErroringTranslationAgent()
        with self.assertRaises(RuntimeError):
            self.pipeline(source_text="Deal 1 damage to an enemy.", hint_type="rules")


if __name__ == "__main__":
    unittest.main()
