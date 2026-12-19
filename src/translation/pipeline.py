"""End-to-end translation pipeline: LanceDB retrieval (`src.retrieval.retrieve`), 2-Tier PromptBuilder, pydantic-ai."""

from __future__ import annotations

import logging
import re
import time
from collections import OrderedDict
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from src.core.run_usage import run_usage
from src.core.types import (
    PromptComponents,
    RAGContext,
    RAGEntry,
    TranslationItem,
    TranslationResult,
)
from src.retrieval.normalize import norm_tokens, snowball_key
from src.translation.models import SegmentedTranslationOutput, TranslationOutput
from src.translation.preprocess import (
    POSTPROCESS_BY_LANG,
    SOURCE_ANNOTATION_LANGS,
    PreprocessConfig,
    annotate_sources,
    block_segments,
    preprocess_text,
    quote_card_names,
    remove_proper_noun_tags,
    restore_icons,
    split_blocks,
    translate_traits_line,
)
from src.translation.prompt.builder import PromptBuilder
from src.translation.prompt.features import detect_source_features, normalize_text_type
from src.translation.prompt.selector import PromptSelector
from src.translation.validators import (
    TranslationValidationContext,
    join_segmented_output,
    validate_translation_output,
)

if TYPE_CHECKING:
    from src.config.settings import Settings

logger = logging.getLogger(__name__)


NAME_FIELDS = frozenset({"name", "subname", "back_name"})
DOC_TM_MAX = 3  # 문서 안 TM: 같은 문서에서 먼저 번역한 것 중 비슷한 원문 상한
DOC_TM_MIN_DICE = (
    0.5  # 원문 낱말(어간) 집합의 Dice 유사도 하한. 짝 카드처럼 거의 같은 문장만 넣는다
)
TM_TOTAL_MAX = 20  # 프롬프트 TM 전체 상한(몫 6 + 일반 14). 문서 안 TM도 이 안에 든다
CARD_NAME_QUOTE_LANGS = frozenset({"ko"})
RUN_ONLY_KEYS = (
    "document_tm",
    "document_card_names",
)  # 실행 중에만 쓰는 문서 묶음: 결과 메타데이터에 저장하지 않는다


def document_tm_entries(
    metadata: dict[str, Any], source_text: str, text_type: str
) -> list[RAGEntry]:
    """같은 문서에서 먼저 번역한 항목(`metadata["document_tm"]`: en, ko, text_type, item_id) 중 문장 종류가 같고
    원문이 비슷한 것(어간 집합 Dice ≥ `DOC_TM_MIN_DICE`) 상위 `DOC_TM_MAX`개."""
    query = set(snowball_key(norm_tokens(source_text)))
    if not query:
        return []
    scored = []
    for x in metadata.get("document_tm") or ():
        if x.get("text_type") != text_type or not x.get("target"):
            continue
        doc = set(snowball_key(norm_tokens(x["en"])))
        dice = 2 * len(query & doc) / (len(query) + len(doc)) if doc else 0.0
        if dice >= DOC_TM_MIN_DICE:
            scored.append((dice, x))
    scored.sort(key=lambda t: -t[0])
    return [
        RAGEntry(
            source=x["en"],
            translation=x["target"],
            score=round(d, 3),
            raw={"slot": "document", "item_id": x["item_id"]},
        )
        for d, x in scored[:DOC_TM_MAX]
    ]


def add_document_tm(rag: RAGContext, entries: list[RAGEntry]) -> None:
    """문서 안 TM을 TM 맨 앞에 두고 같은 원문의 검색 TM은 뺀다. 전체가 `TM_TOTAL_MAX`를 넘으면 뒤쪽(일반 자리)을 덜어낸다."""
    if not entries:
        return
    seen = {e.source for e in entries}
    rag.tm[:] = [*entries, *(e for e in rag.tm if e.source not in seen)][:TM_TOTAL_MAX]


def document_card_names(metadata: dict[str, Any]) -> dict[str, str]:
    """같은 문서에서 먼저 번역한 카드 이름(영어 → 번역)과 이 카드 자기 이름. 전처리가 확정 사전 밖 이름도 표지로 바꾼다."""
    names = dict(metadata.get("document_card_names") or {})
    card = metadata.get("card") or {}
    if card.get("name") and card.get("name_translation"):
        names[card["name"]] = card["name_translation"]
    return names


# 라틴 문자를 쓰지 않는 대상 언어: 번역문에 남은 영어 낱말을 결과에 표시한다(재시도하지 않는다. 사전에 없는 카드
# 이름처럼 일부러 남긴 것도 있어서 사람이 보거나 다시 번역할 칸을 고르는 데 쓴다)
NON_LATIN_LANGS = frozenset({"ko", "ja", "zh", "zh-cn"})
_MARKUP_RX = re.compile(r"<[^<>]*>|\[[a-z_]+\]|\[ICON_\d+\]")


def latin_left(text: str) -> list[str]:
    """번역문에 남은 영어 낱말(3자 이상). HTML 표시·아이콘·`<영어>` 병기는 뺀다."""
    return list(
        dict.fromkeys(re.findall(r"[A-Za-z][A-Za-z'’-]{2,}", _MARKUP_RX.sub(" ", text or "")))
    )


SIBLING_NAMES_MAX = 8
_NAME_STOPWORDS = frozenset(
    {"the", "with", "from", "into", "that", "this", "your", "their", "upon", "over", "under"}
)


def _name_words(name: str) -> set[str]:
    """이름의 내용 낱말(소문자, 4자 이상, 관사·전치사 제외)."""
    return {
        w for w in re.findall(r"[a-z]+", name.lower()) if len(w) >= 4 and w not in _NAME_STOPWORDS
    }


def add_card_names(
    rag: RAGContext, metadata: dict[str, Any], processed_text: str, source_text: str = ""
) -> None:
    """카드 이름을 고유명사 칸 앞쪽에 항상 둔다. 같은 원문(대소문자 무시)의 검색 결과 항목은 뺀다(중복 없음).

    - 이 카드 자기 이름은 넣지 않는다. 번역은 카드 문맥 칸(`Card Name: 영어 → 번역`)에 있고, 고유명사 칸에 다시 두면
      검색 결과(같은 이름의 다른 번역 등)와 섞여 오염된다. 같은 원문의 검색 결과도 뺀다
    - 같은 문서에서 먼저 번역한 다른 카드 이름(`document_card_names`) 중 전처리한 원문에 표지(`<<번역>>`)로 나온 것
    - 이름 칸을 번역할 때: 먼저 번역한 다른 이름 중 낱말을 함께 쓰는 것(`The Anomaly Spreads`와 `The Anomaly Swells`).
      조건부 칸(`name_case=False`)에 둔다. 같은 낱말을 이름마다 다르게 옮기지 않게 하려는 참고다(최대 `SIBLING_NAMES_MAX`)
    """
    card = metadata.get("card") or {}
    own_name = card.get("name")
    if own_name and card.get("name_translation"):
        rag.proper_nouns[:] = [e for e in rag.proper_nouns if e.source.lower() != own_name.lower()]
    entries: list[RAGEntry] = []
    doc_names = metadata.get("document_card_names") or {}
    for en, ko in doc_names.items():
        if en != own_name and f"<<{ko}>>" in processed_text:
            entries.append(RAGEntry(source=en, translation=ko, raw={"origin": "document_card"}))
    if metadata.get("target_field") in NAME_FIELDS:
        source = source_text
        words = _name_words(source)
        siblings = [
            (en, ko) for en, ko in doc_names.items() if en != source and words & _name_words(en)
        ]
        for en, ko in siblings[-SIBLING_NAMES_MAX:]:
            entries.append(RAGEntry(source=en, translation=ko, raw={
                "origin": "document_sibling_name", "name_case": False,
                "note": "another card name in this set sharing words with the source; render the shared words the same way"}))  # fmt: skip
    if not entries:
        return
    taken = {e.source.lower() for e in entries}
    rag.proper_nouns[:] = [
        *entries,
        *(e for e in rag.proper_nouns if e.source.lower() not in taken),
    ]


class TranslationPipeline:
    """Single-item and batch translation pipeline combining LanceDB retrieval + 2-Tier Prompts + pydantic-ai.

    Execution stages:
        1. Preprocess (preserve icons -> `[ICON_N]`, tag proper nouns -> `<<...>>`, replace keywords -> `[[...]]`)
        2. Retrieval on the original English text (`Retriever.retrieve` -> `RAGContext`)
        3. Tier 1 deterministic feature detection (`detect_source_features`)
        4. Tier 2 situational fragment selection (`PromptSelector`: Gemini Decision 2 questions + code rules,
           fast-path for names/short keywords)
        5. 2-Tier prompt assembly (`PromptBuilder` -> `PromptComponents`)
        6. `pydantic-ai` translation agent execution with `@output_validator` (`ModelRetry`)
        7. Postprocess (`restore_icons`, `remove_proper_noun_tags`)
    """

    def __init__(
        self,
        preprocess_config: PreprocessConfig,
        settings: Settings,
        *,
        prompt_builder: PromptBuilder | None = None,
        prompt_selector: PromptSelector | None = None,
        translation_agent: Any | None = None,
        segmented_agent: Any | None = None,
        retriever: Any,
    ) -> None:
        """`retriever`는 `retrieve(text, text_type, metadata, *, exclude_ids)` -> `RAGContext`를 가진다
        (`src.retrieval.retrieve.Retriever`, 만드는 곳은 `src.translation.factory`)."""
        self.preprocess_config = preprocess_config
        self.settings = settings
        self.prompt_builder = prompt_builder or PromptBuilder(
            templates_dir=settings.paths.templates_dir
        )
        self.prompt_selector = prompt_selector or PromptSelector(
            registry=self.prompt_builder.registry,
            agent=None,
        )
        self.translation_agent = translation_agent
        # 블록 태그로 나눈 원문을 조각 목록(`SegmentedTranslationOutput`)으로 받는 에이전트(같은 모델)
        self.segmented_agent = segmented_agent

        self.retriever = retriever
        self._cache: OrderedDict[tuple, tuple[float, TranslationResult]] = (
            OrderedDict()
        )

    def _get_cached(self, key: tuple) -> TranslationResult | None:
        max_size = self.settings.cache.pipeline.size
        if max_size <= 0 or key not in self._cache:
            return None
        ts, cached_res = self._cache[key]
        ttl = self.settings.cache.pipeline.ttl_seconds
        if ttl > 0 and (time.monotonic() - ts) > ttl:
            del self._cache[key]
            return None
        self._cache.move_to_end(key)
        return cached_res

    def _put_cached(self, key: tuple, result: TranslationResult) -> None:
        max_size = self.settings.cache.pipeline.size
        if max_size <= 0:
            return
        self._cache[key] = (time.monotonic(), result)
        self._cache.move_to_end(key)
        while len(self._cache) > max_size:
            self._cache.popitem(last=False)

    def confirmed_name(self, text: str) -> str | None:
        """확정·공식 고유명사 번역(설정 언어). 이름 칸은 이것이 있으면 번역 모델 없이 바로 옮긴다."""
        return self.preprocess_config.get_proper_noun_mapping(self.settings.lang).get(text.strip())

    def _run_translation_agent(
        self,
        *,
        prompt_components: PromptComponents,
        processed_text: str,
        lang_tgt: str,
        text_type: str = "rules",
        block_parts: list[str] | None = None,
    ) -> tuple[str, str | None, list[dict[str, Any]]]:
        """Run the pydantic-ai translation agent with structural output validation. 반환: (번역, 근거, 응답별 사용량)."""
        # 블록 태그는 모델에 보이지 않는다: 조각 목록으로 받아 개수를 맞춰 보고 다시 끼운다(검증기 `join_segmented_output`)
        agent = self.segmented_agent if block_parts else self.translation_agent
        if agent is None:
            need = "segmented_agent (source has block tags)" if block_parts else "translation_agent"
            raise RuntimeError(f"TranslationPipeline requires a configured {need}")

        val_ctx = TranslationValidationContext.from_source(
            processed_text,
            lang_tgt=lang_tgt,
            system_prompt=prompt_components.system_prompt,
            keyword_mapping=self.preprocess_config.get_keyword_mapping(lang_tgt),
            check_replaced_terms=text_type != "flavor",
            block_parts=block_parts,
        )

        # Support callable stubs in unit/integration tests alongside pydantic-ai Agent
        if not hasattr(agent, "run_sync") and callable(agent):
            stub_res = agent(
                prompt_components=prompt_components,
                source_text=processed_text,
                validation_context=val_ctx,
            )
            if isinstance(stub_res, SegmentedTranslationOutput):
                stub_res = join_segmented_output(stub_res, val_ctx)
            if isinstance(stub_res, TranslationOutput):
                return stub_res.translated_text, stub_res.reasoning, []
            return str(stub_res), None, []

        uses_structured_output = getattr(agent, "output_type", str) is not str
        has_validators = bool(getattr(agent, "_output_validators", None))

        run_kwargs: dict[str, Any] = {}
        user_input = prompt_components.user_prompt
        if uses_structured_output or has_validators:
            run_kwargs["deps"] = val_ctx
        elif prompt_components.system_prompt:
            user_input = f"{prompt_components.system_prompt}\n\n{prompt_components.user_prompt}"

        run_result = agent.run_sync(
            user_input,
            **run_kwargs,
        )
        raw_output = getattr(run_result, "output", getattr(run_result, "data", run_result))
        usage = run_usage(run_result)

        if isinstance(raw_output, TranslationOutput | SegmentedTranslationOutput):
            if not has_validators or isinstance(raw_output, SegmentedTranslationOutput):
                raw_output = validate_translation_output(raw_output, val_ctx)
            return raw_output.translated_text, raw_output.reasoning, usage

        translated_str = str(raw_output)
        if not has_validators:
            translated_str = validate_translation_output(translated_str, val_ctx).translated_text
        return translated_str, None, usage

    def __call__(
        self,
        source_text: str,
        metadata: dict[str, Any] | None = None,
        hint_type: str | None = None,
        exclude_tm_id: str | None = None,
        lang_src: str = "en",
        lang_tgt: str | None = None,
    ) -> TranslationResult:
        """Translate a single source text through the 2-Tier pipeline.

        `exclude_tm_id`: 검색 결과에서 뺄 TM id(평가에서 정답과 같은 항목). 주면 캐시를 쓰지 않는다.
        """
        lang_tgt = lang_tgt or self.settings.lang
        metadata = dict(metadata) if metadata else {}
        item_id = str(metadata.get("id", ""))
        resolved_type = normalize_text_type(hint_type or metadata.get("text_type"))
        # 공식 번역이 범위(조우 세트·팩)마다 갈린 고유명사는 이 항목 범위의 표기를 쓴다(게임 프로필 `term_scope`)
        config = self.preprocess_config.for_scope({**metadata, **(metadata.get("card") or {})})
        base_names = self.preprocess_config.get_proper_noun_mapping(lang_tgt)
        scoped_names = {
            s: t for s, t in config.get_proper_noun_mapping(lang_tgt).items() if base_names.get(s) != t
        }

        if not source_text or not source_text.strip():
            return TranslationResult(
                item_id=item_id,
                translated_text=source_text,
                text_type=resolved_type,
                metadata=metadata,
            )

        # 특성 칸은 확정 특성 번역으로 바로 옮긴다(키워드 번역은 번역 모델이 정하지 않는다)
        if metadata.get("target_field") == "traits":
            direct = translate_traits_line(source_text, config, lang_tgt)
            if direct is not None:
                return TranslationResult(
                    item_id=item_id,
                    translated_text=direct,
                    text_type=resolved_type,
                    metadata={**metadata, "direct": "traits"},
                )

        # 이름 칸은 확정 고유명사 번역과 글자가 같으면 그대로 쓴다(공식·큐레이션 이름은 번역 모델이 정하지 않는다)
        if metadata.get("target_field") in NAME_FIELDS:
            known = config.get_proper_noun_mapping(lang_tgt).get(
                source_text.strip()
            )
            if known:
                return TranslationResult(
                    item_id=item_id,
                    translated_text=known,
                    text_type=resolved_type,
                    metadata={**metadata, "direct": "proper_noun"},
                )

        cache_key = (source_text, resolved_type, lang_src, lang_tgt, frozenset(scoped_names.items()))
        if exclude_tm_id is None:
            cached = self._get_cached(cache_key)
            if cached is not None:
                return TranslationResult(
                    item_id=item_id,
                    translated_text=cached.translated_text,
                    text_type=cached.text_type,
                    rag_refs=dict(cached.rag_refs),
                    prompt=cached.prompt,
                    metadata={**cached.metadata, **metadata},
                )

        # 1. Preprocess
        preprocess_result = preprocess_text(
            source_text, config, lang_tgt, extra_names=document_card_names(metadata)
        )
        processed_text = preprocess_result.processed_text
        icon_map = preprocess_result.icon_map
        # 블록 태그(`<blockquote>`, `<hr>`)가 있으면 모델은 태그 없이 번호 붙은 조각만 본다
        block_parts = split_blocks(processed_text)
        segments = block_segments(block_parts)
        if len(block_parts) == 1 or not segments:
            block_parts, segments = [], []
        model_text = "\n\n".join(segments) if segments else processed_text

        # 2. Retrieve on the original English (대치 전 원문이어야 용어·TM이 맞는다)
        rag_context = self.retriever.retrieve(
            source_text,
            resolved_type,
            metadata,
            exclude_ids=[exclude_tm_id] if exclude_tm_id else (),
        )

        rag_context.proper_nouns[:] = [  # 검색 DB는 게임 전체 다수결로 만들어졌다(검색 캐시를 건드리지 않게 새 항목)
            replace(e, translation=scoped_names[e.source]) if e.source in scoped_names else e
            for e in rag_context.proper_nouns
        ]
        add_card_names(rag_context, metadata, processed_text, source_text)
        add_document_tm(rag_context, document_tm_entries(metadata, source_text, resolved_type))

        # 3. Detect Tier 1 deterministic features
        features = detect_source_features(
            model_text,
            text_type=resolved_type,
            rag=rag_context,
            metadata=metadata,
        )

        # 4. Select Tier 2 situational fragments. 질문과 코드 규칙은 대치 전 영어 원문을 본다
        selection = self.prompt_selector.select(
            source_text,
            text_type=resolved_type,
            features=features,
            rag=rag_context,
        )

        # 5. Assemble 2-Tier prompt
        prompt_components = self.prompt_builder.build(
            source_text=model_text,
            prompt_type=resolved_type,
            rag=rag_context,
            metadata=metadata,
            lang_src=lang_src,
            lang_tgt=lang_tgt,
            tier2_fragments=selection.selected_fragments,
            features=features,
            segments=segments or None,
        )

        # 6. Execute translation agent
        raw_translated, reasoning, translate_usage = self._run_translation_agent(
            prompt_components=prompt_components,
            processed_text=processed_text,
            lang_tgt=lang_tgt,
            text_type=resolved_type,
            block_parts=block_parts or None,
        )

        # 7. Postprocess
        restored = restore_icons(raw_translated, icon_map, config)
        final_text = remove_proper_noun_tags(restored)
        if resolved_type == "rules" and lang_tgt in SOURCE_ANNOTATION_LANGS:
            # 일본어: 대치 항목 뒤 `<영어>`. 카드가 자기 이름을 가리킬 때는 붙이지 않는다(팬 번역 관례)
            own = (metadata.get("card") or {}).get("name")
            final_text = annotate_sources(
                final_text, {t: e for t, e in preprocess_result.annotations.items() if e != own}
            )
        # 규칙문의 카드 이름 따옴표는 한국어 공식 관례(‘ ’)다. 다른 언어는 관례를 정하기 전까지 감싸지 않는다
        if resolved_type == "rules" and lang_tgt in CARD_NAME_QUOTE_LANGS:
            final_text = quote_card_names(final_text, preprocess_result.card_quotes)
        if (
            lang_tgt in POSTPROCESS_BY_LANG
        ):  # 숫자 뒤 조사처럼 언어마다 정해진 형태로 고칠 수 있는 것
            final_text = POSTPROCESS_BY_LANG[lang_tgt](final_text)

        rag_refs = {
            "game_terms": len(rag_context.game_terms),
            "proper_nouns": len(rag_context.proper_nouns),
            "keywords": len(rag_context.keywords),
            "nouns": len(rag_context.nouns),
            "tm": len(rag_context.tm),
        }
        enriched_metadata = {
            **{k: v for k, v in metadata.items() if k not in RUN_ONLY_KEYS},
            "document_tm_used": [
                e.raw["item_id"] for e in rag_context.tm if e.raw.get("slot") == "document"
            ],
            "tier2_fragments": selection.selected_fragments,
            "tier2_answers": selection.answers,  # 질문별 예일 확률(`<조각>__<질문 id>`)
            "used_rag_ids": rag_context.used_ids,
            "tm_report": rag_context.tm_report,  # TM 몫: 요소별로 가져간 TM, 몫 상한 초과, 후보 없음
            "latin_left": latin_left(final_text) if lang_tgt in NON_LATIN_LANGS else [],
            "llm_usage": {
                "selector": selection.usage,
                "translate": translate_usage,
            },  # 응답별 모델·토큰·비용
        }
        if reasoning:
            enriched_metadata["reasoning"] = reasoning

        result = TranslationResult(
            item_id=item_id,
            translated_text=final_text,
            text_type=resolved_type,
            rag_refs=rag_refs,
            prompt=prompt_components,
            metadata=enriched_metadata,
        )

        if exclude_tm_id is None:
            self._put_cached(cache_key, result)

        return result

    def translate_item(
        self,
        item: TranslationItem,
        *,
        lang_src: str = "en",
        lang_tgt: str | None = None,
    ) -> TranslationResult:
        """Convenience method to translate a TranslationItem."""
        meta = dict(item.metadata) if item.metadata else {}
        meta.setdefault("id", item.id)
        return self(
            source_text=item.text,
            metadata=meta,
            hint_type=item.text_type,
            lang_src=lang_src,
            lang_tgt=lang_tgt,
        )
