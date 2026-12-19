"""Tier 2 조각 선택: Gemini Decision 2에 조각 파일의 질문을 묻고, 확률과 코드 규칙으로 켠다.

- 질문은 조각 머리말의 `question`, `question_<id>`에 있다. 한 문장의 후보 조각 질문을 요청 하나로 묻는다.
- 질문 하나라도 확률이 `NO_AT`를 넘으면 그 조각을 켠다. 분명한 아니오만 끈다(재현율 우선).
- 그 위에 사용자 판정(S3 B2, 2026-11-21)에서 나온 코드 규칙을 얹는다(`apply_code_rules`).
- 근거: `experiments/decision2_fragment_selection/`(사용자 판정 40건에서 놓침 6, 불필요 켬 5. LLM 선택기는 9, 2).
- API 실패는 오류로 올린다. 429·5xx만 지수 백오프로 다시 시도한다.
"""

from __future__ import annotations

import difflib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from src.core.types import RAGContext
from src.translation.prompt.features import SourceFeatures, normalize_text_type
from src.translation.prompt.fragments import FragmentRegistry

DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
NO_AT = 0.3  # 이 확률 이하만 아니오로 읽는다. 0.3~0.7(미결)도 켠다

# Decision 2에 알려 주는 문장 종류(S3 `atoms.py`와 같은 문구)
TEXT_KIND: dict[str, str] = {
    "rules": "rules text printed on a card",
    "flavor": "flavor text printed on a card",
    "story": "campaign guide story text",
    "name": "card name",
    "keywords": "list of card traits",
    "other": "game text",
}

LOGIC_FRAGMENT = "tier2_logic_and_modifiers"
TM_GUARD_FRAGMENT = "tier2_tm_partial_overlap_guard"
# 규칙 문장의 If 조건은 번역 방식이 일정해야 해서 논리 조각을 켠다(사용자 판정). 원문은 언제나 영어다
IF_COND_RE = re.compile(r"\bif\b", re.IGNORECASE)
# TM 예문과 단어 일치율이 이 값보다 낮으면 TM 겹침 조각을 끈다. 사용자가 "켜야 한다"고 한 사례는 모두 0.16 이상
TM_GUARD_MIN_OVERLAP = 0.10
# Decision 2에 보여 주는 TM 예문 수. 실험(S3 검색 6개)과 같게 둔다. 20개를 다 주면 TM 겹침 질문이 거의 늘 예가 된다
TM_EXAMPLES_MAX = 6


@dataclass(slots=True)
class FragmentSelection:
    """켠 Tier 2 조각 이름, 질문별 확률(`<조각>__<질문 id>`), 응답별 사용량(`llm_usage` 형식)."""

    selected_fragments: list[str] = field(default_factory=list)
    answers: dict[str, float] = field(default_factory=dict)
    usage: list[dict[str, Any]] = field(default_factory=list)


class DecisionClient:
    """Gemini Decisions API(`v1beta/decisions`)에 Noul 질문을 묻는다."""

    def __init__(
        self,
        http: httpx.Client,
        *,
        model_id: str,
        api_key: str,
        price_per_mtok_input: float,
        url: str = DECISIONS_URL,
        max_attempts: int = 6,
    ) -> None:
        self.http = http
        self.model_id = model_id
        self.api_key = api_key
        self.price_per_mtok_input = price_per_mtok_input
        self.url = url
        self.max_attempts = max_attempts

    def ask(self, input_text: str, questions: dict[str, str]) -> tuple[dict[str, float], dict]:
        """질문 id -> 예일 확률, 그리고 사용량 한 줄. 질문 id는 `[A-Za-z0-9_-]{1,64}`여야 한다."""
        body = {
            "model": self.model_id,
            "input": input_text,
            "questions": {
                qid: {"type": "noul", "instructions": text} for qid, text in questions.items()
            },
        }
        backoff = 1.0
        for attempt in range(1, self.max_attempts + 1):
            resp = self.http.post(self.url, headers={"x-goog-api-key": self.api_key}, json=body)
            if (resp.status_code == 429 or resp.status_code >= 500) and attempt < self.max_attempts:
                time.sleep(backoff)
                backoff = min(backoff * 2, 30.0)
                continue
            resp.raise_for_status()
            data = resp.json()
            tokens = data["usage"]["total_input_tokens"]
            usage = {
                "model": self.model_id,
                "input": tokens,
                "output": 0,
                "cache_read": 0,
                "cache_write": 0,
                "cost": tokens * self.price_per_mtok_input / 1e6,
                "finish": None,
            }
            return {qid: ans["noul"] for qid, ans in data["answers"].items()}, usage
        raise AssertionError("unreachable")


def should_fast_path_skip(source_text: str, text_type: str | None) -> bool:
    """Return True when Tier 2 selection should be bypassed (no request).

    Fast-path applies to:
    - Empty/whitespace text
    - Single-line card/entity names (< 80 chars)
    - Single-line trait/keyword lists (< 80 chars, e.g. 'Fast. Hunter.')
    - Ultra-short 1-2 word strings (< 25 chars) without newlines
    """
    stripped = (source_text or "").strip()
    if not stripped:
        return True

    norm_type = normalize_text_type(text_type)
    if norm_type in {"name", "keywords"} and len(stripped) < 80 and "\n" not in stripped:
        return True

    words = stripped.split()
    if len(words) <= 2 and len(stripped) < 25 and "\n" not in stripped:
        return True

    return False


def _words(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text.lower())


def tm_max_overlap(text: str, tm_sources: list[str]) -> float:
    """TM 예문 중 문장과 가장 가까운 것의 단어 일치율(0~1). 예문이 없으면 0."""
    words = _words(text)
    return max(
        (
            difflib.SequenceMatcher(None, words, _words(src), autojunk=False).ratio()
            for src in tm_sources
        ),
        default=0.0,
    )


def apply_code_rules(
    selected: list[str], source_text: str, text_type: str, tm_sources: list[str]
) -> list[str]:
    """사용자 판정에서 나온 규칙: 논리 조각은 스토리에서 끄고 규칙 문장에 If가 있으면 켠다,
    TM 겹침 조각은 TM 예문과 단어 일치율이 `TM_GUARD_MIN_OVERLAP` 미만이면 끈다."""
    out = list(selected)
    if text_type == "story" and LOGIC_FRAGMENT in out:
        out.remove(LOGIC_FRAGMENT)
    if text_type == "rules" and LOGIC_FRAGMENT not in out and IF_COND_RE.search(source_text):
        out.append(LOGIC_FRAGMENT)
    if TM_GUARD_FRAGMENT in out and tm_max_overlap(source_text, tm_sources) < TM_GUARD_MIN_OVERLAP:
        out.remove(TM_GUARD_FRAGMENT)
    return out


class PromptSelector:
    """Tier 2 조각을 Decision 2 질문으로 고른다. `client`가 없으면 고르지 않는다."""

    def __init__(self, registry: FragmentRegistry, client: DecisionClient | None = None) -> None:
        self.registry = registry
        self.client = client

    def select(
        self,
        source_text: str,
        *,
        text_type: str = "rules",
        features: SourceFeatures,
        rag: RAGContext | None = None,
    ) -> FragmentSelection:
        """`source_text`는 대치 전 영어 원문이다(질문과 코드 규칙이 영어 원문을 본다)."""
        if self.client is None or should_fast_path_skip(source_text, text_type):
            return FragmentSelection()
        candidates = self.registry.candidate_tier2(features)
        if not candidates:
            return FragmentSelection()

        questions: dict[str, str] = {}
        for frag in candidates:
            if not frag.questions:
                raise ValueError(f"Tier 2 조각 {frag.name}에 question이 없다")
            for qid, text in frag.questions.items():
                questions[f"{frag.name}__{qid}"] = text

        tm_sources = [entry.source for entry in rag.tm[:TM_EXAMPLES_MAX]] if rag else []
        state: dict[str, Any] = {
            "game": self.registry.profile.game_name,
            "text_kind": TEXT_KIND[features.normalized_type],
            "source_text": source_text,
        }
        if tm_sources:
            state["translation_memory_examples"] = tm_sources
        answers, usage = self.client.ask(json.dumps(state, ensure_ascii=False), questions)

        selected = [
            frag.name
            for frag in candidates
            if any(answers[f"{frag.name}__{qid}"] > NO_AT for qid in frag.questions)
        ]
        selected = apply_code_rules(selected, source_text, features.normalized_type, tm_sources)
        order = {frag.name: i for i, frag in enumerate(candidates)}
        return FragmentSelection(
            selected_fragments=sorted(selected, key=order.__getitem__),
            answers={qid: round(p, 3) for qid, p in answers.items()},
            usage=[usage],
        )
