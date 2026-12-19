"""제품 Retrieve 인터페이스(S2 A4 초안): `retrieve(text, text_type, metadata) -> RAGContext`.

흐름: 사전 매칭(E3 → E1) → 점수 순위(모드에 따라) → 클래스별 후보 풀 → TM 조회.
TM은 세 경로(공유 용어 W+B, TM 전체 BM25, 청크 Dense)로 후보를 모으고, 걸린 문형과 고유명사마다 몫을 채운 뒤
일반 몫을 더한다(`src/retrieval/tm_lookup.py`).
LLM·Jev 호출은 없다. 검색 방식은 모드로 명시한다. 질의 벡터가 필요한 모드에서 벡터가 없으면
`MissingQueryVectors`로 멈춘다(다른 모드로 조용히 바꾸지 않는다).

모드(`RetrieveSettings.mode`)
    dictionary     E1+E3만. 인코더 없음. 사전 밖의 용어는 나오지 않는다.
    cross_encoder  E1+E3+E5z(기본). Cross-encoder 계열 질의 토큰 벡터가 필요하다(배치 사전계산 또는 서빙).

용어 순위에는 Dense 방식을 쓰지 않는다(E4 제외, 2026-11-29). Dense는 TM 후보 경로 하나로만 쓴다.

질의 벡터는 `QueryVectorSource`(문장 → `QueryVectors`)가 준다. 캐시(배치 사전계산)와 서빙 클라이언트는
같은 모양이므로 이 모듈은 어느 쪽인지 모른다.

`Retriever`는 읽은 데이터를 담는 서비스이고, 읽기(I/O)는 `open_retriever`가 한 번 한다.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from src.core.games import game_data_dir
from src.core.types import RAGContext, RAGEntry
from src.retrieval.dictionary import (
    GlossaryDictionary,
    build_dictionary,
    dictionary_head,
    load_dictionary_rows,
)
from src.retrieval.normalize import norm_tokens, query_clauses, snowball_key
from src.retrieval.patterns import Patterns, load_pattern_specs, load_patterns, match_patterns
from src.retrieval.pool import candidate_pool
from src.retrieval.reverse_maxsim import (
    TermTokens,
    calibrated_scores,
    load_term_tokens,
)
from src.retrieval.tm_lookup import (
    ELEMENT_COLUMNS,
    SOURCE_KEYS,
    TmPicks,
    base_filter,
    bm25_scores,
    bm25_search,
    dense_search,
    element_filter,
    element_frequencies,
    fetch_candidates,
    fetch_rows,
    general_tm,
    quota_tm,
    rank_candidates,
    rrf,
    shared_term_score,
)
from src.retrieval.usage import usage_fields
from src.store import open_store

CLASSES = ("proper_noun", "keyword", "game_term")
Mode = Literal["dictionary", "cross_encoder"]
TraitPolicy = Literal["case", "marked", "none"]  # 표지+대소문자 일치(조건부) / 표지만 / 뺌
Tiebreak = Literal["none", "bm25"]
TmChannel = Literal["terms", "bm25", "dense"]
PATTERNS_PATH = game_data_dir() / "statement_patterns.json"


class MissingQueryVectors(ValueError):
    """선택한 모드에 필요한 질의 벡터를 받지 못했다."""


@dataclass(frozen=True, slots=True)
class QueryVectors:
    """질의 쪽 벡터."""

    tokens: np.ndarray | None = (
        None  # [m, d] Cross-encoder 계열 토큰 벡터(d는 용어 토큰 벡터와 같다)
    )
    dense: np.ndarray | None = (
        None  # [d] Dense 방식 문장 벡터(쿼리 쪽, 정규화). TM dense 경로에 쓴다
    )
    clauses: np.ndarray | None = (
        None  # [절 수, d] `query_clauses(text)` 순서의 Dense 벡터. TM 절 몫에 쓴다
    )


class QueryVectorSource(Protocol):
    def __call__(self, text: str) -> QueryVectors: ...


@dataclass(frozen=True, slots=True)
class RetrieveSettings:
    """검색 설정.

    용어 풀 = 사전 적중(E3·E1, 개수 제한 없음) + 점수(E5z) 순위 중 `pool_min_z` 이상인 것을 `pool_extra`개까지.
    기본값은 `experiments/term_token_level/threshold_rrf.py` dev 결과(2026-12-02): 고정 깊이 30·30·50은
    정밀도 2~5%로 원문과 상관없는 용어가 프롬프트를 채웠다. 고유명사는 점수 분포가 넓어 문턱이 맞지 않고
    전처리가 확정 번역으로 바꾸므로 개수만 묶는다.
    """

    mode: Mode = "cross_encoder"
    pool_extra: Mapping[str, int] = field(
        default_factory=lambda: {"proper_noun": 5, "keyword": 5, "game_term": 10}
    )
    pool_min_z: Mapping[str, float | None] = field(
        default_factory=lambda: {"proper_noun": None, "keyword": 3.0, "game_term": 2.5}
    )
    drop_subsumed: bool = (
        True  # 풀 안의 더 긴 용어에 들어 있는 짧은 용어를 뺀다(Direct Damage → Damage 뺌)
    )
    # TM terms 경로(S2 A3-2 dev 결과): 고유명사 풀 10개로 후보를 모으고 공유 용어 가중합 + BM25 동점 처리(W+B)
    tm_term_classes: tuple[str, ...] = ("proper_noun",)
    tm_term_depth: int = 10
    tm_tiebreak: Tiebreak = "bm25"
    # TM 후보 모으기: 문장 단위 경로(경로마다 `tm_channel_depth`개, RRF로 합침), 요소(문형·고유명사)마다 그 요소를 가진
    # TM의 원문 BM25 상위 `tm_element_depth`개, 질의 절(`query_clauses`)마다 Dense·BM25 상위 `tm_clause_depth`개
    tm_channels: tuple[TmChannel, ...] = ("terms", "bm25", "dense")
    tm_channel_depth: int = 20
    tm_element_depth: int = 5
    tm_clause_depth: int = 5
    # TM 고르기(`experiments/tm_clause/quota_split.py`): 몫 자리(요소마다 자기 1위, 최대 `tm_quota_max`개)와 일반 자리
    # (문장 단위 RRF 순 상위 `tm_sent_depth`·절 Dense·절 BM25 목록의 RRF 탐욕 선택, 최대 `tm_general_max`개)의 상한을
    # 따로 둔다. 골든셋 재현율 짧은 문장 73.5% → 87.0%, 5문장 문단 41.6% → 69.2%, TM 평균 16.2·19.9개
    tm_sent_depth: int = 20
    tm_quota_max: int = 6
    tm_general_max: int = 14
    tm_filter_by_text_type: bool = False  # 3차 평가는 문장 종류 필터 없이 쟀다
    # 문장 종류별 특성 칸(`trait_kept`). 원본(ArkhamDB 카드 본문, ArkhamCards 캠페인)은 특성을 가리킬 때 `[[ ]]` 표지를
    # 붙인다. 표지 없이 걸린 특성 낱말은 거의 카드 이름·보통 낱말이다(캠페인 표본 30건 모두 이름, 2026-12-03). 옛 검색도
    # 특성을 규칙문에서만 찾았다(ES `glossary_matcher`, DSPy `_get_search_plan`). 목록에 없는 종류는 "case"
    trait_policy: Mapping[str, TraitPolicy] = field(
        default_factory=lambda: {
            "rules": "case",
            "story": "marked",
            "flavor": "none",
            # 이름: 대소문자까지 같은 특성 낱말을 조건부로 보인다(Grasping Ooze → Ooze=粘体). 공식 이름도 특성 번역을
            # 그대로 쓰는 것은 60% 안팎이라(ko 753/1168, zh-cn 673/1204, 2026-12-07) 강제하지 않는다
            "name": "case",
        }
    )
    # 게임 용어·관련 규칙·문형 틀을 찾지 않는 문장 종류. 플레이버는 규칙을 말하지 않는다(옛 ES 검색도 뺐다). 캠페인(story)은
    # 서술과 지시문이 섞여 있고 메타데이터로 나눌 수 없어 남긴다(실험셋 캠페인 44문장 중 42문장이 지시문)
    no_rule_terms_types: frozenset[str] = frozenset({"flavor"})
    patterns_path: Path = PATTERNS_PATH
    target_lang: str = "ko"
    # 관련 규칙 칸: 규칙 설명 Dense(`glossary_desc`) 상위 `rules_top`개(유사도 `rules_min_sim` 이상) + 사전에 걸린
    # 게임 용어 중 규칙 문장이 있는 것, 합쳐 `rules_max`개까지. 값은 `experiments/translation_attribution/`(규칙 설명은
    # 개념이 헷갈리는 곳, 예: search/look at에서 공식 표현으로 이끌었다). `rules_top=0`이면 설명 검색을 하지 않는다
    rules_top: int = 3
    rules_min_sim: float = 0.35
    rules_max: int = 6


class Retriever:
    """읽은 사전·토큰 벡터·테이블 핸들을 담는다. `open_retriever`로 만든다."""

    def __init__(
        self,
        settings: RetrieveSettings,
        dictionary: GlossaryDictionary,
        entries: Mapping[str, Mapping[str, Any]],
        tm_table,
        chunks_table,
        patterns: Patterns,
        terms: TermTokens | None,
        vectors: QueryVectorSource | None,
        rule_desc: tuple[list[str], np.ndarray] | None = None,
        element_freq: Mapping[str, int] | None = None,
        pattern_specs: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self.settings = settings
        self.dictionary = dictionary
        self.entries = entries
        self.tm_table = tm_table
        self.chunks_table = chunks_table
        self.patterns = patterns
        self.terms = terms
        self.vectors = vectors
        self.rule_desc = rule_desc  # (게임 용어 ID, 정규화된 규칙 설명 벡터 float32)
        self.pattern_specs = pattern_specs or {}  # 문형 id → 사양(en, 언어별 틀, note)
        self.element_freq = (
            element_freq or {}
        )  # 요소 키별 TM 행 수(몫 상한을 넘을 때 드문 요소 먼저)

    def retrieve(
        self,
        text: str,
        text_type: str,
        metadata: Mapping[str, Any] | None = None,
        *,
        exclude_ids: Sequence[str] = (),
    ) -> RAGContext:
        """`metadata["exclude_ids"]`(또는 `exclude_ids`)에 든 TM 항목은 결과에서 뺀다(평가에서 질의와 같은 항목 제외)."""
        return retrieve(self, text, text_type, metadata, exclude_ids=exclude_ids)


def open_retriever(
    settings: RetrieveSettings,
    *,
    store_uri: str | None = None,
    vectors: QueryVectorSource | None = None,
) -> Retriever:
    """공용 DB를 읽어 바로 쓸 수 있는 `Retriever`를 만든다. 모드에 필요한 입력이 없으면 여기서 멈춘다."""
    needs = (
        settings.mode == "cross_encoder"
        or "dense" in settings.tm_channels
        or settings.tm_clause_depth > 0
        or settings.rules_top > 0
    )
    if needs and vectors is None:
        raise MissingQueryVectors(
            "mode='cross_encoder', TM dense 경로·절 검색, 규칙 설명 검색(rules_top>0)은 질의 벡터 공급자(vectors)가 필요하다"
        )
    db = open_store(store_uri)
    glossary = db.open_table("glossary")
    rows = load_dictionary_rows(glossary)
    full = glossary.search().limit(1_000_000).to_arrow().to_pylist()
    terms = (
        load_term_tokens(db.open_table("glossary_tokens"))
        if settings.mode == "cross_encoder"
        else None
    )
    rule_desc = None
    if settings.rules_top > 0:
        arrow = db.open_table("glossary_desc").search().limit(1_000_000).to_arrow()
        col = arrow.column("vector").combine_chunks()
        vecs = col.values.to_numpy(zero_copy_only=False).astype(np.float32)
        vecs = vecs.reshape(len(arrow), col.type.list_size)  # 고정 길이 벡터(빈 테이블도 모양이 맞다)
        rule_desc = (arrow.column("id").to_pylist(), vecs)
    tm_table = db.open_table("tm")
    return Retriever(
        settings=settings,
        dictionary=build_dictionary(rows),
        entries={r["id"]: r for r in full},
        tm_table=tm_table,
        chunks_table=(
            db.open_table("tm_chunks")
            if "dense" in settings.tm_channels or settings.tm_clause_depth > 0
            else None
        ),
        patterns=load_patterns(settings.patterns_path),
        terms=terms,
        vectors=vectors,
        rule_desc=rule_desc,
        element_freq=element_frequencies(tm_table),
        pattern_specs=load_pattern_specs(settings.patterns_path),
    )


def pattern_entries(r: Retriever, pattern_ids: Sequence[str]) -> list[RAGEntry]:
    """걸린 문형의 번역 틀(사양 파일 순서). 형태(`forms`)마다 영어 구문 ⇒ 대상 언어 구문 짝을 `raw["patterns"]`에 둔다.
    대상 언어 구문이 없는 형태는 빼고, 남는 형태가 없는 문형은 넣지 않는다. source·translation은 첫 형태다."""
    lang = r.settings.target_lang
    out = []
    for pid in pattern_ids:
        spec = r.pattern_specs.get(pid) or {}
        forms = [(f["en"], f[lang]) for f in spec.get("forms") or () if f.get(lang)]
        if forms:
            raw = {
                "id": pid,
                "origin": "pattern",
                "patterns": [f"{en} ⇒ {tgt}" for en, tgt in forms],
                "note": (spec.get("note") or {}).get(lang),
            }
            out.append(RAGEntry(source=forms[0][0], translation=forms[0][1], raw=raw))
    return out


def rule_text(entry: Mapping[str, Any], lang: str) -> str | None:
    """관련 규칙 칸의 설명: 대상 언어 규칙서 문장(`metadata.relevant_rule_<lang>`) 앞 두 문장, 없으면 영어 정의."""
    meta = entry.get("metadata") or {}
    tgt = meta.get(f"relevant_rule_{lang}")
    if tgt:
        return " ".join(re.split(r"(?<=[.다])\s+", tgt.strip())[:2])[:240]
    d = entry.get("definition")
    return d[:240] if d else None


def inside_literal_drop(
    ids: Sequence[str],
    keys_of: Mapping[str, Sequence[str]],
    query_key: Sequence[str],
    dictionary_hits: Iterable[str] = (),
) -> list[str]:
    """관련 규칙 후보에서, 원문에 글자 그대로 있는 더 긴 후보의 표기에 통째로 들어가는 짧은 후보를 뺀다
    (원문에 each investigator가 있으면 설명 검색으로 들어온 Investigator를 뺀다).

    `keys_of`는 용어 ID → 표제어 어간 열들(첫 번째가 원 표기), `query_key`는 질의의 어간 열(같은 키 함수).
    양쪽 모두 원 표기만 본다: 변형으로 걸린 긴 용어(evade로 걸린 Evade Action)는 원문에 그 표기가 없으니 남는다.
    사전 적중(`dictionary_hits`)은 빼지 않는다: 사전 매칭이 이미 긴 적중 안의 짧은 적중을 버렸으므로,
    남은 짧은 적중은 원문의 다른 자리에 따로 나온다(each investigator ... that investigator's).
    """
    hits = set(dictionary_hits)
    own = {g: (keys_of.get(g) or ("",))[0].split() for g in ids}
    literal = [g for g in ids if own[g] and _occurs(query_key, own[g])]
    return [
        a
        for a in ids
        if a in hits or not own[a] or not any(_contains(own[b], own[a]) for b in literal if b != a)
    ]


def _occurs(seq: Sequence[str], sub: Sequence[str]) -> bool:
    n = len(sub)
    return any(tuple(seq[i : i + n]) == tuple(sub) for i in range(len(seq) - n + 1))


def related_rules(
    r: Retriever, qv: QueryVectors | None, dictionary_gt: Sequence[str], query_text: str = ""
) -> list[RAGEntry]:
    """규칙 설명 Dense 상위(문턱 이상) + 사전에 걸린 게임 용어 중 설명이 있는 것, 합쳐 `rules_max`개.

    원문에 그대로 있는 긴 용어에 들어가는 짧은 설명 검색 후보는 뺀다(`inside_literal_drop`).
    """
    s = r.settings
    picked: list[tuple[str, str, float | None]] = []
    query_key = list(snowball_key(norm_tokens(query_text)))
    if r.rule_desc is not None and s.rules_top > 0:
        if qv is None or qv.dense is None:
            raise MissingQueryVectors("관련 규칙: 질의 Dense 벡터를 받지 못했다")
        ids, vecs = r.rule_desc
        sims = vecs @ np.asarray(qv.dense, dtype=np.float32)
        for i in np.argsort(-sims)[: s.rules_top]:
            if sims[i] >= s.rules_min_sim:
                picked.append((ids[i], "rule_desc", float(sims[i])))
    picked += [(g, "dictionary", None) for g in dictionary_gt]
    keys_of = {g: (r.entries.get(g) or {}).get("lemma_key") or () for g, _, _ in picked}
    kept = set(inside_literal_drop([g for g, _, _ in picked], keys_of, query_key, dictionary_gt))
    out: list[RAGEntry] = []
    seen: set[str] = set()
    for gid, origin, score in picked:
        e = r.entries.get(gid)
        text = rule_text(e, s.target_lang) if e else None
        if not text or gid in seen or gid not in kept:
            continue
        seen.add(gid)
        tr = (e["translations"] or {}).get(s.target_lang) or ""
        out.append(RAGEntry(source=e["source_text"], translation=tr, score=score,
                            raw={"id": gid, "cls": e["cls"], "origin": origin, "rule_text": text}))  # fmt: skip
        if len(out) >= s.rules_max:
            break
    return out


def _class_rankings(r: Retriever, qv: QueryVectors | None) -> dict[str, list[tuple[str, float]]]:
    """모드에 맞는 점수 순위(클래스별, (용어 ID, z 점수)). `dictionary` 모드는 순위가 없다."""
    mode = r.settings.mode
    if mode == "dictionary":
        return {c: [] for c in CLASSES}
    if qv is None or qv.tokens is None or r.terms is None:
        raise MissingQueryVectors(f"mode={mode!r}: 질의 토큰 벡터를 받지 못했다")
    scores = calibrated_scores(qv.tokens, r.terms)
    ids = r.terms.ids
    cls_of = r.dictionary.cls_of
    order = np.argsort(-scores, kind="stable")
    ranked = [(ids[i], float(scores[i])) for i in order]
    return {c: [x for x in ranked if cls_of[x[0]] == c] for c in CLASSES}


def _contains(longer: Sequence[str], shorter: Sequence[str]) -> bool:
    n = len(shorter)
    return 0 < n < len(longer) and any(
        tuple(longer[i : i + n]) == tuple(shorter) for i in range(len(longer) - n + 1)
    )


def drop_subsumed(
    pool: Sequence[str], keys_of: Mapping[str, Sequence[str]], keep: Iterable[str] = ()
) -> list[str]:
    """사전 적중(`keep`, 문장에 실제로 있는 용어)의 표기에 통째로 들어 있는 점수 채움 용어를 뺀다
    (문장에 Direct Damage가 있으면 점수로 들어온 Damage를 뺀다).

    `keys_of`는 용어 ID → 표제어 어간 열들(`lemma_key`, 첫 번째가 원 표기). 짧은 쪽은 원 표기만, 긴 쪽은 모든 변형을 본다.
    사전 적중은 빼지 않는다(같은 구간 안의 짧은 적중은 사전 매칭이 이미 버렸다). 점수 채움끼리는 둘 다 추측이라 서로
    빼지 않는다. 반대 방향(사전 적중을 품은 점수 채움, 예: 문장에 horror만 있을 때 Direct Horror)은 빼지 않는다:
    시험해 보니 Revelation Abilities·Action Designators 같은 규칙 개념 항목과 dealt/deal 활용형을 함께 잃었다
    (`experiments/term_token_level/subsume_variants.py`).
    """
    keep = list(dict.fromkeys(keep))
    toks = {g: [k.split() for k in keys_of.get(g) or ()] for g in [*pool, *keep]}
    out = []
    for a in pool:
        if a in keep or not toks[a]:
            out.append(a)
            continue
        own = toks[a][0]
        if not any(b != a and any(_contains(kb, own) for kb in toks[b]) for b in keep):
            out.append(a)
    return out


def scored_pool(
    head: Sequence[str], ranked: Sequence[tuple[str, float]], extra: int, min_z: float | None
) -> list[str]:
    """사전 적중 전부 + 점수 순위 중 `min_z` 이상(없으면 문턱 없음)이고 적중에 없는 것을 `extra`개까지."""
    head = list(dict.fromkeys(head))
    seen = set(head)
    fill = [g for g, z in ranked if g not in seen and (min_z is None or z >= min_z)]
    return head + fill[:extra]


TRAIT_CATEGORIES = frozenset({"trait", "trait_word"})
# 아이콘 `[cultist]`·`[elder_thing]`(특성 표지 `[[X]]`는 아니다). 번역 때는 전처리가 자리표시로 바꾸므로, 용어 사전 일치와
# 특성 판단에서는 지운다(`[cultist]`가 고유명사 Cultists·특성 Cultist에 걸리지 않게). TM 검색은 원문 그대로 한다
ICON_RX = re.compile(r"(?<!\[)\[[a-z_]+\](?!\])")
_TRAIT_KEEP: Mapping[str, frozenset[str]] = {
    "case": frozenset({"marked", "case"}),
    "marked": frozenset({"marked"}),
    "none": frozenset(),
}


def trait_mark(source: str, text: str, marked: set[str]) -> str:
    """원문에서 특성 낱말이 쓰인 꼴: `marked`(`[[특성]]` 표지), `case`(표지 없이 대소문자까지 같음),
    `loose`(그 밖, 소문자 보통 낱말 등)."""
    low = source.lower()
    if low in marked or f"{low}s" in marked:
        return "marked"
    if re.search(rf"(?<![A-Za-z]){re.escape(source)}s?(?![A-Za-z])", text):
        return "case"
    return "loose"


def name_in_case(source: str, text: str) -> bool:
    """고유명사가 원문에 대소문자까지 같은 꼴로 쓰였는지. 앞의 관사(The/A/An)는 빼고, 복수·소유격 꼬리는 받는다."""
    core = re.sub(r"^(?:The|A|An) ", "", source)
    return bool(re.search(rf"(?<![A-Za-z]){re.escape(core)}(?:s|'s|’s)?(?![A-Za-z])", text))


def trait_kept(source: str, text: str, marked: set[str], policy: TraitPolicy) -> str | None:
    """정책에 따라 남기면 그 꼴(`trait_mark`), 빼면 None."""
    mark = trait_mark(source, text, marked)
    return mark if mark in _TRAIT_KEEP[policy] else None


def _entry(r: Retriever, gid: str, origin: str, score: float | None) -> RAGEntry:
    e = r.entries[gid]
    tr = e["translations"] or {}
    return RAGEntry(
        source=e["source_text"],
        translation=tr.get(r.settings.target_lang) or "",
        score=score,
        raw={
            "id": gid,
            "cls": e["cls"],
            "origin": origin,  # dictionary: E1/E3 적중, ranked: 점수 순위로 채운 후보
            "definition": e.get("definition"),
            "example_en": e.get("example_en"),
            "example_tgt": e.get("example_tgt"),
            "metadata": e.get("metadata"),
            **_usage(e),
        },
    )


def _usage(e: Mapping[str, Any]) -> dict[str, Any]:
    """게임 용어의 쓰임새를 틀 목록과 메모로 나눠 `raw`에 넣는다(프롬프트는 이것을 한 줄로 잇는다)."""
    usage = (e.get("metadata") or {}).get("usage_pattern")
    if e["cls"] != "game_term" or not usage:
        return {}
    patterns, note = usage_fields(usage)
    return {"patterns": patterns, "note": note}


def _term_channel(
    r: Retriever, text: str, term_ids: Mapping[str, Sequence[str]], exclude_ids, source_keys
) -> list[str]:
    """terms 경로: 질의 용어를 가진 TM을 공유 용어 가중합(+BM25 동점 처리) 순으로."""
    s = r.settings
    rows = fetch_candidates(r.tm_table, term_ids, exclude_ids=exclude_ids, source_keys=source_keys)
    if not rows:
        return []
    w = {row["id"]: shared_term_score(row, term_ids) for row in rows}
    # 동점 처리는 가중합이 상위 max(N, 10)번째 이상인 후보에만 한다(S2 실험과 같은 기준)
    w_top = sorted(w.values(), reverse=True)[min(max(s.tm_channel_depth, 10) - 1, len(w) - 1)]
    short = [row for row in rows if w[row["id"]] >= w_top]
    tiebreak: dict[str, float] | None = None
    if s.tm_tiebreak == "bm25":
        ids = [row["id"] for row in short]
        found = bm25_scores(r.tm_table, " ".join(snowball_key(norm_tokens(text))), ids)
        tiebreak = {i: found.get(i, 0.0) for i in ids}
    ranked = rank_candidates(short, term_ids, tiebreak=tiebreak, top=s.tm_channel_depth)
    return [i for i, _ in ranked]


def _tm_entries(
    r: Retriever,
    text: str,
    text_type: str,
    qv: QueryVectors | None,
    term_pools: Mapping[str, Sequence[str]],
    pn_hits: Sequence[str],
    exclude_ids: Sequence[str],
) -> tuple[list[RAGEntry], dict[str, Any]]:
    """TM 항목과 몫 보고(요소 → 가져간 TM, 상한 초과 요소, 후보 없는 요소)."""
    s = r.settings
    term_ids = {c: list(term_pools[c]) if c in s.tm_term_classes else [] for c in CLASSES}
    source_keys = SOURCE_KEYS.get(text_type) if s.tm_filter_by_text_type else None
    where = base_filter(exclude_ids, source_keys)
    channels: dict[str, list[str]] = {}
    for ch in s.tm_channels:
        if ch == "terms":
            channels[ch] = _term_channel(r, text, term_ids, exclude_ids, source_keys)
        elif ch == "bm25":
            lemma = " ".join(snowball_key(norm_tokens(text)))
            channels[ch] = bm25_search(r.tm_table, lemma, where, s.tm_channel_depth)
        elif ch == "dense":
            if qv is None or qv.dense is None:
                raise MissingQueryVectors("TM dense 경로: 질의 Dense 벡터를 받지 못했다")
            vec = np.asarray(qv.dense, dtype=np.float32)
            channels[ch] = dense_search(r.chunks_table, vec, exclude_ids, s.tm_channel_depth)
    score = rrf(channels)
    rows = fetch_rows(r.tm_table, list(score), where)  # 문장 종류 필터도 여기서 모든 경로에 건다
    sent = sorted(score, key=lambda i: (-score[i], i))
    lemma = " ".join(snowball_key(norm_tokens(text)))
    # 요소: 원문 전체에서 걸린 문형·고유명사(중복 없음). 후보 = 문장 단위 후보 중 그 요소를 가진 것 + 그 요소를 가진 TM의 BM25
    elements = [("pattern", p) for p in match_patterns(text, r.patterns)]
    elements += [("proper_noun", g) for g in pn_hits]
    element_lists: dict[str, list[str]] = {}
    for kind, eid in elements:
        own = [i for i in sent if eid in (rows[i][ELEMENT_COLUMNS[kind]] or ())]
        more = bm25_search(r.tm_table, lemma, element_filter(where, kind, eid), s.tm_element_depth)
        element_lists[f"{kind}:{eid}"] = list(dict.fromkeys([*own, *more]))
    lists: dict[str, list[str]] = {"sent": sent[: s.tm_sent_depth]}
    if s.tm_clause_depth > 0:
        if qv is None or qv.clauses is None:
            raise MissingQueryVectors("TM 절 검색: 질의 절 Dense 벡터를 받지 못했다")
        clauses = query_clauses(text)
        if len(clauses) != len(qv.clauses):
            raise MissingQueryVectors("TM 절 검색: 절 벡터 수가 `query_clauses`의 절 수와 다르다")
        for k, (c, v) in enumerate(zip(clauses, qv.clauses, strict=True)):
            vec = np.asarray(v, dtype=np.float32)
            lists[f"clause_dense:{k}"] = dense_search(
                r.chunks_table, vec, exclude_ids, s.tm_clause_depth
            )
            c_lemma = " ".join(snowball_key(norm_tokens(c)))
            lists[f"clause_bm25:{k}"] = bm25_search(r.tm_table, c_lemma, where, s.tm_clause_depth)
    need = {i for ids in [*element_lists.values(), *lists.values()] for i in ids} - set(rows)
    rows.update(fetch_rows(r.tm_table, sorted(need), where))
    lists = {
        n: [i for i in ids if i in rows] for n, ids in lists.items()
    }  # 문장 종류 필터에 걸린 것은 뺀다
    picks = TmPicks(rows)
    taken, over, empty = quota_tm(picks, element_lists, r.element_freq, s.tm_quota_max)
    general = general_tm(picks, lists, s.tm_general_max)
    slots = {
        **{i: ("quota", els) for i, els in taken.items()},
        **{i: ("general", []) for i in general},
    }
    out = []
    for tm_id in picks.ids:
        row = rows[tm_id]
        slot, els = slots[tm_id]
        out.append(
            RAGEntry(
                source=row["source_text"],
                translation=row["target"] or "",
                score=score.get(tm_id),  # 요소·절 경로로만 들어온 후보는 문장 단위 점수가 없다
                raw={
                    "id": tm_id,
                    "slot": slot,  # quota(몫이 가져감) 또는 general(일반 자리)
                    "elements": els,  # 이 TM을 몫으로 가져간 요소들
                    "lists": [n for n, ids in lists.items() if tm_id in ids],
                    "pattern_ids": row["pattern_ids"],
                    "source_key": row["source_key"],
                    "code": row["code"],
                    "type_code": row["type_code"],
                },
            )
        )
    report = {
        "quota": {el: i for i, els in taken.items() for el in els},
        "over_cap": over,
        "no_candidate": empty,
    }
    return out, report


def retrieve(
    r: Retriever,
    text: str,
    text_type: str,
    metadata: Mapping[str, Any] | None = None,
    *,
    exclude_ids: Sequence[str] = (),
) -> RAGContext:
    """질의 문장 하나의 용어 후보 풀과 TM 항목을 `RAGContext`로 돌려준다."""
    s = r.settings
    meta = metadata or {}
    excluded = [*exclude_ids, *(meta.get("exclude_ids") or ())]
    needs_vectors = (
        s.mode != "dictionary"
        or "dense" in s.tm_channels
        or s.tm_clause_depth > 0
        or s.rules_top > 0
    )
    qv = r.vectors(text) if r.vectors is not None and needs_vectors else None
    ranked = _class_rankings(r, qv)
    pools: dict[str, list[str]] = {}
    term_pools: dict[str, list[str]] = {}
    head_ids: set[str] = set()
    pn_hits: list[str] = []
    term_text = ICON_RX.sub(" ", text)
    for c in CLASSES:
        e3, e1 = dictionary_head(term_text, r.dictionary, c)
        head_ids.update(e3, e1)
        if c == "proper_noun":
            pn_hits = list(dict.fromkeys([*e3, *e1]))
        pool = scored_pool([*e3, *e1], ranked[c], s.pool_extra[c], s.pool_min_z[c])
        keys_of = {g: r.entries[g].get("lemma_key") or () for g in pool}
        pools[c] = drop_subsumed(pool, keys_of, keep=[*e3, *e1]) if s.drop_subsumed else pool
        term_pools[c] = candidate_pool([*e3, *e1], [g for g, _ in ranked[c]], s.tm_term_depth)
    z_of = {g: z for c in CLASSES for g, z in ranked[c]}
    entries = {
        c: [
            _entry(r, g, "dictionary" if g in head_ids else "ranked", z_of.get(g)) for g in pools[c]
        ]
        for c in CLASSES
    }
    tm, tm_report = _tm_entries(r, text, text_type, qv, term_pools, pn_hits, excluded)
    marked = {m.strip().lower() for m in re.findall(r"\[\[(.*?)\]\]", text)}
    policy = s.trait_policy.get(text_type, "case")
    keywords: list[RAGEntry] = []
    for e in entries["keyword"]:
        is_trait = (e.raw.get("metadata") or {}).get("category") in TRAIT_CATEGORIES
        e.raw["keyword_kind"] = "trait" if is_trait else "ability"
        if is_trait:
            mark = trait_kept(e.source, term_text, marked, policy)
        else:
            # 능력 키워드는 전처리가 문맥(`Kw.` 줄, `<b>Kw</b>`, `the Kw keyword`)으로 이미 대치한다. 남는 것은 원문에 그 낱말이
            # 있으면(대소문자 무관: 'its surge keyword', 'advanced signature card'도 게임 뜻이다) 조건부로 보이고, 원문에 없는
            # 점수 후보만 뺀다. 플레이버·이름은 뺀다
            present = re.search(rf"(?<![A-Za-z]){re.escape(e.source)}", term_text, re.I)
            mark = "case" if present and policy != "none" else None
        if mark is None:
            continue
        e.raw["marked"] = mark == "marked"  # 표지 없이 남은 것은 프롬프트가 조건부로 다룬다
        keywords.append(e)
    entries["keyword"] = keywords
    for e in entries["proper_noun"]:
        # 원문에 대소문자까지 같은 꼴로 있는 이름만 확정으로 보인다. 소문자 보통 낱말('the locals' ↔ 조우 세트 'The Locals'
        # = 인스머스 토박이)이나 점수로만 걸린 후보는 프롬프트가 조건부로 다룬다(2026-12-06, 카드 10칸에 '인스머스'가 섞였다)
        e.raw["name_case"] = name_in_case(e.source, term_text)
    if text_type in s.no_rule_terms_types:
        entries["game_term"] = []
    gt_hits = [e.raw["id"] for e in entries["game_term"] if e.raw["origin"] == "dictionary"]
    rules = related_rules(r, qv, gt_hits, text) if text_type not in s.no_rule_terms_types else []
    patterns = (
        pattern_entries(r, match_patterns(text, r.patterns))
        if text_type not in s.no_rule_terms_types
        else []
    )
    used = [e.raw["id"] for c in CLASSES for e in entries[c]] + [e.raw["id"] for e in tm]
    return RAGContext(
        game_terms=entries["game_term"],
        rules=rules,
        patterns=patterns,
        tm=tm,
        proper_nouns=entries["proper_noun"],
        keywords=entries["keyword"],
        used_ids=used,
        tm_report=tm_report,
    )


# 캐시 공급자(배치 사전계산이나 실험용): 문장 글자 -> 벡터
def cached_vectors(table: Mapping[str, QueryVectors]) -> Callable[[str], QueryVectors]:
    """미리 계산한 벡터 사전에서 꺼내는 공급자. 없는 문장이면 `MissingQueryVectors`."""

    def source(text: str) -> QueryVectors:
        try:
            return table[text]
        except KeyError:
            raise MissingQueryVectors(f"미리 계산한 벡터가 없는 문장: {text[:60]!r}") from None

    return source
