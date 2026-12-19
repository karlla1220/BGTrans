"""용어집 표제어 정규화. 적재(`scripts/build_lancedb.py`)와 질의 쪽 검색이 같은 함수를 쓴다.

두 방식의 키를 모두 만든다: Snowball(Porter2) 어간(`lemma_key`)과 3차 접미사 규칙(`lemma_key_suffix`).
질의 쪽 사전 매칭(E1)은 두 키의 합집합으로 찾는다. 키가 다르게 만들어지면 적중이 조용히 줄어들므로
적재와 질의는 이 모듈의 함수만 쓴다.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Sequence

import snowballstemmer

TEMPLATE_RX = re.compile(r"\bX\b|\[|\.\.\.|\(s\)")
STOP = frozenset(
    "a an the of to in on at by for with and or is are was be been it its this that as from into "
    "when if then each may do not no any all one or your you their they he she his her who which "
    "what must can will".split()
)
# Snowball 어간 추출기는 낱말을 처리하는 동안 내부 상태를 바꿔 스레드끼리 나눠 쓰면 깨진다(IndexError, 2026-12-07
# 문서 동시 번역). 스레드마다 하나씩 둔다
_STEMMERS = threading.local()


def _stemmer():
    if not hasattr(_STEMMERS, "en"):
        _STEMMERS.en = snowballstemmer.stemmer("english")
    return _STEMMERS.en


def norm_tokens(s: str) -> list[str]:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"'s\b", "", s)
    return re.findall(r"[a-z0-9]+", s.lower())


def suffix_lemma(w: str) -> str:
    """3차 `build_runs.lemma`: 접미사 규칙."""
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def suffix_key(tokens: list[str]) -> tuple[str, ...]:
    return tuple(suffix_lemma(t) for t in tokens)


def snowball_key(tokens: list[str]) -> tuple[str, ...]:
    return tuple(_stemmer().stemWords(tokens))


KeyFn = Callable[[list[str]], tuple[str, ...]]


def make_variants(src: str, extra: Sequence[str] = ()) -> list[str]:
    """3차 `build_runs.variants`: 원문, 괄호 제거형, 쉼표·슬래시로 나뉜 짧은 표기. 원문이 맨 앞.

    `extra`는 사람이 정한 추가 표기(게임 용어 `match_variants`, 예: Engage Action의 동사 "engage")다.
    """
    out = {src, *extra}
    no_paren = re.sub(r"\s*\([^)]*\)", "", src).strip()
    if no_paren:
        out.add(no_paren)
    for base in list(out):
        parts = [p.strip() for p in re.split(r"[,/]", base) if p.strip()]
        if len(parts) >= 2 and all(len(p.split()) <= 2 for p in parts):
            out.update(parts)
    return [src] + sorted(out - {src}, key=lambda v: (len(v), v))


def lemma_keys(src: str, key_fn: KeyFn, extra: Sequence[str] = ()) -> list[str]:
    """변형마다 표제어 열을 공백으로 이은 키. 불용어만 있거나 비면 뺀다. 템플릿은 빈 목록(E3가 맡는다)."""
    if TEMPLATE_RX.search(src):
        return []
    keys: list[str] = []
    for v in make_variants(src, extra):
        toks = norm_tokens(v)
        if not toks or all(t in STOP for t in toks):
            continue
        k = " ".join(key_fn(toks))
        if k not in keys:
            keys.append(k)
    return keys


def tm_chunks_of(text: str, *, keep_traits: bool = False) -> list[str]:
    """TM 문장의 Dense 청크(v2 `run_dense_t.chunks(fine=False, lang="en")`). 전체 문장이 맨 앞이고 문장·절 단위가 뒤따른다.

    `keep_traits`면 `[[특성]]` 표지를 남긴다(짝의 원문으로 쓸 조각. Dense 청크는 표지를 지운다)."""
    t = re.sub(r"<[^>]+>" if keep_traits else r"<[^>]+>|\[\[|\]\]", " ", text)
    t = re.sub(r"\s+", " ", t).strip()
    sep = r"(?<=[.!?。])\s+|\n+|[;:]\s+|\s[-–—]\s"
    parts = [p.strip() for p in re.split(sep, t) if p and len(p.strip()) >= 2]
    return list(dict.fromkeys([t] + parts))


CLAUSE_SEP = r"(?<=[.!?。])\s+|\n+|[;:]\s+|\s[-–—]\s"
CLAUSE_MIN_WORDS = 3


def query_clauses(text: str, min_words: int = CLAUSE_MIN_WORDS) -> list[str]:
    """질의 문장을 절로 나눈다(TM 절 몫). 문서 쪽 `tm_chunks`는 그대로 두고 질의만 나눈다.

    문장·쌍점·쌍반점·대시에서 자르고, 쉼표는 나열(X, Y, or Z)이 아닐 때만 자른다(한두 낱말 조각과 그 뒤를 잇는
    or/and 조각은 앞 조각에 붙인다). 괄호 안은 따로 뗀 절로 둔다. `min_words`보다 짧은 절은 버린다.
    문장 전체로 고른 TM에 없는 구절(take 1 damage, it attacks you)을 절마다 찾기 위해 쓴다(`experiments/tm_clause/`).
    """
    t = re.sub(r"<[^>]+>|\[\[|\]\]", " ", text)
    t = re.sub(r"\s+", " ", t).strip()
    parens = re.findall(r"\(([^()]*)\)", t)
    t = re.sub(r"\([^()]*\)", " ", t)
    parts: list[str] = []
    for sent in re.split(CLAUSE_SEP, t):
        merged: list[str] = []
        listing = False
        for p in (x.strip() for x in re.split(r",\s+", sent)):
            short = len(p.split()) <= 2
            cont = listing and re.match(r"(or|and)\b", p)
            if merged and (short or cont):
                merged[-1] += ", " + p
                listing = short or bool(cont and len(p.split()) <= 2)
            else:
                merged.append(p)
                listing = False
        parts += merged
    parts = [p.strip(" .()") for p in parts + parens]
    return list(dict.fromkeys(p for p in parts if len(p.split()) >= min_words))


def clean_text(s: str) -> str:
    """v2 `build_v2.clean_text`와 같다. HTML 태그와 `[[ ]]`를 걷어 낸다."""
    if not s:
        return ""
    s = re.sub(r"</?(?:b|i|em|strong|u|span)[^>]*>", "", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\[\[|\]\]", "", s)
    return re.sub(r"\s+", " ", s).strip()
