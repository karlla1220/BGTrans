"""용어집 사전 매칭: E1(표제어 열 매칭)과 E3(템플릿 매칭).

DB(`glossary` 테이블)의 `lemma_key`(Snowball)와 `lemma_key_suffix`(3차 접미사 규칙) 두 열을
합집합으로 찾는다. 겹치는 구간은 최장 일치 규칙으로 정리한다: 더 긴 적중 구간에 완전히 포함되는
짧은 적중은 버린다. 템플릿(`Deal X damage`, `Fight [...]`, `Discard...`)은 E3가 정규식으로 맡는다.

순수 함수와 데이터 클래스만 둔다. 입출력은 `load_dictionary_rows`가 한 번 한다.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.retrieval.normalize import norm_tokens, snowball_key, suffix_key

# 키 공간 이름: 질의 쪽 어간 열도 같은 이름의 방식으로 만든다.
KEY_SPACES = ("snowball", "suffix")
_ROW_COLUMNS = {"snowball": "lemma_key", "suffix": "lemma_key_suffix"}
_KEY_FNS = {"snowball": snowball_key, "suffix": suffix_key}


@dataclass(frozen=True, slots=True)
class DictionaryHit:
    """사전 적중 하나. `length`는 적중한 표제어 열의 단어 수(E3는 0)이고 `start`는 질의 안 첫 단어 위치."""

    id: str
    length: int
    start: int


@dataclass(frozen=True, slots=True)
class GlossaryDictionary:
    """E1 색인과 E3 템플릿. 만든 뒤에는 바꾸지 않는다."""

    index: Mapping[str, Mapping[tuple[str, ...], tuple[str, ...]]]
    max_len: int
    templates: tuple[tuple[str, re.Pattern[str]], ...]
    cls_of: Mapping[str, str]
    order: Mapping[str, int]


def load_dictionary_rows(glossary_table) -> list[dict[str, Any]]:
    """`glossary` 테이블에서 사전에 필요한 열만 읽는다(1,637행)."""
    cols = ["id", "cls", "source_text", "lemma_key", "lemma_key_suffix", "is_template"]
    return glossary_table.search().select(cols).limit(1_000_000).to_arrow().to_pylist()


def build_dictionary(
    rows: Iterable[Mapping[str, Any]], key_spaces: Sequence[str] = KEY_SPACES
) -> GlossaryDictionary:
    """행 목록(`load_dictionary_rows`의 결과)으로 사전을 만든다."""
    index: dict[str, dict[tuple[str, ...], list[str]]] = {ks: {} for ks in key_spaces}
    templates: list[tuple[str, re.Pattern[str]]] = []
    cls_of: dict[str, str] = {}
    order: dict[str, int] = {}
    max_len = 1
    for n, row in enumerate(rows):
        gid = row["id"]
        cls_of[gid] = row["cls"]
        order[gid] = n
        if row["is_template"]:
            pat, prefix = template_pattern(row["source_text"])
            templates.append(
                (gid, re.compile(r"(?<![a-z0-9])" + pat + ("" if prefix else r"(?![a-z0-9])")))
            )
            continue
        for ks in key_spaces:
            for key in row[_ROW_COLUMNS[ks]]:
                seq = tuple(key.split(" "))
                max_len = max(max_len, len(seq))
                ids = index[ks].setdefault(seq, [])
                if gid not in ids:
                    ids.append(gid)
    return GlossaryDictionary(
        index={ks: {k: tuple(v) for k, v in d.items()} for ks, d in index.items()},
        max_len=max_len,
        templates=tuple(templates),
        cls_of=cls_of,
        order=order,
    )


def template_pattern(src: str) -> tuple[str, bool]:
    """3차 `build_runs.tmpl_pattern`. 반환: (정규식 본문, 끝이 `...`라 뒤 경계를 두지 않는지)."""
    s = src
    prefix = False
    s = s.replace("[...]", " \x01 ")
    s = re.sub(r"[+-]X\b", " \x03 ", s)  # +X·-X는 수치 자리: 숫자(또는 x)만 받는다('+1 fight'는 되고 'to fight'는 안 된다)
    if s.rstrip().endswith("..."):
        prefix = True
        s = s.rstrip()[:-3]
    s = s.replace("(s)", "\x02")
    s = s.replace('"', " ").replace("'", "")
    toks = re.findall(r"[A-Za-z0-9]+|\x01|\x02|\x03", s)
    pieces: list[tuple[str, bool]] = []
    for t in toks:
        if t == "X":
            pieces.append(("[a-z0-9]+", False))
        elif t == "\x01":
            pieces.append(("(?:[a-z0-9]+\\s+){0,3}[a-z0-9]+", False))
        elif t == "\x03":
            pieces.append(("(?:[0-9]+|x)", False))
        elif t == "\x02":
            pieces.append(("s?", True))
        else:
            pieces.append((re.escape(t.lower()), False))
    pat = ""
    for i, (r, attach) in enumerate(pieces):
        if i == 0:
            pat = r
        elif attach:
            pat += r
        else:
            pat += r"\s+" + r
    return pat, prefix


def match_dictionary(
    text: str, dictionary: GlossaryDictionary, *, drop_contained: bool = True
) -> list[DictionaryHit]:
    """E1. 질의의 표제어 열에서 용어집 표제어 열을 찾는다.

    `drop_contained=True`(3차 규칙)는 더 긴 적중 구간에 완전히 포함되는 짧은 적중을 버린다.
    `False`는 모든 적중을 남긴다(재현율 우선: 긴 용어 안의 짧은 용어도 정답인 경우가 있다).
    반환은 단어 수가 긴 것부터, 같으면 질의 안 앞 위치, 같으면 용어집 순서다(결정적).
    같은 용어가 여러 구간에 나오면 가장 긴 적중 하나만 남긴다.
    """
    tokens = norm_tokens(text)
    stems = {ks: _KEY_FNS[ks](tokens) for ks in dictionary.index}
    spans: dict[tuple[int, int, str], None] = {}
    for ks, idx in dictionary.index.items():
        q = stems[ks]
        for i in range(len(q)):
            for length in range(1, min(dictionary.max_len, len(q) - i) + 1):
                for gid in idx.get(q[i : i + length], ()):
                    spans[(length, i, gid)] = None
    ordered = sorted(spans, key=lambda s: (-s[0], s[1], dictionary.order[s[2]]))
    accepted: list[tuple[int, int, str]] = []
    for length, i, gid in ordered:
        j = i + length
        # 더 긴 적중 구간에 완전히 포함되면 버린다.
        if drop_contained and any(
            al > length and ai <= i and ai + al >= j for al, ai, _ in accepted
        ):
            continue
        accepted.append((length, i, gid))
    best: dict[str, DictionaryHit] = {}
    for length, i, gid in accepted:
        if gid not in best:  # accepted가 이미 길이 순이므로 처음 나온 것이 가장 길다
            best[gid] = DictionaryHit(id=gid, length=length, start=i)
    return list(best.values())


def match_templates(text: str, dictionary: GlossaryDictionary) -> list[DictionaryHit]:
    """E3. 정규화한 질의에 템플릿 정규식을 적용한다. 용어집 순서대로 반환한다."""
    normalized = " ".join(re.findall(r"[a-z0-9]+", text.lower()))
    return [
        DictionaryHit(id=gid, length=0, start=m.start())
        for gid, rx in dictionary.templates
        if (m := rx.search(normalized))
    ]


def dictionary_head(
    text: str, dictionary: GlossaryDictionary, cls: str
) -> tuple[list[str], list[str]]:
    """한 클래스의 사전 적중 ID. 반환: (E3 적중, E1 적중)."""
    e3 = [h.id for h in match_templates(text, dictionary) if dictionary.cls_of[h.id] == cls]
    e1 = [h.id for h in match_dictionary(text, dictionary) if dictionary.cls_of[h.id] == cls]
    return e3, e1
