"""규칙서·FAQ의 영어-대상 언어 짝을 만든다.

- 규칙 참조 안내서: 영어(ArkhamDB `/rules`)와 대상 언어(허브 `raw/rule_reference.html`)는 같은 항목 id
  (`<h2 id="Alert">`)를 쓴다. 항목마다 문단(`p`, `li`)을 뜻 유사도로 순서를 지키며 맞춘다(`align_monotonic`).
- FAQ: 영어(ArkhamDB `/faqs/<n>`)는 카드 코드별 Q/A 목록, 대상 언어(허브 `json/faq.json`)는 카드 코드 목록을 가진
  항목이다. 카드 코드가 겹치는 것끼리 뜻 유사도가 높은 짝을 고른다(`match_best`).

유사도 행렬은 호출하는 쪽이 만든다(이 모듈은 서버를 부르지 않는다).
"""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

BOUNDARY_RE = re.compile(r"<(/?)(p|li|ul|ol|blockquote|div|table|tr|td|th|nav)\b([^>]*)>", re.I)
HEAD_RE = re.compile(r"(<h[1-4][^>]*\bid=\"[^\"]+\"[^>]*>)")
CLASS_RE = re.compile(r'class="([^"]*)"')
FAQ_TAIL_RE = re.compile(r"\s*\((?:Official )?FAQ[^)]*\)\s*$", re.I)
# ArkhamDB 규칙 문단 앞의 출처 표시: "(Added in FAQ, section ..., v2.5)", "(Here begin the expanded rules. ...)"
EN_NOTE_RE = re.compile(r"^\((?:Added|Expanded|Changed|Here begin)\b[^)]*\)\s*")
LINK_ONLY_MAX = 12  # 링크를 뺀 나머지 글자가 이 이하면 상호 참조 문단으로 보고 버린다


@dataclass
class Block:
    """항목 안 문단 하나. `classes`는 문단과 그 안 요소의 class(허브는 확장 코드·예시를 class로 표시한다)."""

    text: str
    classes: list[str] = field(default_factory=list)


def clean_html(fragment: str) -> str:
    """태그를 지우고 공백을 하나로 모은다. 아이콘 글리프 span은 `[이름]`으로 남긴다."""
    s = re.sub(r'<span class="icon-([a-z_]+)"[^>]*>\s*</span>', r"[\1]", fragment)
    s = re.sub(r"<br\s*/?>", "\n", s)
    s = re.sub(r"<[^>]+>", "", s)
    s = html.unescape(s)
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    return "\n".join(line.strip() for line in s.split("\n") if line.strip())


def strip_noise(page: str) -> str:
    """스크립트·스타일·주석을 지우고, 사이트 꼬리(`<footer>` 이후: 연락처, 카드 창 등)를 잘라 낸다."""
    page = re.sub(r"<script.*?</script>|<style.*?</style>|<!--.*?-->", "", page, flags=re.S)
    return re.split(r"<footer\b", page, maxsplit=1)[0]


def fragments(body: str) -> list[tuple[str, str, str, int]]:
    """블록 태그(여는 것과 닫는 것 모두) 사이의 조각. 반환: (조각, 조각을 연 태그 이름, 그 속성, blockquote 깊이).
    닫히지 않은 `<p>`도 다음 블록 태그에서 끊는다. 태그 이름은 닫는 태그 뒤 조각이면 빈 문자열이다."""
    out: list[tuple[str, str, str, int]] = []
    tag, attrs, depth, start = "", "", 0, 0
    for m in BOUNDARY_RE.finditer(body):
        out.append((body[start : m.start()], tag, attrs, depth))
        closing, name = bool(m.group(1)), m.group(2).lower()
        if name == "blockquote":
            depth = max(0, depth + (-1 if closing else 1))
        tag, attrs = ("", "") if closing else (name, m.group(3))
        start = m.end()
    out.append((body[start:], tag, attrs, depth))
    return out


def rule_sections(page: str) -> dict[str, list[Block]]:
    """`{항목 id: 문단 목록}`. 문단은 블록 태그(`p`, `li`, `ul`, `blockquote` 등) 사이의 글이다(ArkhamDB 페이지는
    `<p>`를 닫지 않는 곳이 있어 닫는 태그를 기다리지 않는다). 링크뿐인 상호 참조 문단(허브의 `추가 참고: <a ...>`)은 뺀다."""
    parts = HEAD_RE.split(strip_noise(page))
    out: dict[str, list[Block]] = {}
    for i in range(1, len(parts), 2):
        sid = re.search(r'\bid="([^"]+)"', parts[i]).group(1)  # type: ignore[union-attr]
        body = re.split(r"</h[1-4]>", parts[i + 1], maxsplit=1)[-1]
        blocks = []
        for frag, _tag, attrs, _depth in fragments(body):
            text = EN_NOTE_RE.sub("", clean_html(frag))
            rest = clean_html(re.sub(r"<a\b.*?</a>", "", frag, flags=re.S))
            if "<a " in frag and len(rest) <= LINK_ONLY_MAX:
                continue
            if text:
                classes = CLASS_RE.findall(attrs) + CLASS_RE.findall(frag)
                blocks.append(Block(text, sorted({c for cs in classes for c in cs.split()})))
        out[sid] = blocks
    return out


def faq_entries_en(page: str) -> list[dict]:
    """ArkhamDB FAQ 한 쪽: `[{code, text, updated}]`. 꼬리의 `(Official FAQ v2.5, ...)`는 뗀다."""
    out = []
    for art in re.finditer(
        r'data-code="(\d+)"[^>]*class="card-tip card-name".*?<div class="review-text2">(.*?)</div>'
        r'.*?<time datetime="([^"]+)"',
        strip_noise(page),
        re.S,
    ):
        code, body, updated = art.groups()
        for li in re.findall(r"<li>(.*?)</li>", body, re.S):
            text = FAQ_TAIL_RE.sub("", clean_html(li)).strip()
            if text:
                out.append({"code": code, "text": text, "updated": updated[:10]})
    return out


def faq_entries_tgt(faq: dict[str, dict]) -> list[dict]:
    """허브 `faq.json`: `[{id, codes, text}]`. 질문·답 형식은 `Q: ... A: ...`로 이어 영어 쪽 모양에 맞춘다."""
    out = []
    for fid, v in faq.items():
        if "question_text" in v:
            text = f"Q: {v['question_text']} A: {v['answer_text']}"
        else:
            text = v.get("text", "")
        text = clean_html(text)
        if text:
            out.append({"id": fid, "codes": list(v.get("card_list") or []), "text": text})
    return out


def align_monotonic(
    sim: np.ndarray, threshold: float, skip: float = 0.0
) -> list[tuple[int, int, float]]:
    """순서를 지키는 1:1 정렬(건너뛰기 허용). 반환: (영어 i, 대상 j, 유사도), 유사도가 `threshold` 이상인 짝만.

    점수 = 짝지은 칸의 (유사도 - threshold) 합을 최대로 하는 DP. 건너뛰기 점수는 `skip`.
    """
    n, m = sim.shape
    gain = sim - threshold
    dp = np.zeros((n + 1, m + 1))
    back = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0: 짝, 1: 영어 건너뜀, 2: 대상 건너뜀
    dp[1:, 0] = skip * np.arange(1, n + 1)
    back[1:, 0] = 1
    dp[0, 1:] = skip * np.arange(1, m + 1)
    back[0, 1:] = 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cand = (dp[i - 1, j - 1] + gain[i - 1, j - 1], dp[i - 1, j] + skip, dp[i, j - 1] + skip)
            k = int(np.argmax(cand))
            dp[i, j], back[i, j] = cand[k], k
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        k = back[i, j]
        if k == 0:
            if sim[i - 1, j - 1] >= threshold:
                pairs.append((i - 1, j - 1, float(sim[i - 1, j - 1])))
            i, j = i - 1, j - 1
        elif k == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def match_best(sim: np.ndarray, threshold: float) -> list[tuple[int, int, float]]:
    """순서 없이 1:1로 유사도 높은 짝부터 고른다(탐욕). 반환: (영어 i, 대상 j, 유사도)."""
    order = np.dstack(np.unravel_index(np.argsort(-sim, axis=None), sim.shape))[0]
    used_i: set[int] = set()
    used_j: set[int] = set()
    out = []
    for i, j in order:
        if sim[i, j] < threshold:
            break
        if i in used_i or j in used_j:
            continue
        used_i.add(int(i))
        used_j.add(int(j))
        out.append((int(i), int(j), float(sim[i, j])))
    return sorted(out)


def faq_candidates(
    en: Sequence[dict], tgt: Sequence[dict]
) -> dict[str, tuple[list[int], list[int]]]:
    """카드 코드별 (영어 항목 번호, 대상 항목 번호). 양쪽에 다 있는 코드만."""
    by_en: dict[str, list[int]] = {}
    for i, e in enumerate(en):
        by_en.setdefault(e["code"], []).append(i)
    by_tgt: dict[str, list[int]] = {}
    for j, t in enumerate(tgt):
        for c in t["codes"]:
            by_tgt.setdefault(c, []).append(j)
    return {c: (by_en[c], by_tgt[c]) for c in by_en if c in by_tgt}
