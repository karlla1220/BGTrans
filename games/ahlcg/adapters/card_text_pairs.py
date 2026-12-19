"""한국어판 허브에 실린 공식 카드 문구를 영어 카드 문장과 짝짓는다.

공개 자료에 조우·시나리오 카드의 공식 번역이 없어서, 허브의 정오표·FAQ·카드 목록에 인용된 카드 문구가 사실상 유일한
창구다. 대상 언어 조각마다 후보 카드(코드)를 정하고, 그 카드의 영어 칸과 칸의 문장·절 조각 중 뜻이 가장 가까운 것과
짝짓는다(유사도 행렬은 호출하는 쪽이 만든다).

- 정오표(`raw/errata.html`): 표의 개정 문구 칸만 쓴다(기존·1쇄 문구는 틀린 쪽이다). 후보 카드는 칸 안 `([팩] 번호)`,
  그 행 머리, 항목 제목(`h3`)의 `[팩] 번호`와 id 순으로 찾는다.
- FAQ(`json/faq.json`): 본문의 큰따옴표 인용(“…”, "…") 중 대상 언어 글자가 있는 것. 후보 카드는 항목의 `card_list`.
- 카드 목록(`json/encounter_cards.json`): 칸 값이 대상 언어인 것은 같은 코드·같은 칸의 영어와 바로 짝짓는다.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable, Mapping

from games.ahlcg.adapters.rule_pairs import clean_html, strip_noise
from src.retrieval.normalize import tm_chunks_of

# 허브의 팩 기호 → 카드 코드 앞자리. 번호 N이면 코드는 앞자리 + 세 자리 N(캠페인 확장은 500을 더한다)
CODE_PREFIX: Mapping[str, tuple[str, int]] = {
    "core": ("01", 0), "rcore": ("01", 0), "tdl": ("02", 0), "tpc": ("03", 0), "tfa": ("04", 0),
    "tcu": ("05", 0), "tde": ("06", 0), "tic": ("07", 0), "eoep": ("08", 0), "eoec": ("08", 500),
    "tskp": ("09", 0), "tskc": ("09", 500), "fhvp": ("10", 0), "fhvc": ("10", 500), "tdcp": ("11", 0),
    "tdcc": ("11", 500), "rtdl": ("51", 0), "rtpc": ("52", 0), "rtfa": ("53", 0), "rtcu": ("54", 0),
    "nc": ("601", 0), "hw": ("602", 0), "wh": ("603", 0), "jf": ("604", 0), "sc": ("605", 0),
}  # fmt: skip
CARD_REF_RE = re.compile(
    r"\[([a-z]+)\]\s*((?:\d+[ab]?(?:\s*[-~]\s*\d+)?(?:\([^)]*\))?\s*(?:&|,)?\s*)+)"
)
CARD_REF_STRIP_RE = re.compile(r"\s*\(\s*\[[a-z]+\][^)]*?(?:\([^)]*\)[^)]*?)*\)")
EN_FIELDS = ("name", "subname", "back_name", "text", "back_text", "flavor", "back_flavor", "traits")
QUOTE_RE = re.compile(r"[“\"]([^”\"]{6,})[”\"]")


def codes_in(text: str) -> list[str]:
    """`[core] 61 & 190, [tpc] 236`, `[tpc] 168-170`, `[tic] 330a(#25a)` 같은 표기에서 카드 코드."""
    out: list[str] = []
    for pack, nums in CARD_REF_RE.findall(text):
        if pack not in CODE_PREFIX:
            continue
        prefix, offset = CODE_PREFIX[pack]
        width = 5 - len(prefix)
        nums = re.sub(r"\([^)]*\)", "", nums)
        for a, suffix, b in re.findall(r"(\d+)([ab]?)(?:\s*[-~]\s*(\d+))?", nums):
            for n in range(int(a), int(b or a) + 1):
                out.append(f"{prefix}{n + offset:0{width}d}{suffix}")
    return list(dict.fromkeys(out))


def strip_card_refs(text: str) -> str:
    return CARD_REF_STRIP_RE.sub("", text).strip()


def errata_snippets(page: str) -> list[dict]:
    """정오표의 개정 문구 칸. 반환: `[{text, codes, section, entry}]`. 후보 코드가 없는 칸(캠페인 안내서)은 뺀다."""
    out = []
    body = strip_noise(page)
    for sec in re.split(r'(?=<h2 id=")', body)[1:]:
        section = re.match(r'<h2 id="([^"]+)"', sec).group(1)  # type: ignore[union-attr]
        for entry in re.split(r"(?=<h3 )", sec)[1:]:
            head = re.match(r'<h3 id="([^"]+)"[^>]*>(.*?)</h3>', entry, re.S)
            if not head:
                continue
            entry_codes = codes_in(html.unescape(head.group(2)))
            if re.fullmatch(r"\d{5}[ab]?", head.group(1)):
                entry_codes.append(head.group(1))
            for table in re.findall(r"<table.*?</table>", entry, re.S):
                rows = re.findall(r"<tr>(.*?)</tr>", table, re.S)
                if not rows:
                    continue
                heads = [clean_html(h) for h in re.findall(r"<th[^>]*>(.*?)</th>", rows[0], re.S)]
                if not any("개정" in h for h in heads):
                    continue
                for r in rows[1:]:
                    tds = re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)
                    if len(tds) < 2:
                        continue
                    row_head = " ".join(
                        clean_html(h) for h in re.findall(r"<th[^>]*>(.*?)</th>", r, re.S)
                    )
                    raw = clean_html(tds[-1])
                    codes = codes_in(raw) or codes_in(row_head) or entry_codes
                    text = strip_card_refs(raw)
                    if text and codes:
                        out.append({"text": text, "codes": list(dict.fromkeys(codes)), "section": section,
                                    "entry": head.group(1)})  # fmt: skip
    return out


def faq_quote_snippets(faq: Mapping[str, dict], has_target: re.Pattern[str]) -> list[dict]:
    """FAQ 본문의 큰따옴표 인용 중 대상 언어 글자가 있는 것. 반환: `[{text, codes, section, entry}]`."""
    out = []
    for fid, v in faq.items():
        codes = list(v.get("card_list") or [])
        body = " ".join(
            clean_html(v.get(k) or "") for k in ("text", "question_text", "answer_text")
        )
        for q in QUOTE_RE.findall(body):
            q = q.strip()
            if codes and has_target.search(q):
                out.append({"text": q, "codes": codes, "section": "faq", "entry": fid})
    return list({(x["text"], tuple(x["codes"])): x for x in out}.values())


def hub_card_pairs(
    cards: Iterable[dict], en_cards: Mapping[str, dict], has_target: re.Pattern[str]
) -> list[dict]:
    """허브 카드 목록에서 칸 값이 대상 언어인 것을 같은 코드·칸의 영어와 짝짓는다. 반환: `[{en, tgt, code, field}]`."""
    out = []
    for c in cards:
        en = en_cards.get(c["code"])
        if not en:
            continue
        for f in ("text", "back_text", "flavor", "back_flavor"):
            tgt, src = c.get(f), en.get(f)
            if tgt and src and has_target.search(tgt):
                out.append({"en": src, "tgt": clean_html(tgt), "code": c["code"], "field": f})
    return out


def resolve_card(en_cards: Mapping[str, dict], code: str) -> dict | None:
    c = en_cards.get(code)
    if c and c.get("duplicate_of"):
        c = en_cards.get(c["duplicate_of"])
    return c


def en_candidates(
    en_cards: Mapping[str, dict], codes: Iterable[str]
) -> list[tuple[str, str, str, str]]:
    """후보 카드들의 영어 칸 전체, 칸의 줄(능력 하나), 문장·절 조각.

    반환: `[(코드, 칸, 짝짓기용 글, 짝의 원문)]`(짝짓기용 글 중복 없음). 문장·절 조각은 Dense 청크 그대로 짝짓고,
    짝의 원문에는 `[[특성]]` 표지를 남긴 같은 자리의 조각을 쓴다(표지가 지워지면 전처리가 특성을 못 알아본다).
    """
    out: dict[str, tuple[str, str, str, str]] = {}
    for code in codes:
        c = resolve_card(en_cards, code)
        if not c:
            continue
        for f in EN_FIELDS:
            v = c.get(f)
            if not v:
                continue
            lines = [x.strip() for x in v.split("\n") if x.strip()]
            plain, marked = tm_chunks_of(v), tm_chunks_of(v, keep_traits=True)
            if len(plain) != len(marked):
                raise ValueError(f"표지를 남긴 조각 수가 다르다: {c['code']} {f}")
            pieces = [(x, x) for x in [v, *lines]] + list(zip(plain, marked, strict=True))
            for match, piece in pieces:
                out.setdefault(match, (c["code"], f, match, piece))
    return list(out.values())
