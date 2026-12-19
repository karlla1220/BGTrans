"""번역이 없는 용어(특성·능력 키워드)의 번역 후보를 만들기 위한 자료 묶음과 프롬프트(언어 무관).

모델 호출은 하지 않는다(`games/ahlcg/scripts/propose_term_translations.py`가 한다). 여기서는:
- 자료 모으기: 규칙 정의(규칙서·ArkhamCards 캠페인 안내서), 관련 카드, 관련 TM, 다른 언어 번역,
  대상 언어에서 이미 쓰이는 용어 목록
- 프롬프트 조립: 이 모듈 전용 지침(`SYSTEM_TEMPLATE`) + 게임 프로필. 기본 번역 파이프라인과 별개다.
  시스템 프롬프트(지침·확정 용어·이미 쓰이는 용어)는 실행 동안 고정해 프롬프트 캐시를 받고, 용어별 과제·자료는 사용자 메시지로 보낸다
- 결과 검사: 후보가 이미 쓰이는 용어와 겹치는지
- 큐레이션 파일 반영: 후보를 확정 안 된 목록으로 넣는다(사람이 `keywords curate`로 확정한다)

모델 선택과 지침은 2026-11-29 시험(`experiments/term_gen/`)에서 정했다: 공식과의 일치보다, 공식이 없을 때
공식으로 받아들여질 만한 적절함과 다른 용어와 헷갈리지 않는 고유함을 본다. 자료를 많이 줄수록 좋아진다.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.data_generation.keywords import CURATED_FLAG

KINDS = ("trait", "keyword")
MAX_CARDS = 4
MAX_TM = 3
MAX_MENTIONS = 4
CARD_TEXT_FIELDS = ("text", "back_text", "flavor", "back_flavor")
OTHER_LANGS = ("de", "fr", "es", "it", "zh", "ru")


@dataclass(frozen=True, slots=True)
class Sources:
    """자료 원천. 읽기는 `load_sources`가 한 번 한다."""

    pairs: list[dict[str, Any]]  # pairs.jsonl 행
    tm: list[dict[str, Any]]  # translation_memory_final.json
    rulebook_en: dict[str, str]  # 규칙서 제목 → 본문
    campaign_rules: list[tuple[str, str, str]]  # (경로, 제목 또는 "", 본문) — "X is a keyword" 문단 포함
    used_terms: dict[str, str]  # 대상 언어 용어 → 영어(이미 쓰이는 용어)
    confirmed: dict[str, str]  # 영어 → 확정된 대상 언어 용어(문체 기준)
    proper_nouns: dict[str, str] = field(default_factory=dict)  # 대상 언어 고유명사 → 영어(전체, 결과 검사용)
    cards: list[dict[str, Any]] = field(default_factory=list)  # 번역할 카드 묶음(영어 원문, `load_cards`)


@dataclass(slots=True)
class Bundle:
    term: str
    kind: str
    rules: list[str] = field(default_factory=list)
    cards: list[dict[str, Any]] = field(default_factory=list)
    tm: list[dict[str, str]] = field(default_factory=list)
    other_languages: dict[str, str] = field(default_factory=dict)
    card_types: dict[str, int] = field(default_factory=dict)  # 용어가 붙은 카드의 종류별 수
    mentions: list[str] = field(default_factory=list)  # 카드 묶음 본문에서 용어가 나온 대목(특성 표시 [[...]] 밖)


# ----------------------------------------------------------------------------- 읽기
def _sections(md: str) -> dict[str, str]:
    out, head, body = {}, None, []
    for line in md.split("\n") + ["## END"]:
        if line.startswith("## ") or line.startswith("### "):
            if head:
                text = " ".join(x.strip() for x in body if x.strip())
                out[head] = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
            head, body = line.lstrip("# ").strip(), []
        else:
            body.append(line)
    return out


def _campaign_texts(root: Path) -> list[tuple[str, str, str]]:
    out = []

    def walk(x: Any, path: str) -> None:
        if isinstance(x, dict):
            if isinstance(x.get("text"), str):
                out.append((path, x.get("title") or "", x["text"]))
            for v in x.values():
                walk(v, path)
        elif isinstance(x, list):
            for v in x:
                walk(v, path)

    for f in sorted((root / "campaigns").rglob("*.json")):
        walk(json.loads(f.read_text(encoding="utf-8")), str(f.relative_to(root)))
    return out


def load_cards(path: Path) -> list[dict[str, Any]]:
    """임의의 카드 묶음: 카드 배열(ArkhamDB 형식) 또는 arkham.build 팬메이드 project.json."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    return doc if isinstance(doc, list) else doc["data"]["cards"]


def _trait_list(traits: str | None) -> list[str]:
    return [t.strip() for t in (traits or "").split(".") if t.strip()]


def unknown_traits(cards: Iterable[Mapping[str, Any]], known: Iterable[str]) -> list[str]:
    """카드 묶음의 특성 중 `known`(대소문자 무시)에 없는 것."""
    k = {x.lower() for x in known}
    return sorted({t for c in cards for t in _trait_list(c.get("traits")) if t.lower() not in k})


def _first_value(val: Any) -> str | None:
    if isinstance(val, list):
        vals = [v for v in val if v != CURATED_FLAG]
        return vals[0] if vals else None
    return val or None


def collect_used_terms(lang: str, glossaries: Iterable[Sequence[Mapping[str, Any]]]) -> dict[str, str]:
    """대상 언어에서 이미 쓰이는 용어 → 영어. 큐레이션 목록은 첫 값(선택값)을 쓴다."""
    used: dict[str, str] = {}
    for items in glossaries:
        for x in items:
            val = _first_value((x.get("translations") or {}).get(lang))
            if val and val.strip() and val.strip() != x["source_text"].strip():
                used.setdefault(val.strip().strip("~ "), x["source_text"])
    return used


def collect_confirmed(lang: str, items: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """확정된(`__CURATED__`) 값과 단일 문자열 값(큐레이션이 필요 없던 값)."""
    out = {}
    for x in items:
        v = (x.get("translations") or {}).get(lang)
        if isinstance(v, str) and v.strip() and v != x["source_text"]:
            out[x["source_text"]] = v
        elif isinstance(v, list) and v and v[-1] == CURATED_FLAG and len(v) > 1:
            out[x["source_text"]] = v[0]
    return out


PN_PROMPT_MAX_CHARS = 4  # 시스템 프롬프트에 넣는 고유명사: 공백 뺀 길이 이하(특성·키워드와 헷갈릴 수 있는 짧은 이름)


def load_sources(*, pairs_path: Path, tm_path: Path, rulebook_en: Path, arkhamcards: Path, lang: str,
                 glossary_files: Sequence[Path], style_file: Path, proper_nouns_file: Path | None = None,
                 cards_file: Path | None = None) -> Sources:  # fmt: skip
    pairs = [json.loads(line) for line in pairs_path.read_text(encoding="utf-8").split("\n") if line.strip()]  # splitlines는 문자열 안의 U+2028에서도 자른다
    glossaries = [json.loads(p.read_text(encoding="utf-8")) for p in glossary_files]
    style = json.loads(style_file.read_text(encoding="utf-8"))
    return Sources(
        pairs=pairs,
        tm=json.loads(tm_path.read_text(encoding="utf-8")),
        rulebook_en=_sections(rulebook_en.read_text(encoding="utf-8")),
        campaign_rules=_campaign_texts(arkhamcards),
        used_terms=collect_used_terms(lang, glossaries),
        confirmed=collect_confirmed(lang, style),
        proper_nouns=collect_used_terms(lang, [json.loads(proper_nouns_file.read_text(encoding="utf-8"))])
        if proper_nouns_file
        else {},
        cards=load_cards(cards_file) if cards_file else [],
    )


# ----------------------------------------------------------------------------- 자료 모으기
def _term_rx(term: str) -> re.Pattern[str]:
    base = re.sub(r"\s+X$", "", term)
    return re.compile(r"\b" + re.escape(base) + r"\b", re.I)


def build_bundle(term: str, kind: str, src: Sources, lang: str) -> Bundle:
    if kind not in KINDS:
        raise ValueError(f"kind는 {KINDS} 중 하나다: {kind}")
    rx = _term_rx(term)
    b = Bundle(term=term, kind=kind)
    # 규칙: 규칙서 제목이 용어로 시작하는 항목, 캠페인 안내서의 제목 일치나 "X is a keyword" 문단
    for head, text in src.rulebook_en.items():
        if re.match(re.escape(re.sub(r"\s+X$", "", term)) + r"\b", head, re.I) and text:
            b.rules.append(f"[Rules Reference: {head}] {text}")
    for path, title, text in src.campaign_rules:
        if (title and rx.fullmatch(title.strip())) or re.match(re.escape(term) + r" is a keyword", text, re.I):
            b.rules.append(f"[{path}] {text}")
    b.rules = list(dict.fromkeys(b.rules))[:4]
    # 관련 카드: 특성은 traits 칸, 키워드는 본문 키워드 줄(줄 첫머리 "Term." 또는 "Term N.").
    # 번역할 카드 묶음을 먼저 본다(새 확장의 용어는 공식 카드에 없다). 종류별 수는 붙은 카드 모두에서 센다.
    kw_body = re.escape(re.sub(r"\s+X$", "", term)) + r"( \d+| X| \([^)]*\))?\."
    kw_line = re.compile(r"(^|\n|\. )" + kw_body)
    kw_start = re.compile(kw_body)

    def hit(traits: str | None, texts: Iterable[str | None]) -> bool:
        if kind == "trait":
            return term in _trait_list(traits)
        return any(t and kw_line.search(t) for t in texts)

    def add(card: dict[str, Any]) -> None:
        b.card_types[card["type"]] = b.card_types.get(card["type"], 0) + 1
        # 같은 카드의 재판·다른 수량은 한 장만
        if len(b.cards) < MAX_CARDS and not any(c["en"].get("name") == card["en"].get("name") for c in b.cards):
            b.cards.append(card)

    for c in src.cards:
        if hit(c.get("traits"), (c.get("text"), c.get("back_text"))):
            add({"code": c.get("code"), "type": c.get("type_code"),
                 "en": {k: c[k] for k in ("name", "traits", "text", "back_text") if c.get(k)}})  # fmt: skip
    by_card: dict[str, dict[str, dict[str, Any]]] = {}
    for p in src.pairs:
        if p["source"] == "arkhamdb_card":
            by_card.setdefault(p["key"], {})[p["field"]] = p
    for code, f in by_card.items():
        if not hit(f.get("traits", {}).get("en"), (f[k]["en"] for k in ("text", "back_text") if k in f)):
            continue
        add({"code": code, "type": f.get("name", {}).get("metadata", {}).get("type_code"),
             "en": {k: f[k]["en"] for k in ("name", "traits", "text", "back_text") if k in f},
             lang: {k: f[k]["translations"][lang] for k in ("name", "traits", "text") if k in f
                    and f[k]["status"].get(lang) == "translated"}})  # fmt: skip
    # 본문 언급: 같은 낱말이 이름처럼 쓰였는지(고유명사인지) 보이는 근거
    for c in src.cards:
        for fld in CARD_TEXT_FIELDS:
            text = re.sub(r"\[\[[^\]]*\]\]", "", re.sub(r"<[^>]+>", "", c.get(fld) or ""))
            for m in rx.finditer(text):
                snip = text[max(0, m.start() - 80) : m.end() + 80].replace("\n", " ").strip()
                if len(b.mentions) < MAX_MENTIONS and snip not in b.mentions:
                    b.mentions.append(snip)
    # 관련 TM: 용어가 들어 있고 대상 언어 번역이 있는 짧은 예문
    tms = [x for x in src.tm if lang in x["translations"] and rx.search(x["source_text"]) and len(x["source_text"]) < 260]
    tms.sort(key=lambda x: len(x["source_text"]))
    b.tm = [{"en": x["source_text"], lang: x["translations"][lang]} for x in tms[:MAX_TM]]
    # 다른 언어: 특성은 위치를 맞춘 번역, 키워드는 키워드 줄 첫 토막
    for f in by_card.values():
        if kind == "trait" and "traits" in f:
            en = [t.strip() for t in f["traits"]["en"].split(".") if t.strip()]
            if term not in en:
                continue
            for ol in OTHER_LANGS:
                if ol == lang or ol in b.other_languages or f["traits"]["status"].get(ol) != "translated":
                    continue
                tr = [t.strip() for t in f["traits"]["translations"][ol].replace("。", ".").split(".") if t.strip()]
                if len(tr) == len(en):
                    b.other_languages[ol] = tr[en.index(term)]
        elif kind == "keyword" and "text" in f and kw_start.match(f["text"]["en"]):
            for ol in OTHER_LANGS:
                if ol != lang and ol not in b.other_languages and f["text"]["status"].get(ol) == "translated":
                    b.other_languages[ol] = f["text"]["translations"][ol].split("\n")[0][:60]
    return b


# ----------------------------------------------------------------------------- 프롬프트
# 기본 번역 파이프라인(src/translation, markdown_and_prompt/core)과 별개다. 이 지침은 키워드·특성 같은 기반
# 번역 자료를 만들 때만 쓴다. 파이프라인 프롬프트를 고쳐도 여기는 바뀌지 않는다. 공유하는 것은 게임 프로필뿐이다.
#
# 프롬프트 캐시: 시스템 프롬프트는 한 번의 실행(같은 언어·같은 자료) 동안 바이트 단위로 같다
# (지침 → 형태 규칙 → 확정 용어 → 이미 쓰이는 용어, 모두 정렬). 용어마다 바뀌는 것은 사용자 메시지에만 둔다.
SYSTEM_TEMPLATE = """You are the terminology lead for the {lang_tgt_name} edition of {game_name} ({genre_tone}).
You coin {lang_tgt_name} terms for game keywords and card traits that have no official translation yet. Your terms
become fixed glossary entries: every later translation will use them verbatim, so each term must be one that players
would take for the official one.

Principles:
1. Rules fidelity: the term must match what the keyword or trait does in the rules, not just the dictionary meaning
   of the English word.
2. Uniqueness: the term must not reuse, or be confusable with, any {lang_tgt_name} term already in use (listed below)
   for a different meaning. Similar English words that the game distinguishes must get clearly different terms.
3. Register: {default_register}. Keywords and traits are short, fixed labels in the official rules register.
4. Form: choose by meaning, not by the English part of speech. If the term describes an innate quality of the card
   itself (its size, number, nature or attitude), use the {lang_tgt_name} adjectival modifier form rather than a bare
   noun stem. If it describes a behavior, ability, action or rules status, use a short noun. Either way the term must
   read naturally on its own, as a standalone word on the keyword or traits line, not as a fragment or a phrase.{examples}
5. Evidence: the user message gives rules text, related cards, translation memory and other languages' versions. Use
   them as evidence of meaning and usage; they may contain mistranslations or untranslated English, so judge rather
   than copy. Translation memory shows how the word was rendered inside particular sentences and titles, where
   translators adapt it to the context (adjectives especially change form and wording from context to context), so it
   is not a term definition and you need not follow it. Treat a {lang_tgt_name} rendering as an established term only
   when the official edition uses it as a label: on a keyword line, a traits line, or as a glossary entry.
6. Kind: first decide what the term names, from card_types, related_cards and mentions_in_card_text. A term that
   is the name of one specific thing (a ship, place, organization or person, typically also mentioned by name in card
   text) is a proper name: render it as that name is rendered in this edition (transliterated or translated like other
   names), so the same rendering serves the traits line and the mentions in text; do not translate its dictionary
   meaning. Otherwise it names a class or quality of the cards it is on; read it in the sense that fits those card
   types (a trait found only on locations describes places).
7. Write each reason in {lang_tgt_name}.

Confirmed {lang_tgt_name} terms (English → {lang_tgt_name}, style reference):
{confirmed}

Terms already used in the {lang_tgt_name} edition ({lang_tgt_name} (English)):
{used}

Short proper names in the {lang_tgt_name} edition ({lang_tgt_name} (English)). Reuse one only when the term refers to
the same named thing (e.g. a trait named after that place or group); otherwise choose a term that cannot be confused
with it:
{proper_nouns}

Return JSON only: {{"kind": "name" or "term", "best": "...", "candidates": [{{"term": "...", "reason": "..."}}]}} with 2-3
candidates, best first. "kind" is "name" for a proper name, "term" otherwise."""

TASKS = {
    "keyword": "an ability keyword as it appears on a card's keyword line (e.g. 'Keyword.' at the start of the text box) "
    "and when referred to in text",
    "trait": "a card trait as it appears on the traits line (e.g. 'Monster. Ghoul.') and inside [[...]] markers in text",
}


def form_examples(confirmed: Mapping[str, str], wanted: Sequence[str] = ("Haunted", "Hunter", "Fast")) -> str:
    ex = [f"{en} → '{confirmed[en]}'" for en in wanted if en in confirmed]
    return f"\n   Established examples: {', '.join(ex)}." if ex else ""


def render_system(game_profile: Path, src: Sources, lang_tgt_name: str) -> str:
    """실행 동안 바뀌지 않는 시스템 프롬프트(캐시 대상). 입력이 같으면 결과가 바이트 단위로 같다."""
    prof = json.loads(game_profile.read_text(encoding="utf-8"))
    return SYSTEM_TEMPLATE.format(
        lang_tgt_name=lang_tgt_name, game_name=prof["game_name"], genre_tone=prof["genre_tone"],
        default_register=prof["default_register"], examples=form_examples(src.confirmed),
        confirmed=json.dumps(dict(sorted(src.confirmed.items())), ensure_ascii=False),
        used="; ".join(f"{k} ({v})" for k, v in sorted(src.used_terms.items())),
        proper_nouns="; ".join(f"{k} ({v})" for k, v in sorted(src.proper_nouns.items())
                               if len(k.replace(" ", "")) <= PN_PROMPT_MAX_CHARS),
    )  # fmt: skip


def build_user_message(bundle: Bundle, lang_tgt_name: str, official: Mapping[str, int] | None = None) -> str:
    """용어마다 바뀌는 부분: 과제와 자료.

    `official`: 공식판이 이 용어를 여러 가지로 옮긴 경우 번역별 카드 수(`metadata.votes[lang]`).
    """
    materials = {"rules": bundle.rules, "card_types": bundle.card_types, "related_cards": bundle.cards,
                 "mentions_in_card_text": bundle.mentions, "related_tm": bundle.tm,
                 "other_languages": bundle.other_languages}  # fmt: skip
    conflict = ""
    if official:
        votes = ", ".join(f"'{t}' on {n} card(s)" for t, n in sorted(official.items(), key=lambda x: -x[1]))
        conflict = (
            f"\nThe official {lang_tgt_name} edition renders it inconsistently: {votes}. Choose the rendering that best "
            "fits the English and the rules (one of these, or a better term if none fits), and say why the others are "
            "worse. Include each official rendering among the candidates.\n"
        )
    return (
        f"Propose the {lang_tgt_name} term for the {bundle.kind} '{bundle.term}': {TASKS[bundle.kind]}.\n{conflict}\n"
        f"Materials:\n{json.dumps(materials, ensure_ascii=False, indent=1)}"
    )


# ----------------------------------------------------------------------------- 결과
def parse_response(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"JSON이 없다: {text[:200]}")
    data = json.loads(m.group(0))
    if not data.get("best") or not isinstance(data.get("candidates"), list):
        raise ValueError(f"형식이 다르다: {data}")
    return data


def collisions(candidates: Sequence[str], used: Mapping[str, str], term: str) -> dict[str, str]:
    """후보 중 이미 다른 뜻으로 쓰이는 용어."""
    return {c: used[c] for c in candidates if c in used and used[c].lower() != term.lower()}


def apply_proposal(item: dict[str, Any], lang: str, proposal: Mapping[str, Any], model: str,
                   used: Mapping[str, str], proper_nouns: Mapping[str, str] | None = None) -> dict[str, Any]:  # fmt: skip
    """큐레이션 항목에 후보를 넣는다. 이미 확정된 값은 건드리지 않는다.

    이미 다른 뜻으로 쓰이는 용어와 겹치는 후보는 뒤로 보낸다. 고유명사와 같은 후보는 같은 대상일 수 있어
    (특성 Cosmos와 고유명사 Cosmos) 순서를 바꾸지 않고 `proper_noun_overlap`에만 남긴다.
    """
    item = json.loads(json.dumps(item))
    cur = item["translations"].get(lang)
    if isinstance(cur, list) and cur and cur[-1] == CURATED_FLAG:
        return item
    cands = [proposal["best"]] + [c["term"] for c in proposal["candidates"] if c.get("term")]
    cands = list(dict.fromkeys(c.strip() for c in cands if c and c.strip()))
    clash = collisions(cands, used, item["source_text"])
    ordered = [c for c in cands if c not in clash] + [c for c in cands if c in clash]
    existing = [cur] if isinstance(cur, str) and cur else ([v for v in cur if v != CURATED_FLAG] if isinstance(cur, list) else [])
    item["translations"][lang] = list(dict.fromkeys(existing + ordered)) if existing else ordered
    pn_overlap = collisions(cands, proper_nouns or {}, item["source_text"])
    item.setdefault("metadata", {}).setdefault("generated", {})[lang] = {
        "model": model, "kind": proposal.get("kind"), "best": proposal["best"], "candidates": proposal["candidates"],
        "collisions": clash,
        "proper_noun_overlap": pn_overlap,
    }  # fmt: skip
    return item
