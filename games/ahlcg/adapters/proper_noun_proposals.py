"""대상 언어 번역이 없는 고유명사(카드 이름, 조우 세트·시나리오·팩 이름)의 번역 후보 자료와 프롬프트(언어 무관).

모델 호출은 `games/ahlcg/scripts/propose_proper_noun_translations.py`가 한다. 여기서는:
- 큐레이션 파일 씨앗: 생성 파일(`$DATA/generated/card_pairs/proper_nouns_final.json`)에서 대상 언어 값이 없는 항목을
  큐레이션 파일(`games/<game>/data/proper_nouns.json`)에 더한다. id는 영어 이름에서 나오므로 카드 데이터를 다시 만들어도 맞는다.
- 묶음: 같은 팩(카드 이름)이나 같은 종류(조우 세트 등)를 한 번에 보내 묶음 안의 이름을 서로 맞춘다.
- 자료: 카드 종류·특성·본문 일부, 다른 언어 번역, 이름 속에 든 이미 번역된 고유명사(구성 요소).
- 시스템 프롬프트: 지침과 대상 언어 공식판의 음역 관례 예시. 실행 동안 고정해 캐시를 받는다.
- 결과 반영: 후보를 확정 전 목록으로 넣고 `metadata.generated[lang]`에 1순위, 확신(certain/ambiguous), 근거를 남긴다.
  확정은 사람이 `python -m src.data_generation.keywords curate --file games/<game>/data/proper_nouns.json`으로 한다
  (`--approve-certain`은 확신 항목을 한꺼번에 확정한다).

기반 번역 자료 생성이라 번역 파이프라인(`src/translation/`)과 그 프롬프트를 쓰지 않는다. 공유하는 것은 게임 프로필뿐이다.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.data_generation.keywords import CURATED_FLAG

CONFIDENCE = ("certain", "ambiguous")
GROUP_MAX = 100  # 한 번에 보내는 이름 수(넘으면 나누고, 앞 묶음에서 정한 이름을 다음 묶음에 넘긴다)
TEXT_CHARS = 280  # 카드 본문 발췌 길이
OTHER_LANGS = ("de", "fr", "es", "it", "zh", "ru")
EXAMPLE_TYPES = ("investigator", "enemy", "location", "asset")  # 음역 관례 예시를 뽑는 카드 종류
EXAMPLES_MAX = 80
_WORD_RX = re.compile(r"[A-Za-zÀ-ÿ0-9'’\-]+")


def seed_curation(generated: Sequence[Mapping[str, Any]], existing: Sequence[dict[str, Any]], lang: str) -> list[dict[str, Any]]:  # fmt: skip
    """대상 언어 값이 없는 생성 항목 가운데 큐레이션 파일에 없는 것을 더한다. 기존 항목은 그대로 둔다."""
    have = {x["id"] for x in existing}
    out = list(existing)
    for g in generated:
        if g["id"] in have or g["translations"].get(lang):
            continue
        out.append({"id": g["id"], "source_lang": g["source_lang"], "source_text": g["source_text"],
                    "translations": {"en": g["source_text"]}, "metadata": dict(g.get("metadata") or {})})  # fmt: skip
    return sorted(out, key=lambda x: x["id"])


def needs_proposal(item: Mapping[str, Any], lang: str) -> bool:
    return not item["translations"].get(lang) and lang not in item.get("metadata", {}).get(
        "generated", {}
    )


def group_key(item: Mapping[str, Any]) -> str:
    meta = item.get("metadata", {})
    return f"pack:{meta['pack_code']}" if meta.get("pack_code") else f"meta:{meta.get('category')}"


def make_groups(items: Sequence[Mapping[str, Any]]) -> list[tuple[str, list[Mapping[str, Any]]]]:
    """묶음 키별로 모으고, `GROUP_MAX`를 넘으면 영어 순으로 나눈다."""
    by: dict[str, list[Mapping[str, Any]]] = {}
    for x in items:
        by.setdefault(group_key(x), []).append(x)
    out = []
    for key in sorted(by):
        xs = sorted(by[key], key=lambda x: x["source_text"])
        for n in range(0, len(xs), GROUP_MAX):
            out.append(
                (
                    f"{key}#{n // GROUP_MAX + 1}" if len(xs) > GROUP_MAX else key,
                    xs[n : n + GROUP_MAX],
                )
            )
    return out


def known_names(proper_nouns: Sequence[Mapping[str, Any]], lang: str) -> dict[str, str]:
    """영어 → 대상 언어(공식 번역이 있고 원문과 다른 것)."""
    out = {}
    for x in proper_nouns:
        tgt = x["translations"].get(lang)
        if isinstance(tgt, str) and tgt.strip() and tgt.strip() != x["source_text"].strip():
            out[x["source_text"]] = tgt
    return out


def components(name: str, known: Mapping[str, str], max_words: int = 6) -> dict[str, str]:
    """이름 속에 든 이미 번역된 고유명사(이름 자체는 뺀다). 긴 것부터, 겹치면 긴 쪽만."""
    toks = [m.group(0) for m in _WORD_RX.finditer(name)]
    found: dict[str, str] = {}
    used = [False] * len(toks)
    for size in range(min(max_words, len(toks)), 0, -1):
        for i in range(len(toks) - size + 1):
            if any(used[i : i + size]):
                continue
            phrase = " ".join(toks[i : i + size])
            if phrase != name and phrase in known and (size > 1 or phrase[0].isupper()):
                found[phrase] = known[phrase]
                used[i : i + size] = [True] * size
    return found


PART_MIN_NAMES = 2  # 이 수 이상의 공식 이름에 든 낱말만
PART_SHARE = 0.8  # 그 이름들의 번역 가운데 이 비율 이상에 든 부분 문자열을 그 낱말의 표기로 본다
_CAP_WORD_RX = re.compile(r"[A-Z][A-Za-z'’\-]+")
_PART_RX = re.compile(r"[^\W\d_]+(?: [^\W\d_]+)*")  # 글자와 낱말 사이 공백만(괄호·기호·숫자 없이)


def lowercase_vocabulary(pairs: Sequence[Mapping[str, Any]]) -> set[str]:
    """영어 원문에 소문자로 나오는 낱말. 여기에 없는 대문자 낱말을 이름(음역 대상)으로 본다."""
    vocab: set[str] = set()
    for p in pairs:
        vocab.update(re.findall(r"\b[a-z][a-z'’\-]+\b", p["en"]))
    return vocab


def _starts_word(part: str, text: str) -> bool:
    """`part`가 `text`의 낱말 첫머리에서 시작하는가(앨리스/엘리스의 공통부분 '리스' 같은 조각을 거른다)."""
    return any(i == 0 or text[i - 1] == " " for i in range(len(text)) if text.startswith(part, i))


def recurring_name_parts(known: Mapping[str, str], vocabulary: set[str]) -> dict[str, str]:
    """공식 이름 여럿에 되풀이되는 이름 낱말 → 그 번역에 공통으로 든 표기(예: Arkham → 아컴, 조사가 붙어도 찾는다).

    영어에서 소문자로 쓰이지 않는 대문자 낱말만 본다. 표기는 그 낱말이 든 이름들의 번역 가운데 `PART_SHARE` 이상에
    든 가장 긴 부분 문자열(글자와 공백만, 2글자 이상)이다.
    """
    by_word: dict[str, list[str]] = {}
    for en, tgt in known.items():
        for w in set(_CAP_WORD_RX.findall(en)):
            if w.lower() not in vocabulary and not w.endswith(("'s", "’s")):
                by_word.setdefault(w, []).append(tgt)
    out = {}
    for w, tgts in sorted(by_word.items()):
        if len(tgts) < PART_MIN_NAMES:
            continue
        shortest = min(tgts, key=len)
        best = ""
        for i in range(len(shortest)):
            for j in range(len(shortest), i + max(1, len(best)), -1):
                sub = shortest[i:j]
                if (len(sub) >= 2 and len(sub) > len(best) and _PART_RX.fullmatch(sub)
                        and sum(_starts_word(sub, t) for t in tgts) >= PART_SHARE * len(tgts)):  # fmt: skip
                    best = sub
                    break
        # 이름 번역 전체가 공통이면(그 낱말만으로 된 이름이 아닌 한) 낱말의 표기라고 볼 수 없다.
        # 표기의 낱말 수는 영어 낱말을 하이픈으로 나눈 수를 넘지 않는다(Athame → '깃든 의식용 단검' 같은 조각을 거른다).
        whole = best == shortest.strip() and w not in known
        if best and not whole and len(best.split()) <= len(re.split(r"[-\s]", w)):
            out[w] = best
    return out


def card_index(pairs: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, str]]:
    """카드 코드 → 영어 필드(name, traits, text, back_text, flavor)."""
    idx: dict[str, dict[str, str]] = {}
    for p in pairs:
        if p["source"] == "arkhamdb_card" and p["field"] in (
            "name",
            "back_name",
            "traits",
            "text",
            "back_text",
            "flavor",
        ):
            idx.setdefault(p["key"], {}).setdefault(p["field"], p["en"])
    return idx


def item_material(item: Mapping[str, Any], cards: Mapping[str, Mapping[str, str]], known: Mapping[str, str],
                  parts: Mapping[str, str] | None = None) -> dict[str, Any]:  # fmt: skip
    meta = item.get("metadata", {})
    m: dict[str, Any] = {"name": item["source_text"], "kind": meta.get("category")}
    if meta.get("category") == "card_name":
        card = cards.get(meta.get("code"), {})
        m["card_type"] = meta.get("type_code")
        m["side"] = meta.get("side")
        m["unique"] = meta.get("is_unique")
        if card.get("traits"):
            m["traits"] = card["traits"]
        other_side = (
            card.get("name") if meta.get("source_key") == "back_name" else card.get("back_name")
        )
        if other_side and other_side != item["source_text"]:
            m["other_side_name"] = other_side
        body = (
            card.get("back_text" if meta.get("side") == "back" else "text")
            or card.get("text")
            or card.get("flavor")
        )
        if body:
            m["text_excerpt"] = body[:TEXT_CHARS]
    others = {
        lg: v
        for lg in OTHER_LANGS
        if isinstance(v := item["translations"].get(lg), str) and v != item["source_text"]
    }
    if others:
        m["other_languages"] = others
    if comp := components(item["source_text"], known):
        m["established_components"] = comp
    covered = " ".join(comp)
    rec = {w: parts[w] for w in _CAP_WORD_RX.findall(item["source_text"])
           if parts and w in parts and w not in covered and w != item["source_text"]}  # fmt: skip
    if rec:
        m["recurring_name_parts"] = rec
    return m


def transliteration_examples(
    proper_nouns: Sequence[Mapping[str, Any]], lang: str
) -> list[tuple[str, str]]:
    """공식판 음역 관례 예시: 고유 카드 가운데 사람·장소 이름(영어 2단어 이하)을 영어 순으로."""
    out = []
    for x in sorted(proper_nouns, key=lambda x: x["source_text"]):
        meta = x.get("metadata", {})
        tgt = x["translations"].get(lang)
        if (meta.get("category") == "card_name" and meta.get("is_unique") and meta.get("type_code") in EXAMPLE_TYPES
                and isinstance(tgt, str) and tgt != x["source_text"] and len(x["source_text"].split()) <= 2):  # fmt: skip
            out.append((x["source_text"], tgt))
    step = max(1, len(out) // EXAMPLES_MAX)
    return out[::step][:EXAMPLES_MAX]


SYSTEM_TEMPLATE = """You are the localization lead for the {lang_tgt_name} edition of {game_name} ({genre_tone}).
You name cards, scenarios, encounter sets and products that have no official {lang_tgt_name} name yet. Your names
become fixed glossary entries: every later translation will use them verbatim, so each must read like an official
{lang_tgt_name} name.

Principles:
1. Titles are translated by meaning: card, scenario, encounter set and product titles that are ordinary English words
   or phrases ("Crossfire", "Time Marches On", "Hunter's Instinct") get a concise, evocative {lang_tgt_name} title
   that fits the card's type and text, not a word-for-word gloss.
2. Names are transliterated: people, places, creatures, deities and organisations named with invented or foreign words
   ("Julia Stern", "Rougarou", "K'n-yan") are written in {lang_tgt_name} script by sound.
3. Established renderings first: a component listed under "established_components" must be reused exactly; a word
   listed under "recurring_name_parts" should be written with that shared rendering. Follow the
   official edition's transliteration conventions shown below even where they differ from a general standard.
4. For a new transliteration, follow the standard {lang_tgt_name} rules for writing foreign words, applied in the
   spirit of the official examples. Keep a name consistent across all names in the same request.
5. Mixed titles translate the ordinary words and transliterate the names ("The Fate of Julia Stern").
6. Confidence: "certain" when the rendering is effectively determined (a transliteration of a plain name, a title with
   one obvious rendering, or one built from established components). "ambiguous" when reasonable translators would
   differ (a pun, a title with several fitting renderings, an unclear sense, an uncertain pronunciation). Give one
   candidate for "certain" and 2-3 for "ambiguous".
7. Write each reason in {lang_tgt_name}, one or two sentences.

Official {lang_tgt_name} transliteration examples (English → {lang_tgt_name}):
{examples}

Recurring name parts in official {lang_tgt_name} names (English word → the rendering shared by the official names
that contain it; particles may attach to it):
{parts}

Return JSON only:
{{"items": [{{"name": "<English name exactly as given>", "best": "...", "confidence": "certain|ambiguous",
"candidates": [{{"term": "...", "reason": "..."}}]}}]}}
with one entry per given name, best first among the candidates."""


def render_system(game_profile: Path, examples: Sequence[tuple[str, str]], parts: Mapping[str, str],
                  lang_tgt_name: str) -> str:  # fmt: skip
    prof = json.loads(game_profile.read_text(encoding="utf-8"))
    return SYSTEM_TEMPLATE.format(
        lang_tgt_name=lang_tgt_name, game_name=prof["game_name"], genre_tone=prof["genre_tone"],
        examples="; ".join(f"{en} → {tgt}" for en, tgt in examples),
        parts="; ".join(f"{en} → {tgt}" for en, tgt in sorted(parts.items())),
    )  # fmt: skip


def build_user_message(group: str, materials: Sequence[Mapping[str, Any]], lang_tgt_name: str,
                       named: Mapping[str, str] | None = None) -> str:  # fmt: skip
    """`named`: 같은 묶음의 앞부분에서 이미 정한 이름(영어 → 1순위). 겹치는 이름을 맞추는 데 쓴다."""
    prior = (
        f"Already named earlier in this group (keep shared parts consistent):\n{json.dumps(dict(named), ensure_ascii=False)}\n\n"
        if named else ""
    )  # fmt: skip
    return (
        f"Name these in {lang_tgt_name}. They come from the same group ({group}); keep shared names consistent.\n\n"
        f"{prior}Names:\n{json.dumps(list(materials), ensure_ascii=False, indent=1)}"
    )


def parse_response(text: str, names: Sequence[str]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """(이름 → 제안, 답에서 빠진 이름). 묻지 않은 이름과 형식 오류는 멈춘다."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"JSON이 없다: {text[:200]}")
    out = {}
    for x in json.loads(m.group(0))["items"]:
        if (
            not x.get("best")
            or x.get("confidence") not in CONFIDENCE
            or not isinstance(x.get("candidates"), list)
        ):
            raise ValueError(f"형식이 다르다: {x}")
        out[x["name"]] = x
    if extra := set(out) - set(names):
        raise ValueError(f"묻지 않은 이름: {sorted(extra)}")
    return out, [n for n in names if n not in out]


def review(items: list[dict[str, Any]], lang: str, materials: Mapping[str, Mapping[str, Any]],
           known: Mapping[str, str]) -> int:  # fmt: skip
    """생성 결과를 코드로 검사해, 걸리면 확신을 모호로 내리고 `generated[lang].review`에 이유를 남긴다.

    - 자료로 준 구성 요소(`established_components`)와 되풀이 표기(`recurring_name_parts`)가 1순위에 그대로 없다
    - 1순위가 다른 영어 이름의 1순위나 공식 번역과 같다
    확정된 항목은 건드리지 않는다. 다시 돌려도 결과가 같다. 내린 항목 수를 돌려준다.
    """

    def squash(t: str) -> str:
        return t.replace(" ", "")

    gen_of = {
        x["id"]: x["metadata"]["generated"][lang]
        for x in items
        if lang in x.get("metadata", {}).get("generated", {})
    }
    owners: dict[str, set[str]] = {}
    for x in items:
        if x["id"] in gen_of:
            owners.setdefault(squash(gen_of[x["id"]]["best"]), set()).add(x["source_text"])
    official = {}
    for en, tgt in known.items():
        official.setdefault(squash(tgt), set()).add(en)
    lowered = 0
    for x in items:
        g = gen_of.get(x["id"])
        cur = x["translations"].get(lang)
        if g is None or (isinstance(cur, list) and cur and cur[-1] == CURATED_FLAG):
            continue
        best, notes = squash(g["best"]), []
        mat = materials.get(x["id"], {})
        for en, tgt in {
            **mat.get("established_components", {}),
            **mat.get("recurring_name_parts", {}),
        }.items():
            if tgt not in g["best"]:  # 띄어쓰기까지 같아야 한다(미고 / 미 고)
                notes.append(f"구성 요소 {en} → {tgt} 가 1순위에 없다")
        if others := sorted(owners[best] - {x["source_text"]}):
            notes.append(f"다른 이름과 1순위가 같다: {', '.join(others)}")
        if clash := sorted(official.get(best, set()) - {x["source_text"]}):
            notes.append(f"공식 번역과 같다: {', '.join(clash)}")
        g.pop("review", None)
        if notes:
            g["review"] = notes
            if g["confidence"] == "certain":
                g["confidence"] = "ambiguous"
                g["lowered_by_review"] = True
                lowered += 1
    return lowered


def apply_proposal(
    item: dict[str, Any], lang: str, proposal: Mapping[str, Any], model: str
) -> dict[str, Any]:
    """후보를 확정 전 목록으로 넣는다. 확정된 값은 건드리지 않는다."""
    item = json.loads(json.dumps(item))
    cur = item["translations"].get(lang)
    if isinstance(cur, list) and cur and cur[-1] == CURATED_FLAG:
        return item
    cands = [proposal["best"]] + [c["term"] for c in proposal["candidates"] if c.get("term")]
    item["translations"][lang] = list(dict.fromkeys(c.strip() for c in cands if c and c.strip()))
    item.setdefault("metadata", {}).setdefault("generated", {})[lang] = {
        "model": model, "best": proposal["best"], "confidence": proposal["confidence"],
        "candidates": proposal["candidates"],
    }  # fmt: skip
    return item
