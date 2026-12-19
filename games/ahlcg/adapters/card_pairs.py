"""카드·캠페인 원본에서 원문-번역 짝을 만든다(언어 무관).

원본:
- ArkhamDB(`arkhamdb-json-data`): `pack/<cycle>/<pack>.json`(영어)과 `translations/<lang>/pack/...`(번역)을
  카드 코드로 짝짓는다. 최상위 메타 파일(cycles, packs, encounters, types, subtypes, factions)도 코드로 짝짓는다.
- ArkhamCards(`arkham-cards-data`): `i18n/<lang>/**/*.po`의 msgid(영어)-msgstr(번역)을 그대로 쓴다.
  캠페인 안내문과 시나리오 문장이 여기 있다. 팬 제작 카드(`i18n/<lang>/cards/*.json`)는 넣지 않는다.

번역 상태(`status`):
- `translated`: 번역이 있고 원문과 다르다.
- `same_as_source`: 번역 칸에 원문과 똑같은 글이 있다. 원문을 복사해 둔 미번역일 수도, 그대로 두는 번역
  (독일어의 이름, 언어 무관한 F.I.R.E. 같은 약어)일 수도 있다. TM·고유명사에 쓸지는 `accepted_same`이 정한다.
- `stale_copy`: 원문과 다르지만 거의 같은 긴 문장(이전 판 영어를 복사해 둔 것). 번역으로 쓰지 않는다.
- `missing`: 번역 파일에 그 항목이나 필드가 없거나 비었다(.po의 빈 msgstr, fuzzy 포함).

함수는 파일을 읽는 `load_*`와 순수 변환 함수로 나뉜다. 파일이 없거나 깨졌으면 예외로 멈춘다.
"""

from __future__ import annotations

import difflib
import json
import re
import uuid
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polib

from src.data_generation.config import STOP_WORDS
from src.data_generation.keywords import CURATED_FLAG

SOURCE_LANG = "en"

# (필드, 면). back_* 는 카드 뒷면이다.
CARD_FIELDS: tuple[tuple[str, str], ...] = (
    ("name", "front"),
    ("subname", "front"),
    ("traits", "front"),
    ("text", "front"),
    ("flavor", "front"),
    ("customization_text", "front"),
    ("customization_change", "front"),
    ("back_name", "back"),
    ("back_subname", "back"),
    ("back_traits", "back"),
    ("back_text", "back"),
    ("back_flavor", "back"),
)
META_FILES = ("cycles", "packs", "encounters", "types", "subtypes", "factions")
CARD_META_KEYS = (
    "type_code",
    "pack_code",
    "encounter_code",
    "faction_code",
    "is_unique",
    "duplicate_of",
)

Status = str  # "translated" | "same_as_source" | "stale_copy" | "missing"
STALE_MIN_LETTERS = 40  # 이보다 짧은 문장(특성 목록 등)은 실제 번역도 원문과 비슷할 수 있다
STALE_RATIO = 0.9


@dataclass(frozen=True, slots=True)
class Pair:
    """원문 한 칸과 언어별 번역. `key`는 출처 안에서 그 칸을 가리키는 값(카드 코드, .po 경로+msgid 등)."""

    id: str
    source: str  # arkhamdb_card | arkhamdb_meta | arkhamcards_po
    key: str
    field: str
    side: str | None
    en: str
    translations: dict[str, str]
    status: dict[str, Status]
    metadata: dict[str, Any] = field(default_factory=dict)


def stable_id(prefix: str, text: str) -> str:
    """기존 데이터 생성 코드와 같은 규칙: uuid5(NAMESPACE_URL, "<prefix>|<text>")."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{prefix}|{text}"))


def is_stale_copy(source: str, target: str) -> bool:
    """번역 칸이 원문(이전 판 영어)과 거의 같다: 정오표 반영 전 영어를 복사해 둔 경우(uk 파일 등)."""
    if sum(ch.isalpha() for ch in target) < STALE_MIN_LETTERS:
        return False
    m = difflib.SequenceMatcher(None, source, target, autojunk=False)
    return m.quick_ratio() >= STALE_RATIO and m.ratio() >= STALE_RATIO


def status_of(source: str, target: str | None) -> Status:
    if target is None or not target.strip():
        return "missing"
    if target.strip() == source.strip():
        return "same_as_source"
    return "stale_copy" if is_stale_copy(source, target) else "translated"


def make_pair(source: str, key: str, fld: str, side: str | None, en: str,
              targets: dict[str, str | None], langs: Sequence[str], metadata: dict[str, Any]) -> Pair:  # fmt: skip
    translations = {lang: t for lang in langs if (t := targets.get(lang)) and t.strip()}
    status = {lang: status_of(en, targets.get(lang)) for lang in langs}
    return Pair(
        id=stable_id("pair", f"{source}|{key}|{fld}"),
        source=source, key=key, field=fld, side=side, en=en,
        translations=translations, status=status, metadata=metadata,
    )  # fmt: skip


def apply_overlays(
    pairs: Sequence[Pair], overlays: Iterable[dict[str, Any]]
) -> tuple[list[Pair], dict[str, int]]:
    """다른 출처의 번역(덧씌움 레코드 `{key, field, lang, text, source}`)을 키·칸이 같은 ArkhamDB 카드 짝에 붙인다.

    그 언어 번역이 이미 있으면 두고(원본 우선) 센다. 짝이 없는 레코드도 센다. 같은 키·칸·언어가 두 번 오면 멈춘다
    (중복 정리는 덧씌움을 만드는 쪽이 한다). 출처는 `metadata.translation_source[lang]`에 남긴다.
    """
    index = {(p.key, p.field): i for i, p in enumerate(pairs) if p.source == "arkhamdb_card"}
    out = list(pairs)
    seen: set[tuple[str, str, str]] = set()
    report = {"applied": 0, "kept_existing": 0, "no_pair": 0}
    for r in overlays:
        k = (r["key"], r["field"], r["lang"])
        if k in seen:
            raise ValueError(f"덧씌움 레코드가 겹친다: {k}")
        seen.add(k)
        i = index.get((r["key"], r["field"]))
        if i is None:
            report["no_pair"] += 1
            continue
        p, lang = out[i], r["lang"]
        if p.translations.get(lang):
            report["kept_existing"] += 1
            continue
        meta = {
            **p.metadata,
            "translation_source": {**p.metadata.get("translation_source", {}), lang: r["source"]},
        }
        out[i] = Pair(p.id, p.source, p.key, p.field, p.side, p.en,
                      {**p.translations, lang: r["text"]}, {**p.status, lang: status_of(p.en, r["text"])}, meta)  # fmt: skip
        report["applied"] += 1
    return out, report


# ----------------------------------------------------------------------------- 읽기
def load_json_list(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"목록이 아니다: {path}")
    return data


def arkhamdb_langs(root: Path) -> list[str]:
    return sorted(p.name for p in (root / "translations").iterdir() if p.is_dir())


def arkhamcards_langs(root: Path) -> list[str]:
    return sorted(p.name for p in (root / "i18n").iterdir() if p.is_dir())


def load_arkhamdb_cards(root: Path, lang: str | None) -> dict[str, list[dict[str, Any]]]:
    """영어(lang=None) 또는 번역 카드를 코드로 묶는다. 값은 같은 코드의 카드 목록(파일 경로 `_file` 포함).

    영어 원본에서 코드가 겹치면 멈춘다. 번역 파일은 같은 코드가 두 파일에 들어 있는 경우가 있어
    (es의 promotional/bob.json과 books.json) 목록으로 두고, 짝지을 때 영어 카드와 같은 파일을 고른다.
    """
    base = root / "pack" if lang is None else root / "translations" / lang / "pack"
    cards: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(base.glob("*/*.json")):
        rel = str(path.relative_to(base))
        for card in load_json_list(path):
            cards.setdefault(card["code"], []).append({**card, "_file": rel})
    if lang is None and (dup := [c for c, v in cards.items() if len(v) > 1]):
        raise ValueError(f"영어 카드 코드가 겹친다: {dup[:5]}")
    return cards


def pick_translation(candidates: list[dict[str, Any]], en_file: str) -> dict[str, Any] | None:
    """같은 코드의 번역 후보에서 하나를 고른다. 내용이 같은 중복은 하나로 본다.

    서로 다른 후보가 남으면 영어 카드와 같은 파일의 것을 고르고, 그래도 여럿이면 None(원본 오류: 그 언어는
    번역 없음으로 두고 호출한 쪽이 충돌 목록에 남긴다).
    """
    uniq: list[dict[str, Any]] = []
    for c in candidates:
        body = {k: v for k, v in c.items() if k != "_file"}
        if all(body != {k: v for k, v in u.items() if k != "_file"} for u in uniq):
            uniq.append(c)
    if len(uniq) == 1:
        return uniq[0]
    same = [c for c in uniq if c["_file"] == en_file]
    return same[0] if len(same) == 1 else None


def load_arkhamdb_meta(root: Path, lang: str | None, name: str) -> dict[str, dict[str, Any]]:
    path = root / f"{name}.json" if lang is None else root / "translations" / lang / f"{name}.json"
    if lang is not None and not path.exists():
        return {}
    return {x["code"]: x for x in load_json_list(path)}


def load_po_entries(path: Path) -> list[tuple[str, str, str]]:
    """(msgctxt, msgid, msgstr). fuzzy와 폐기 항목은 번역이 없는 것으로 본다."""
    out = []
    for e in polib.pofile(str(path)):
        if not e.msgid or e.obsolete:
            continue
        out.append((e.msgctxt or "", e.msgid, "" if e.fuzzy else e.msgstr))
    return out


# ----------------------------------------------------------------------------- 짝 만들기
def arkhamdb_card_pairs(
    root: Path, langs: Sequence[str]
) -> tuple[list[Pair], list[dict[str, Any]]]:
    """카드 필드 짝과 번역 충돌 목록(같은 코드에 서로 다른 번역 카드가 있어 고르지 못한 경우)."""
    en_cards = load_arkhamdb_cards(root, None)
    by_lang = {lang: load_arkhamdb_cards(root, lang) for lang in langs}
    pairs, conflicts = [], []
    for code, (card,) in en_cards.items():
        meta = {k: card[k] for k in CARD_META_KEYS if k in card}
        meta["file"] = card["_file"]
        tr: dict[str, dict[str, Any]] = {}
        for lang in langs:
            if code not in by_lang[lang]:
                tr[lang] = {}
                continue
            picked = pick_translation(by_lang[lang][code], card["_file"])
            if picked is None:
                conflicts.append({"lang": lang, "code": code,
                                  "names": [c.get("name") for c in by_lang[lang][code]]})  # fmt: skip
            tr[lang] = picked or {}
        for fld, side in CARD_FIELDS:
            en = card.get(fld)
            if not isinstance(en, str) or not en.strip():
                continue
            targets = {lang: tr[lang].get(fld) for lang in langs}
            pairs.append(make_pair("arkhamdb_card", code, fld, side, en, targets, langs, meta))
    return pairs, conflicts


def arkhamdb_meta_pairs(root: Path, langs: Sequence[str]) -> list[Pair]:
    pairs = []
    for name in META_FILES:
        en_items = load_arkhamdb_meta(root, None, name)
        by_lang = {lang: load_arkhamdb_meta(root, lang, name) for lang in langs}
        for code, item in en_items.items():
            en = item.get("name")
            if not en:
                continue
            targets = {lang: by_lang[lang].get(code, {}).get("name") for lang in langs}
            pairs.append(make_pair("arkhamdb_meta", f"{name}/{code}", "name", None, en, targets, langs,
                                   {"meta_file": name, "code": code}))  # fmt: skip
    return pairs


def arkhamcards_po_pairs(root: Path, langs: Sequence[str]) -> list[Pair]:
    """언어별 .po를 (상대 경로, msgctxt, msgid)로 모은다. 한 언어에만 있는 msgid도 넣는다."""
    rows: dict[tuple[str, str, str], dict[str, str]] = {}
    for lang in langs:
        base = root / "i18n" / lang
        for path in sorted(base.rglob("*.po")):
            rel = str(path.relative_to(base))
            for ctx, msgid, msgstr in load_po_entries(path):
                rows.setdefault((rel, ctx, msgid), {})[lang] = msgstr
    pairs = []
    for (rel, ctx, msgid), targets in rows.items():
        key = f"{rel}|{ctx}|{msgid}"
        meta = {
            "po_path": rel,
            "msgctxt": ctx or None,
            "area": rel.split("/")[0].removesuffix(".po"),
        }
        pairs.append(make_pair("arkhamcards_po", key, "msgstr", None, msgid, targets, langs, meta))
    return pairs


# ----------------------------------------------------------------------------- 파생: TM
def core_word_count(text: str) -> int:
    return sum(1 for w in text.lower().split() if w not in STOP_WORDS)


NAME_LIKE_FIELDS = frozenset(
    {"name", "subname", "back_name", "back_subname", "traits", "back_traits"}
)
NON_LATIN_SHARE = (
    0.1  # 번역 문자열 중 라틴이 아닌 글자를 가진 것의 비율이 이보다 작으면 라틴 문자 언어
)


_ALPHA_RUN_RX = re.compile(r"[^\W\d_]+")


def script_neutral(text: str) -> bool:
    """약어·기호(F.I.R.E., VIP, M1911, X, …?): 소문자가 없고, 두 글자 이상 덩어리가 하나 이하이며,
    글자가 모두 8자 이하. 어느 언어에서도 그대로 둘 수 있다. 대문자 영어 문장("LET IT BURN")은 걸리지 않는다."""
    if any(ch.islower() for ch in text):
        return False
    runs = _ALPHA_RUN_RX.findall(text)
    return sum(len(r) >= 2 for r in runs) <= 1 and sum(map(len, runs)) <= 8


def is_latin_letter(ch: str) -> bool:
    return ch <= "\u024f" or "\u1e00" <= ch <= "\u1eff"  # 기본·확장 라틴과 베트남어 등 확장 추가


def latin_languages(pairs: Sequence[Pair], langs: Sequence[str]) -> set[str]:
    """데이터에서 언어의 문자를 추정한다. `translated` 문자열 중 라틴이 아닌 글자를 가진 것의 비율이
    `NON_LATIN_SHARE`보다 작으면 라틴 문자 언어다."""
    out = set()
    for lang in langs:
        texts = [p.translations[lang] for p in pairs if p.status.get(lang) == "translated"]
        non_latin = sum(any(ch.isalpha() and not is_latin_letter(ch) for ch in t) for t in texts)
        if texts and non_latin / len(texts) < NON_LATIN_SHARE:
            out.add(lang)
    return out


def accepted_same(pairs: Sequence[Pair], langs: Sequence[str]) -> set[tuple[str, str]]:
    """`same_as_source`인데 번역으로 인정하는 (짝 id, 언어).

    - 소문자가 없는 문자열은 언어와 상관없이 인정한다(F.I.R.E. 같은 약어, 기호).
    - 이름·특성(카드), 메타 이름, .po 문장은 라틴 문자 언어에서 인정한다. 카드는 같은 카드에 번역된 필드가
      하나라도 있어야 한다(번역자가 손댄 카드). 라틴 문자가 아닌 언어(데이터로 판정)에서 영어와 똑같은
      이름은 복사본으로 본다(ko의 "Daniela Reyes" 등).
    - 카드 본문·플레이버는 소문자가 없을 때만 인정한다.
    """
    latin = latin_languages(pairs, langs)
    touched = {(p.key, lang) for p in pairs if p.source == "arkhamdb_card" for lang in langs
               if p.status.get(lang) == "translated"}  # fmt: skip
    out = set()
    for p in pairs:
        for lang in langs:
            if p.status.get(lang) != "same_as_source":
                continue
            if script_neutral(p.en):
                out.add((p.id, lang))
            elif lang in latin and (
                p.source != "arkhamdb_card"
                or (p.field in NAME_LIKE_FIELDS and (p.key, lang) in touched)
            ):
                out.add((p.id, lang))
    return out


def usable(p: Pair, lang: str, accepted: set[tuple[str, str]]) -> bool:
    return p.status.get(lang) == "translated" or (p.id, lang) in accepted


def tm_items(pairs: Iterable[Pair], langs: Sequence[str]) -> list[dict[str, Any]]:
    """기존 `translation_memory_final.json` 형식. 줄 수가 같으면 줄 단위, 다르면 칸 전체를 한 예문으로 둔다.

    id는 기존 규칙(uuid5("tm|<영어>"))이라 영어가 같으면 같은 항목이다. 같은 영어가 여러 칸에 나오면
    먼저 나온 칸의 메타데이터를 쓰고, 번역은 언어마다 처음 얻은 것을 쓴다.
    """
    pairs = list(pairs)
    accepted = accepted_same(pairs, langs)
    items: dict[str, dict[str, Any]] = {}

    def add(en: str, lang: str, tgt: str | None, meta: dict[str, Any]) -> None:
        if not en.strip():
            return
        tid = stable_id("tm", en)
        item = items.setdefault(tid, {
            "id": tid, "source_lang": SOURCE_LANG, "source_text": en,
            "translations": {SOURCE_LANG: en},
            "metadata": {**meta, "length_core_words": core_word_count(en)},
        })  # fmt: skip
        if tgt and lang not in item["translations"]:
            item["translations"][lang] = tgt

    for p in pairs:
        base_meta = {
            "source_key": p.field if p.source == "arkhamdb_card" else p.source,
            "code": p.key.split("|")[0] if p.source != "arkhamcards_po" else None,
            "pack_code": p.metadata.get("pack_code") or p.metadata.get("area"),
            "type_code": p.metadata.get("type_code") or ("arkhamcards" if p.source == "arkhamcards_po" else None),
            "side": p.side,
        }  # fmt: skip
        en_lines = p.en.split("\n")
        for lang in langs:
            tgt = p.translations.get(lang) if usable(p, lang, accepted) else None
            t_lines = tgt.split("\n") if tgt else []
            if tgt and len(t_lines) == len(en_lines) and len(en_lines) > 1:
                for i, (e, t) in enumerate(zip(en_lines, t_lines, strict=True)):
                    same = t.strip() == e.strip()
                    ok = t.strip() and (not same or script_neutral(e) or (p.id, lang) in accepted)
                    add(e, lang, t if ok else None, {**base_meta, "line_index": i})
            else:
                add(p.en, lang, tgt, {**base_meta, "line_index": None if len(en_lines) > 1 else 0})
        if not langs:
            add(p.en, "", None, base_meta)
    return sorted(items.values(), key=lambda x: x["id"])


# ----------------------------------------------------------------------------- 파생: 고유명사
PN_CARD_FIELDS = frozenset({"name", "back_name"})


def proper_noun_items(pairs: Iterable[Pair], langs: Sequence[str]) -> list[dict[str, Any]]:
    """기존 `proper_nouns_final.json` 형식. 카드 이름(앞·뒷면)과 사이클·팩·조우 세트 이름.

    고유 여부와 상관없이 모든 카드 이름을 넣고 `metadata`에 카드 종류·고유 여부를 남긴다(쓰는 쪽이 거른다).
    같은 영어 이름이 여러 카드에 있으면 하나로 합치고, 언어마다 가장 많이 쓰인 번역을 고른다.
    """
    pairs = list(pairs)
    accepted = accepted_same(pairs, langs)
    votes: dict[str, dict[str, dict[str, int]]] = {}
    meta_of: dict[str, dict[str, Any]] = {}
    # 카드 이름이기도 한 영어는 카드 이름 표만 센다(Dead Ends: 카드 '난관에 봉착하다'와 조우 세트 '난항에 빠진 조사'가
    # 1:1이면 문자열 순서로 세트 쪽이 골렸다. 2026-12-07 experiments/proper_noun_tagging/)
    card_en = {
        p.en.strip() for p in pairs if p.source == "arkhamdb_card" and p.field in PN_CARD_FIELDS
    }
    meta_votes: dict[str, dict[str, dict[str, int]]] = {}  # 카드 이름 표가 없는 언어에서만 쓴다
    # 카드 이름의 범위별 득표: (영어, 언어) → {(조우 세트, 팩, 번역): 수}. 번역이 갈린 이름만 `metadata.scoped`에 남는다
    scoped: dict[tuple[str, str], Counter[tuple[str | None, str | None, str]]] = {}
    for p in pairs:
        if p.source == "arkhamdb_card" and p.field in PN_CARD_FIELDS:
            meta = {"category": "card_name", "code": p.key, "type_code": p.metadata.get("type_code"),
                    "is_unique": bool(p.metadata.get("is_unique")), "side": p.side,
                    "pack_code": p.metadata.get("pack_code"), "source_key": p.field}  # fmt: skip
        elif p.source == "arkhamdb_meta" and p.metadata["meta_file"] in (
            "cycles",
            "packs",
            "encounters",
        ):
            meta = {"category": p.metadata["meta_file"], "code": p.metadata["code"]}
        elif p.source == "arkhamcards_po" and p.metadata["po_path"] in (
            "cycles.po",
            "packs.po",
            "encounter_sets.po",
        ):
            meta = {"category": p.metadata["area"], "source": "arkhamcards"}
        else:
            continue
        en = p.en.strip()
        meta_of.setdefault(en, meta)
        bucket = meta_votes if en in card_en and meta["category"] != "card_name" else votes
        for lang in langs:
            if usable(p, lang, accepted):
                tgt = p.translations[lang].strip()
                bucket.setdefault(en, {}).setdefault(lang, {})
                bucket[en][lang][tgt] = bucket[en][lang].get(tgt, 0) + 1
                if meta["category"] == "card_name":
                    scope = (p.metadata.get("encounter_code"), p.metadata.get("pack_code"), tgt)
                    scoped.setdefault((en, lang), Counter())[scope] += 1
    out = []
    for en, meta in meta_of.items():
        translations = {SOURCE_LANG: en}
        split = {}  # 공식 번역이 갈린 언어의 득표(다수결로 골랐다는 것을 보고할 수 있게)
        for lang, counts in {**meta_votes.get(en, {}), **votes.get(en, {})}.items():
            translations[lang] = max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            if len(counts) > 1:
                split[lang] = counts
        uses = {
            lang: [{"encounter_code": e, "pack_code": pk, "text": t, "n": n}
                   for (e, pk, t), n in sorted(scoped[(en, lang)].items(), key=str)]
            for lang in split if (en, lang) in scoped
        }  # fmt: skip
        out.append({
            "id": stable_id("pn", en), "source_lang": SOURCE_LANG, "source_text": en,
            "translations": translations,
            "metadata": {**meta, "votes": split, **({"scoped": uses} if uses else {})} if split else meta,
        })  # fmt: skip
    return sorted(out, key=lambda x: x["id"])


# ----------------------------------------------------------------------------- 파생: 특성(`[[...]]` 대치 대상)
TRAIT_FIELDS = frozenset({"traits", "back_traits"})


def split_traits(text: str) -> list[str]:
    """ "Humanoid. Monster. Ghoul." → ["Humanoid", "Monster", "Ghoul"]. 마침표는 언어마다 다를 수 있다(。)."""
    return [t.strip() for t in text.replace("。", ".").split(".") if t.strip()]


def trait_items(pairs: Iterable[Pair], langs: Sequence[str]) -> list[dict[str, Any]]:
    """기존 `keywords_prep.json` 형식(키워드 큐레이션 도구가 읽는 형식). 카드 특성 칸을 마침표로 나눠,
    개수가 같으면 위치로 짝짓는다. 언어별 값: 후보가 하나면 문자열, 여럿이면 빈도순 목록(큐레이션 대상).
    id는 기존 규칙 uuid5("kw|<영어 소문자>"). 득표는 `metadata.votes`에 남긴다."""
    pairs = list(pairs)
    accepted = accepted_same(pairs, langs)
    latin = latin_languages(pairs, langs)
    votes: dict[str, dict[str, Counter[str]]] = {}
    seen: Counter[str] = Counter()
    for p in pairs:
        if p.source != "arkhamdb_card" or p.field not in TRAIT_FIELDS:
            continue
        en = split_traits(p.en)
        seen.update(en)
        for lang in langs:
            if not usable(p, lang, accepted):
                continue
            tr = split_traits(p.translations[lang])
            if len(tr) != len(en):
                continue
            for e, t in zip(en, tr, strict=True):
                if t == e and lang not in latin and not script_neutral(e):
                    continue  # 칸은 번역됐어도 이 특성만 원문 그대로 남은 경우(ko의 "Manifold")
                votes.setdefault(e, {}).setdefault(lang, Counter())[t] += 1
    out = []
    for en, n in seen.items():
        translations: dict[str, Any] = {SOURCE_LANG: en}
        vote_meta = {}
        for lang, c in votes.get(en, {}).items():
            ranked = [t for t, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))]
            translations[lang] = ranked[0] if len(ranked) == 1 else ranked
            vote_meta[lang] = dict(c)
        out.append({
            "id": stable_id("kw", en.lower()), "source_lang": SOURCE_LANG, "source_text": en,
            "translations": translations, "metadata": {"category": "trait", "cards": n, "votes": vote_meta},
        })  # fmt: skip
    return sorted(out, key=lambda x: x["id"])


def is_curated(val: Any) -> bool:
    return isinstance(val, list) and len(val) > 1 and val[-1] == CURATED_FLAG


def merge_trait_curation(
    new: Sequence[dict[str, Any]], existing: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """다시 만든 특성 목록에 기존 큐레이션을 얹는다.

    - 큐레이션된 언어 값(`[선택, 후보…, "__CURATED__"]`)은 그대로 둔다. 새 데이터에 없던 후보가 생기면
      플래그 앞에 넣고 보고한다(선택값은 바꾸지 않는다).
    - 큐레이션 안 된 값은 새로 만든 값으로 바꾼다. 새 데이터에 그 언어 값이 없으면 기존 값(번역 후보 생성
      결과 등)을 그대로 두고, `metadata.generated`도 옮긴다.
    - 새 데이터에 없는 기존 항목은 큐레이션된 언어가 있을 때만 남기고(`metadata.not_in_source`), 나머지는 버린다.
    """
    old = {x["id"]: x for x in existing}
    report: dict[str, Any] = {
        "kept_curated": 0,
        "new_candidates": [],
        "dropped": [],
        "kept_not_in_source": [],
    }
    out = []
    for item in new:
        item = json.loads(json.dumps(item))
        prev_item = old.get(item["id"], {})
        prev = prev_item.get("translations", {})
        if prev_item.get("metadata", {}).get("generated"):
            item.setdefault("metadata", {})["generated"] = prev_item["metadata"]["generated"]
        for lang, val in prev.items():
            if not is_curated(val):
                if val and lang not in item["translations"]:
                    item["translations"][lang] = val  # 새 데이터에 없는 후보(생성 결과 등)는 남긴다
                continue
            report["kept_curated"] += 1
            cands = item["translations"].get(lang)
            cands = [cands] if isinstance(cands, str) else (cands or [])
            extra = [c for c in cands if c not in val]
            if extra:
                report["new_candidates"].append(
                    {"en": item["source_text"], "lang": lang, "added": extra}
                )
            item["translations"][lang] = val[:-1] + extra + [CURATED_FLAG]
        out.append(item)
    new_ids = {x["id"] for x in new}
    for oid, x in old.items():
        if oid in new_ids:
            continue
        if any(is_curated(v) for v in x.get("translations", {}).values()):
            kept = json.loads(json.dumps(x))
            kept.setdefault("metadata", {})["not_in_source"] = True
            out.append(kept)
            report["kept_not_in_source"].append(x["source_text"])
        else:
            report["dropped"].append(x["source_text"])
    return sorted(out, key=lambda x: x["id"]), report


def pair_record(p: Pair) -> dict[str, Any]:
    return {
        "id": p.id, "source": p.source, "key": p.key, "field": p.field, "side": p.side,
        "en": p.en, "translations": p.translations, "status": p.status, "metadata": p.metadata,
    }  # fmt: skip
