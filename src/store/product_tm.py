"""제품 TM: 검색과 Dense 벡터가 쓰는 TM 문장 전체를 한 곳에서 모은다.

- 카드·캠페인 문장: `generated/card_pairs/translation_memory_final.json`. 특성 칸(`traits`, `back_traits`)은 넣지 않는다.
  특성은 전처리 대치가 맡고, 특성 줄("Police. Warden. → 경찰. 파수꾼.")은 쓰임새를 보여 주지 못하면서 같은 낱말이
  직함·일반 낱말로 쓰인 문장을 특성 번역으로 끌고 간다(2026-12-03, the Warden → 파수꾼)
- 규칙 참조 안내서·규칙 보충 해설: 저장소 `games/<game>/data/official_tm/rule_pairs/rule_pairs.json`(`games/ahlcg/scripts/build_rule_pairs.py`).
  FAQ 짝(`faq_pairs.json`)은 넣지 않는다. 카드별 질의응답이라 카드 이름·용어가 옛 번역인 경우가 많고, 문형·문체는
  규칙 짝이 이미 보여 준다.
- 허브에 인용된 공식 카드 문구: 저장소 `games/<game>/data/official_tm/card_text/card_text_pairs.json`(`games/ahlcg/scripts/build_card_text_pairs.py`.
  정오표 개정 문구, FAQ 속 카드 문구 인용, 허브 카드 목록). 조우·시나리오 카드 공식 번역의 사실상 유일한 창구다.
- 손으로 쓴 예문: `games/<game>/data/translation_memory_manual.json`(로컬, git 제외, 없으면 건너뜀. `{en, <언어>..., type_code, pack_code, source_key}`)
- 표기 고침: `games/<game>/data/tm_term_fixes.json`(언어별 `from` → `to`). 외부 원본 번역의 표기가 확정 고유명사·용어와 갈린 것을
  모은 뒤에 바꾼다(원본은 고치지 않는다)

`scripts/build_tm_dense.py`와 `scripts/build_lancedb.py`가 같은 목록을 쓴다. 항목 모양은 TM과 같다
(id, source_lang, source_text, translations, metadata).
허브에서 정렬한 공식 짝(`games/<game>/data/official_tm/`)은 저장소에 두어, 허브나 Dense 서버 없이도 DB를 다시 만들 수 있게 한다.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

CARD_TM = "card_pairs/translation_memory_final.json"
RULE_PAIRS = "official_tm/rule_pairs/rule_pairs.json"
CARD_TEXT = "official_tm/card_text/card_text_pairs.json"
MANUAL_TM = "translation_memory_manual.json"
TERM_FIXES = "tm_term_fixes.json"
MANUAL_NS = uuid.UUID("0c4f7a52-8a0e-4b8e-9d0b-3f6f1c2a9e71")
MANUAL_META = ("type_code", "pack_code", "source_key")
TRAIT_KEYS = frozenset({"traits", "back_traits"})


def manual_items(rows: list[dict]) -> list[dict]:
    out = []
    for x in rows:
        tr = {k: v for k, v in x.items() if k not in MANUAL_META and isinstance(v, str)}
        out.append({
            "id": str(uuid.uuid5(MANUAL_NS, x["en"])),
            "source_lang": "en",
            "source_text": x["en"],
            "translations": tr,
            "metadata": {k: x.get(k) for k in MANUAL_META},
        })  # fmt: skip
    return out


def apply_term_fixes(items: list[dict], fixes: dict) -> tuple[list[dict], dict[str, int]]:
    """언어별 표기 고침을 번역문에 적용한다. 반환: (항목, 고침마다 바뀐 행 수). 한 행도 바꾸지 못한 고침은 멈춘다."""
    counts: dict[str, int] = {}
    out = items
    for lang, rules in fixes.items():
        if lang.startswith("_"):
            continue
        for rule in rules:
            src, dst = rule["from"], rule["to"]
            n = 0
            new = []
            for x in out:
                tr = x.get("translations") or {}
                val = tr.get(lang)
                if isinstance(val, str) and src in val:
                    x = {**x, "translations": {**tr, lang: val.replace(src, dst)}}
                    n += 1
                new.append(x)
            if n == 0:
                raise ValueError(f"TM 표기 고침이 걸린 행이 없다: {lang} {src!r}")
            counts[f"{lang}:{src}"] = n
            out = new
    return out, counts


def product_tm_paths(data_dir: Path, generated_dir: Path) -> list[Path]:
    return [
        generated_dir / CARD_TM,
        data_dir / RULE_PAIRS,
        data_dir / CARD_TEXT,
        data_dir / MANUAL_TM,
        data_dir / TERM_FIXES,
    ]


def load_product_tm(data_dir: Path, generated_dir: Path) -> tuple[list[dict], dict]:
    """반환: (TM 항목, 출처별 개수). 손으로 쓴 예문 말고는 파일이 없으면 멈춘다(규칙 짝은 `games/ahlcg/scripts/build_rule_pairs.py`, 카드 문구 짝은 `games/ahlcg/scripts/build_card_text_pairs.py`로 만든다)."""
    card, rules, card_text, manual, fixes = (
        # 손으로 쓴 예문은 공식 표현을 옮겨 둔 로컬 파일이라 저장소에 없을 수 있다
        [] if p.name == MANUAL_TM and not p.exists() else json.loads(p.read_text(encoding="utf-8"))
        for p in product_tm_paths(data_dir, generated_dir)
    )
    traits = [x for x in card if (x.get("metadata") or {}).get("source_key") in TRAIT_KEYS]
    card = [x for x in card if (x.get("metadata") or {}).get("source_key") not in TRAIT_KEYS]
    items = [*card, *rules, *card_text, *manual_items(manual)]
    ids = [x["id"] for x in items]
    if len(set(ids)) != len(ids):
        raise ValueError("TM ID가 중복됐다")
    items, fixed = apply_term_fixes(items, fixes)
    return items, {
        "term_fixes": fixed,
        "card": len(card),
        "card_traits_dropped": len(traits),
        "rule_pairs": len(rules),
        "card_text": len(card_text),
        "manual": len(manual),
    }
