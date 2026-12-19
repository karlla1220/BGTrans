"""제품 용어집: 전처리가 쓰는 것과 같은 확정 번역을 가진 용어만 모은다.

- 고유명사: `generated/card_pairs/proper_nouns_final.json` 위에 `games/<game>/data/proper_nouns.json`의 확정값을 덧씌운 것
- 키워드: `games/<game>/data/traits.json`(특성)과 `games/<game>/data/ability_keywords.json`(능력 키워드)
- 게임 용어: `generated/game_terms/<lang>/game_terms_processed.json`

대상 언어 값이 확정이 아닌 항목(후보 리스트)은 뺀다. 번역 값은 언어마다 확정값(문자열)만 남긴다.
3차 평가 때의 필터도 따른다: source_text가 비었거나 '???'이면 빼고, 게임 용어가 아닌 2자 이하도 뺀다.
`scripts/build_term_tokens.py`와 `scripts/build_lancedb.py`가 같은 목록을 쓴다.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src.translation.preprocess import _confirmed_value, load_preprocess_config

GAME_TERMS_FILE = "game_terms_processed.json"


def game_terms_path(generated_dir: Path, lang: str) -> Path:
    """대상 언어의 게임 용어(`games/<game>/scripts/build_game_terms.py --lang`)."""
    return generated_dir / "game_terms" / lang / GAME_TERMS_FILE


def load_product_glossary(
    data_dir: Path, generated_dir: Path, lang: str
) -> tuple[list[dict], dict]:
    """반환: (항목 목록, 요약). 항목은 원본 모양(id, source_text, translations, metadata)에 `cls`를 더한 것."""
    config = load_preprocess_config(data_dir, generated_dir)
    game_terms = json.loads(game_terms_path(generated_dir, lang).read_text(encoding="utf-8"))
    sources = (
        ("proper_noun", config.proper_nouns),
        ("keyword", [*config.keywords, *config.ability_keywords]),
        ("game_term", game_terms),
    )
    rows: list[dict] = []
    seen: set[str] = set()
    unconfirmed: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    for cls, items in sources:
        for x in items:
            if x["id"] in seen:
                raise ValueError(f"용어집 ID가 중복됐다: {x['id']} ({x['source_text']})")
            seen.add(x["id"])
            src = (x.get("source_text") or "").strip()
            if not src or src == "???" or (len(src) <= 2 and cls != "game_term"):
                dropped[cls] += 1
                continue
            tr = {
                lg: v
                for lg, val in (x.get("translations") or {}).items()
                if (v := _confirmed_value(val)) is not None
            }
            if lang not in tr:
                unconfirmed[cls] += 1
                continue
            rows.append({**x, "source_text": src, "cls": cls, "translations": tr})
    info = {
        "lang": lang,
        "kept_by_cls": dict(Counter(r["cls"] for r in rows)),
        "unconfirmed_by_cls": dict(unconfirmed),
        "dropped_by_cls": dict(dropped),
        "dropped_reason": "source_text가 비었거나 '???'인 항목과 게임 용어가 아닌 2자 이하 항목",
    }
    return rows, info
