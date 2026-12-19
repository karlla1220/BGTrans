import json
from pathlib import Path

import pytest

from src.store.product_tm import load_product_tm


def write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def card(i: str, en: str, key: str = "text") -> dict:
    return {"id": i, "source_lang": "en", "source_text": en,
            "translations": {"en": en, "ko": "가"}, "metadata": {"source_key": key}}  # fmt: skip


def test_load_product_tm_joins_card_rule_and_manual(tmp_path):
    data, gen = tmp_path / "data", tmp_path / "gen"
    write(gen / "card_pairs/translation_memory_final.json",
          [card("c1", "Draw 1 card."), card("t1", "Police. Warden.", "traits")])  # fmt: skip
    write(data / "official_tm/rule_pairs/rule_pairs.json", [card("r1", "The act deck advances.")])
    write(data / "official_tm/card_text/card_text_pairs.json", [card("e1", "Forced - After you leave.")])
    write(data / "translation_memory_manual.json",
          [{"en": "Objective - advance.", "ko": "목표 - 진행합니다.", "type_code": "act",
            "pack_code": "manual", "source_key": "text"}])  # fmt: skip
    write(data / "tm_term_fixes.json", {"_about": "", "ko": []})
    items, info = load_product_tm(data, gen)
    assert info == {"term_fixes": {}, "card": 1, "card_traits_dropped": 1, "rule_pairs": 1, "card_text": 1,
                    "manual": 1}  # fmt: skip
    assert "t1" not in {x["id"] for x in items}  # 특성 칸은 TM에 넣지 않는다(특성은 대치가 맡는다)
    manual = items[-1]
    assert manual["source_text"] == "Objective - advance."
    assert manual["translations"] == {"en": "Objective - advance.", "ko": "목표 - 진행합니다."}
    assert manual["metadata"] == {"type_code": "act", "pack_code": "manual", "source_key": "text"}
    assert load_product_tm(data, gen)[0][-1]["id"] == manual["id"]  # 다시 읽어도 같은 id


def test_load_product_tm_stops_without_rule_pairs(tmp_path):
    write(tmp_path / "gen/card_pairs/translation_memory_final.json", [])
    write(tmp_path / "data/translation_memory_manual.json", [])
    with pytest.raises(FileNotFoundError):
        load_product_tm(tmp_path / "data", tmp_path / "gen")


def test_term_fixes_change_translations_and_stop_when_unused(tmp_path):
    data, gen = tmp_path / "data", tmp_path / "gen"
    c = card("c1", "Spawn at Hibb's Roadhouse.")
    c["translations"]["ko"] = "히브의 가로변 식당에 출현시킵니다."
    write(gen / "card_pairs/translation_memory_final.json", [c])
    write(data / "official_tm/rule_pairs/rule_pairs.json", [])
    write(data / "official_tm/card_text/card_text_pairs.json", [])
    write(data / "translation_memory_manual.json", [])
    write(data / "tm_term_fixes.json", {"ko": [{"from": "히브의 가로변 식당", "to": "히브의 가로변식당", "why": ""}]})
    items, info = load_product_tm(data, gen)
    assert items[0]["translations"]["ko"] == "히브의 가로변식당에 출현시킵니다."
    assert info["term_fixes"] == {"ko:히브의 가로변 식당": 1}
    write(data / "tm_term_fixes.json", {"ko": [{"from": "없는 표기", "to": "x", "why": ""}]})
    with pytest.raises(ValueError):
        load_product_tm(data, gen)


def test_load_product_tm_skips_missing_manual_examples(tmp_path):
    data, gen = tmp_path / "data", tmp_path / "gen"
    write(gen / "card_pairs/translation_memory_final.json", [card("c1", "Draw 1 card.")])
    write(data / "official_tm/rule_pairs/rule_pairs.json", [])
    write(data / "official_tm/card_text/card_text_pairs.json", [])
    write(data / "tm_term_fixes.json", {"ko": []})
    items, info = load_product_tm(data, gen)
    assert [x["id"] for x in items] == ["c1"] and info["manual"] == 0
