import json
from pathlib import Path

import pytest

from games.ahlcg.adapters.card_pairs import (
    accepted_same,
    apply_overlays,
    arkhamcards_po_pairs,
    arkhamdb_card_pairs,
    merge_trait_curation,
    pick_translation,
    proper_noun_items,
    script_neutral,
    stable_id,
    status_of,
    tm_items,
    trait_items,
)


def write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


@pytest.fixture
def arkhamdb(tmp_path: Path) -> Path:
    root = tmp_path / "db"
    write(root / "pack/core/core.json", [
        {"code": "01001", "name": "Ghoul Priest", "type_code": "enemy", "is_unique": True,
         "text": "Hunter.\nPrey - Highest combat.", "traits": "Humanoid. Monster. Ghoul. Elite."},
        {"code": "01002", "name": "Rotting Remains", "type_code": "treachery",
         "text": "<b>Revelation</b> - Test [willpower] (3).", "back_text": "Flip it."},
    ])  # fmt: skip
    write(root / "translations/xx/pack/core/core.json", [
        {"code": "01001", "name": "Ghoul-P", "text": "H.\nP.", "traits": "Humanoid. Monster. Ghoul. Elite."},
        {"code": "01002", "name": "Rotting Remains", "text": "<b>Revelation</b> - Test [willpower] (3)."},
    ])  # fmt: skip
    return root


def test_status_distinguishes_missing_same_translated():
    assert status_of("Draw 1 card.", None) == "missing"
    assert status_of("Draw 1 card.", "  ") == "missing"
    assert status_of("Draw 1 card.", "Draw 1 card.") == "same_as_source"
    assert status_of("Draw 1 card.", "X") == "translated"
    old = "[fast] When you would be dealt damage, exhaust this card: Cancel 1 of that damage."
    new = "[free] When you would be dealt damage, exhaust this card: Cancel 1 of that damage."
    assert status_of(old, new) == "stale_copy"  # 이전 판 영어 복사본
    assert status_of("Humanoid. Possessed. Elite.", "Humanoid. Besessen. Elite.") == "translated"


def test_script_neutral_is_for_acronyms_not_caps_sentences():
    assert script_neutral("F.I.R.E.") and script_neutral("VIP") and script_neutral("M1911") and script_neutral("…?")
    assert not script_neutral("AIR... PLEASE, I NEED AIR...")
    assert not script_neutral("BURN... LET IT BURN...")
    assert not script_neutral("Daniela Reyes")


def test_card_pairs_status_and_side(arkhamdb: Path):
    pairs, conflicts = arkhamdb_card_pairs(arkhamdb, ["xx"])
    by = {(p.key, p.field): p for p in pairs}
    assert conflicts == []
    assert by[("01001", "name")].status["xx"] == "translated"
    assert by[("01002", "name")].status["xx"] == "same_as_source"
    assert by[("01002", "text")].status["xx"] == "same_as_source"
    assert by[("01002", "back_text")].status["xx"] == "missing"
    assert by[("01002", "back_text")].side == "back"


def test_pick_translation_dedupes_and_flags_conflict():
    a = {"code": "1", "name": "A", "_file": "p/a.json"}
    assert pick_translation([a, {**a, "_file": "p/b.json"}], "p/a.json") == a
    b = {"code": "1", "name": "B", "_file": "p/a.json"}
    assert pick_translation([a, b], "p/a.json") is None
    assert pick_translation([a, {**b, "_file": "p/b.json"}], "p/b.json")["name"] == "B"


def test_tm_lines_and_same_as_source_policy(arkhamdb: Path):
    pairs, _ = arkhamdb_card_pairs(arkhamdb, ["xx"])
    tm = {x["source_text"]: x for x in tm_items(pairs, ["xx"])}
    assert tm["Hunter."]["translations"]["xx"] == "H."  # 줄 수가 같으면 줄 단위
    assert tm["Hunter."]["id"] == stable_id("tm", "Hunter.")
    assert "xx" not in tm["<b>Revelation</b> - Test [willpower] (3)."]["translations"]  # 본문 복사본은 미번역
    # xx는 라틴 문자 언어이고 이 카드는 다른 필드가 번역됐으므로, 그대로 둔 특성은 번역으로 인정
    assert tm["Humanoid. Monster. Ghoul. Elite."]["translations"]["xx"] == "Humanoid. Monster. Ghoul. Elite."


def test_proper_nouns_drop_names_copied_from_source(arkhamdb: Path):
    pairs, _ = arkhamdb_card_pairs(arkhamdb, ["xx"])
    pn = {x["source_text"]: x for x in proper_noun_items(pairs, ["xx"])}
    assert pn["Ghoul Priest"]["translations"]["xx"] == "Ghoul-P"
    assert pn["Ghoul Priest"]["metadata"]["is_unique"] is True
    assert "xx" not in pn["Rotting Remains"]["translations"]  # 원문 복사본은 미번역


def test_po_pairs_missing_and_fuzzy(tmp_path: Path):
    po = tmp_path / "ac/i18n/xx/campaigns/c/s.po"
    po.parent.mkdir(parents=True)
    po.write_text('msgid ""\nmsgstr ""\n"Language: xx\\n"\n\nmsgid "Hello"\nmsgstr "Hi"\n\n'
                  'msgid "Empty"\nmsgstr ""\n\n#, fuzzy\nmsgid "Fuzzy"\nmsgstr "F"\n\n'
                  'msgctxt "masculine"\nmsgid "Dyer"\nmsgstr "D"\n', encoding="utf-8")  # fmt: skip
    pairs = {p.en: p for p in arkhamcards_po_pairs(tmp_path / "ac", ["xx"])}
    assert pairs["Hello"].status["xx"] == "translated"
    assert pairs["Empty"].status["xx"] == "missing"
    assert pairs["Fuzzy"].status["xx"] == "missing"
    assert pairs["Dyer"].metadata["msgctxt"] == "masculine"


def test_same_as_source_accepted_by_script_and_card_context(tmp_path: Path):
    root = tmp_path / "db"
    write(root / "pack/p/p.json", [
        {"code": "1", "name": "Daniela Reyes", "text": "Fight.", "type_code": "investigator"},
        {"code": "2", "name": "F.I.R.E.", "text": "Draw 1 card.", "type_code": "asset"},
        {"code": "3", "name": "Copied Card", "text": "Copied text."},
    ])  # fmt: skip
    write(root / "translations/ko/pack/p/p.json", [
        {"code": "1", "name": "Daniela Reyes", "text": "전투."},
        {"code": "2", "name": "F.I.R.E.", "text": "카드를 1장 뽑습니다."},
        {"code": "3", "name": "Copied Card", "text": "Copied text."},
    ])  # fmt: skip
    write(root / "translations/de/pack/p/p.json", [
        {"code": "1", "name": "Daniela Reyes", "text": "Kampf."},
        {"code": "2", "name": "F.I.R.E.", "text": "Ziehe 1 Karte."},
        {"code": "3", "name": "Copied Card", "text": "Copied text."},
    ])  # fmt: skip
    pairs, _ = arkhamdb_card_pairs(root, ["ko", "de"])
    acc = accepted_same(pairs, ["ko", "de"])
    by = {(p.key, p.field): p.id for p in pairs}
    assert (by[("1", "name")], "ko") not in acc  # 한글 언어에서 영어 그대로인 이름은 복사본
    assert (by[("1", "name")], "de") in acc  # 라틴 문자 언어, 번역된 카드의 이름
    assert (by[("2", "name")], "ko") in acc  # 소문자 없는 약어는 언어와 상관없이
    assert (by[("3", "name")], "de") not in acc  # 손대지 않은 카드는 복사본
    assert (by[("3", "text")], "de") not in acc


def test_traits_align_by_position_and_vote(tmp_path: Path):
    root = tmp_path / "db"
    write(root / "pack/p/p.json", [
        {"code": "1", "name": "A", "traits": "Humanoid. Monster."},
        {"code": "2", "name": "B", "traits": "Monster. Ghoul."},
        {"code": "3", "name": "C", "traits": "Monster."},
        {"code": "4", "name": "D", "traits": "Manifold. Monster."},
    ])  # fmt: skip
    write(root / "translations/ko/pack/p/p.json", [
        {"code": "1", "name": "가", "traits": "인간형. 괴물."},
        {"code": "2", "name": "나", "traits": "괴물. 구울."},
        {"code": "3", "name": "다", "traits": "괴수."},
        {"code": "4", "name": "라", "traits": "Manifold. 괴물."},
    ])  # fmt: skip
    pairs, _ = arkhamdb_card_pairs(root, ["ko"])
    t = {x["source_text"]: x for x in trait_items(pairs, ["ko"])}
    assert t["Monster"]["translations"]["ko"] == ["괴물", "괴수"]  # 후보가 여럿이면 빈도순 목록
    assert t["Monster"]["id"] == stable_id("kw", "monster")
    assert t["Ghoul"]["translations"]["ko"] == "구울"
    assert "ko" not in t["Manifold"]["translations"]  # 한글 언어에서 원문 그대로 남은 특성은 미번역


def test_merge_keeps_curation_and_reports_new_candidates():
    new = [
        {"id": "a", "source_text": "Dark Young", "translations": {"en": "Dark Young", "ko": ["슈브 니구라스의 어린 것", "새후보"]}},
        {"id": "b", "source_text": "Ghoul", "translations": {"en": "Ghoul", "ko": "구울"}},
    ]  # fmt: skip
    old = [
        {"id": "a", "source_text": "Dark Young",
         "translations": {"ko": ["암흑의 자손", "슈브 니구라스의 어린 것", "__CURATED__"]}},
        {"id": "b", "source_text": "Ghoul", "translations": {"ko": ["굴", "구울"]}},
        {"id": "c", "source_text": "???", "translations": {"ko": "???"}},
        {"id": "d", "source_text": "Old Trait", "translations": {"ko": ["옛 특성", "__CURATED__"]}},
    ]  # fmt: skip
    merged, report = merge_trait_curation(new, old)
    m = {x["id"]: x for x in merged}
    assert m["a"]["translations"]["ko"] == ["암흑의 자손", "슈브 니구라스의 어린 것", "새후보", "__CURATED__"]
    assert m["b"]["translations"]["ko"] == "구울"  # 큐레이션 안 된 값은 새 값으로
    assert "c" not in m and m["d"]["metadata"]["not_in_source"] is True
    assert report["new_candidates"] == [{"en": "Dark Young", "lang": "ko", "added": ["새후보"]}]


def test_overlays_fill_missing_language_only(arkhamdb: Path):
    pairs, _ = arkhamdb_card_pairs(arkhamdb, ["xx"])
    overlays = [
        {"key": "01001", "field": "name", "lang": "ja", "text": "グール司祭", "source": "pdf"},
        {"key": "01001", "field": "name", "lang": "xx", "text": "other", "source": "pdf"},  # 원본 번역이 이긴다
        {"key": "09999", "field": "name", "lang": "ja", "text": "x", "source": "pdf"},  # 짝 없음
    ]
    out, report = apply_overlays(pairs, overlays)
    assert report == {"applied": 1, "kept_existing": 1, "no_pair": 1}
    name = next(p for p in out if p.key == "01001" and p.field == "name")
    assert name.translations == {"xx": "Ghoul-P", "ja": "グール司祭"}
    assert name.status["ja"] == "translated"
    assert name.metadata["translation_source"] == {"ja": "pdf"}
    pn = {x["source_text"]: x for x in proper_noun_items(out, ["xx", "ja"])}
    assert pn["Ghoul Priest"]["translations"]["ja"] == "グール司祭"
    with pytest.raises(ValueError, match="겹친다"):
        apply_overlays(pairs, overlays[:1] * 2)
