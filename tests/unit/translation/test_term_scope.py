"""고유명사 번역의 범위(게임 프로필 `term_scope`). LLM·게임 데이터 없이 돈다."""

import json

import pytest

from src.translation.preprocess import PreprocessConfig, tag_proper_nouns
from src.translation.prompt.fragments import GameProfile


def use(enc, pack, text, n=1):
    return {"encounter_code": enc, "pack_code": pack, "text": text, "n": n}


def config(scope=("encounter_code", "pack_code"), ko="경비실"):
    office = {
        "id": "pn_office", "source_text": "Security Office", "translations": {"en": "Security Office", "ko": ko},
        "metadata": {"category": "card_name", "votes": {"ko": {"경비실": 2, "보안실": 1}}, "scoped": {"ko": [
            use("the_miskatonic_museum", "tmm", "경비실", 2), use("fortune_and_folly", "fof", "보안실"),
            use(None, "promo", "보안실"),
        ]}},
    }  # fmt: skip
    hall = {"id": "pn_hall", "source_text": "Hall", "translations": {"en": "Hall", "ko": "홀"}, "metadata": {}}
    return PreprocessConfig("", {}, {}, [office, hall], [], proper_noun_scope=scope)


def names(cfg):
    return cfg.get_proper_noun_mapping("ko")


def test_narrowest_scope_with_an_official_name_wins():
    cfg = config()
    assert names(cfg.for_scope({"encounter_code": "fortune_and_folly", "pack_code": "fof"}))["Security Office"] == "보안실"
    assert names(cfg.for_scope({"encounter_code": None, "pack_code": "promo"}))["Security Office"] == "보안실"
    # 이 이름이 쓰인 적 없는 범위는 게임 전체 다수결
    assert names(cfg.for_scope({"encounter_code": "other", "pack_code": "x"}))["Security Office"] == "경비실"
    scoped = cfg.for_scope({"encounter_code": "fortune_and_folly"})
    assert tag_proper_nouns("Enter the Security Office.", scoped, "ko") == "Enter the <<보안실>>."


def test_unchanged_scope_returns_same_config():
    cfg = config()
    assert cfg.for_scope({"encounter_code": "the_miskatonic_museum"}) is cfg
    assert cfg.for_scope({}) is cfg
    assert names(config(scope=()).for_scope({"encounter_code": "fortune_and_folly"}))["Security Office"] == "경비실"


def test_curated_override_is_kept_in_every_scope():
    cfg = config(ko=["경비실", "__CURATED__"])
    assert names(cfg.for_scope({"encounter_code": "fortune_and_folly"}))["Security Office"] == "경비실"


def test_profile_rejects_scoping_game_wide_terms(tmp_path, monkeypatch):
    (tmp_path / "profile.json").write_text(json.dumps({"term_scope": {"trait": ["pack_code"]}}))
    monkeypatch.setattr("src.translation.prompt.fragments.game_dir", lambda _g: tmp_path)
    with pytest.raises(ValueError, match="term_scope"):
        GameProfile.load(tmp_path, "x")
    (tmp_path / "profile.json").write_text(json.dumps({"term_scope": {"proper_noun": ["pack_code"]}}))
    assert GameProfile.load(tmp_path, "x").term_scope == {"proper_noun": ("pack_code",)}
