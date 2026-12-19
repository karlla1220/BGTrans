import json
import tempfile
import unittest
from pathlib import Path

from src.core.games import game_data_dir
from src.translation.preprocess import (
    PreprocessConfig,
    load_preprocess_config,
    preserve_icons,
    restore_icons,
    tag_proper_nouns,
)


class TestPreprocessFunctions(unittest.TestCase):
    def setUp(self):
        # 아이콘·특성은 저장소 data/, 고유명사는 빈 목록을 가진 임시 generated/
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.generated = Path(tmp.name)
        (self.generated / "card_pairs").mkdir()
        # 큐레이션 파일 data/proper_nouns.json의 id가 생성 파일에 있어야 한다(원문만 가진 항목으로 채운다)
        cur_path = game_data_dir() / "proper_nouns.json"
        curation = json.loads(cur_path.read_text(encoding="utf-8")) if cur_path.exists() else []
        base = [{"id": c["id"], "source_text": c["source_text"], "translations": {"en": c["source_text"]}}
                for c in curation]  # fmt: skip
        (self.generated / "card_pairs" / "proper_nouns_final.json").write_text(json.dumps(base))
        # 특성·고유명사 큐레이션은 저장소에 없다(games/ahlcg/scripts/bootstrap.sh가 만든다). 없으면 실제 데이터 테스트는 건너뛴다
        ready = (game_data_dir() / "traits.json").exists() and cur_path.exists()
        self._config = load_preprocess_config(game_data_dir(), self.generated) if ready else None

    @property
    def config(self):
        if self._config is None:
            self.skipTest("게임 데이터가 없다: games/ahlcg/scripts/bootstrap.sh를 먼저 돌린다")
        return self._config

    def test_extra_traits_add_to_official_but_never_override(self):
        official = self.config  # 게임 데이터(traits.json)가 없으면 건너뛴다
        extra = self.generated / "extra_traits.json"  # 절대 경로는 data_dir 기준을 무시한다
        extra.write_text(json.dumps([{"source_text": "Virtual",
                                      "translations": {"en": "Virtual", "ko": ["가상", "__CURATED__"]}}]),
                         encoding="utf-8")  # fmt: skip
        cfg = load_preprocess_config(game_data_dir(), self.generated, extra_traits_files=[str(extra)])
        self.assertEqual(cfg.get_keyword_mapping("ko")["Virtual"], "가상")
        self.assertEqual(official.get_keyword_mapping("ko").get("Virtual"), None)
        with self.assertRaisesRegex(ValueError, "공식 특성과 겹친다"):
            load_preprocess_config(game_data_dir(), self.generated, extra_traits_files=["traits.json"])

    def test_missing_data_file_fails(self):
        with self.assertRaises(FileNotFoundError):
            load_preprocess_config(game_data_dir(), self.generated / "nowhere")

    def test_keyword_mapping_uses_confirmed_values_only(self):
        from src.translation.preprocess import PreprocessConfig

        cfg = PreprocessConfig(
            icon_pattern_str="",
            icon_placeholder_map={},
            placeholder_icon_map={},
            proper_nouns=[],
            keywords=[
                {"source_text": "Item", "translations": {"ko": "물품"}},
                {"source_text": "Omen", "translations": {"ko": ["징조", "전조", "__CURATED__"]}},
                {"source_text": "Misfortune", "translations": {"ko": ["액운", "불행"]}},
                {"source_text": "Blank", "translations": {"ko": ["__CURATED__"]}},
            ],
        )
        self.assertEqual(cfg.get_keyword_mapping("ko"), {"Item": "물품", "Omen": "징조"})

    def test_icon_preservation_and_restore_roundtrip(self):
        text = "Deal 1 [action] damage to an enemy."
        processed, icon_map = preserve_icons(text, self.config)
        restored = restore_icons(processed, icon_map, self.config)
        self.assertEqual(restored, text)

    def test_proper_noun_tagging(self):
        # Use small fabricated proper noun for deterministic test
        # Create a custom config with test data
        from src.translation.preprocess import PreprocessConfig

        test_config = PreprocessConfig(
            icon_pattern_str=self.config.icon_pattern_str,
            icon_placeholder_map=self.config.icon_placeholder_map,
            placeholder_icon_map=self.config.placeholder_icon_map,
            proper_nouns=[{"source_text": "Miskatonic", "translations": {"ko": "미스캐토닉"}}],
            keywords=self.config.keywords,
        )
        res = tag_proper_nouns("Go to the Miskatonic Library.", test_config, lang_tgt="ko")
        self.assertIn("<<미스캐토닉>>", res)

    def _pn_config(self, nouns):
        from src.translation.preprocess import PreprocessConfig

        return PreprocessConfig(
            icon_pattern_str=self.config.icon_pattern_str,
            icon_placeholder_map=self.config.icon_placeholder_map,
            placeholder_icon_map=self.config.placeholder_icon_map,
            proper_nouns=[{"source_text": s, "translations": {"ko": k}} for s, k in nouns],
            keywords=self.config.keywords,
        )

    def test_proper_noun_plural_singular_possessive(self):
        cfg = self._pn_config(
            [("Nightgaunts", "나이트건트"), ("Cthulhu", "크툴루"), ("Bannion", "배니언")]
        )
        self.assertEqual(
            tag_proper_nouns("Each Nightgaunt enemy", cfg, "ko"), "Each <<나이트건트>> enemy"
        )
        self.assertEqual(tag_proper_nouns("Cthulhu's spawn", cfg, "ko"), "<<크툴루>>'s spawn")
        self.assertEqual(
            tag_proper_nouns("the Bannions arrive", cfg, "ko"), "the <<배니언>> arrive"
        )
        self.assertEqual(tag_proper_nouns("Nightgaunts’ wings", cfg, "ko"), "<<나이트건트>>’ wings")

    def test_proper_noun_longest_first_and_case(self):
        cfg = self._pn_config([("Ghoul", "구울"), ("Ghoul Priest", "구울 사제"), ("Dreams", "꿈")])
        self.assertEqual(
            tag_proper_nouns("The Ghoul Priest's doom and a Ghoul.", cfg, "ko"),
            "The <<구울 사제>>'s doom and a <<구울>>.",
        )
        self.assertEqual(tag_proper_nouns("Choose a dream.", cfg, "ko"), "Choose a dream.")
        self.assertEqual(tag_proper_nouns("Each Dream card", cfg, "ko"), "Each <<꿈>> card")

    def test_proper_noun_skips_untranslated_and_keeps_literal_punctuation(self):
        cfg = self._pn_config([("Tasks", "Tasks"), ("Fire!", "불이야!"), ("Tekeli-Li", "테켈리 리"),
                               ("Tekeli-li", "테켈리 리"), ("Mutated", "변이")])  # fmt: skip
        self.assertEqual(tag_proper_nouns("Task Force", cfg, "ko"), "Task Force")
        self.assertEqual(
            tag_proper_nouns("Fire 1 shot. Play Fire! now.", cfg, "ko"),
            "Fire 1 shot. Play <<불이야!>> now.",
        )
        self.assertEqual(
            tag_proper_nouns("the Tekeli-li deck", cfg, "ko"), "the <<테켈리 리>> deck"
        )
        self.assertEqual(tag_proper_nouns("a Mutation occurs", cfg, "ko"), "a Mutation occurs")

    def test_proper_noun_leaves_keyword_markers(self):
        cfg = self._pn_config([("Residents", "주민")])
        self.assertEqual(
            tag_proper_nouns("Draw a [[Resident]] card. Each Resident moves.", cfg, "ko"),
            "Draw a [[Resident]] card. Each <<주민>> moves.",
        )

    def test_keyword_replacement(self):
        from src.translation.preprocess import PreprocessConfig, replace_keywords

        test_config = PreprocessConfig(
            icon_pattern_str=self.config.icon_pattern_str,
            icon_placeholder_map=self.config.icon_placeholder_map,
            placeholder_icon_map=self.config.placeholder_icon_map,
            proper_nouns=self.config.proper_nouns,
            keywords=[{"source_text": "Hunter", "translations": {"ko": "사냥꾼"}}],
        )
        out = replace_keywords("[[Hunter]] attacks.", test_config, lang_tgt="ko")
        self.assertIn("[[사냥꾼]]", out)

    def _kw_config(self):
        from src.translation.preprocess import PreprocessConfig

        def kw(src, ko, form="plain"):
            return {"source_text": src, "translations": {"ko": ko}, "metadata": {"form": form}}

        return PreprocessConfig(
            icon_pattern_str=self.config.icon_pattern_str,
            icon_placeholder_map=self.config.icon_placeholder_map,
            placeholder_icon_map=self.config.placeholder_icon_map,
            proper_nouns=[],
            keywords=[],
            ability_keywords=[
                kw("Fast", "신속"),
                kw("Hunter", "사냥꾼"),
                kw("Aloof", "냉담한"),
                kw("Doomed", ["비운의", "파멸할"]),  # 확정 전: 바꾸지 않는다
                kw("Bonded", "결속", "paren"),
                kw("Victory", "승점", "number"),
                kw("Concealed", "은신", "number"),
                kw("Uses", "사용", "uses"),
            ],
            keyword_forms={
                "uses_units": {"_about": "", "ko": {"charges": "충전 N회"}},
                "number_forms": {
                    "_about": "",
                    "ko": {"_default": "{kw} {n}", "Victory": "{kw} {n}점"},
                },
            },
        )

    def test_ability_keyword_forms_are_per_language(self):
        import pytest

        from src.translation.preprocess import replace_ability_keywords

        cfg = self._kw_config()
        for k in cfg.ability_keywords:
            k["translations"]["ja"] = k["translations"]["ko"]
        with pytest.raises(KeyError, match="ja"):
            replace_ability_keywords("Fast.", cfg, "ja")

    def test_ability_keyword_lines(self):
        from src.translation.preprocess import replace_ability_keywords

        cfg = self._kw_config()

        def r(t):
            return replace_ability_keywords(t, cfg, "ko")

        self.assertEqual(
            r("Fast. Play only during your turn."), "<<신속>>. Play only during your turn."
        )
        self.assertEqual(r("Hunter. Doomed."), "<<사냥꾼>>. Doomed.")
        self.assertEqual(r("Bonded (Rod of Carnamagos)."), "<<결속>>(Rod of Carnamagos).")
        self.assertEqual(r("Fast. Uses (3 charges)."), "<<신속>>. <<사용(충전 3회)>>.")
        self.assertEqual(r("Uses (4 widgets)."), "<<사용>>(4 widgets).")
        self.assertEqual(r("Concealed 2. Victory X."), "<<은신 2>>. <<승점 X점>>.")
        self.assertEqual(
            r('Line one.\nIt gains: "Hunter. Fast."'),
            'Line one.\nIt gains: "<<사냥꾼>>. <<신속>>."',
        )

    def test_ability_keyword_in_text_is_narrow(self):
        from src.translation.preprocess import replace_ability_keywords

        cfg = self._kw_config()

        def r(t):
            return replace_ability_keywords(t, cfg, "ko")

        self.assertEqual(r("an enemy with <b>Victory 1</b>"), "an enemy with <b><<승점 1점>></b>")
        self.assertEqual(r("It loses the Aloof keyword."), "It loses the <<냉담한>> keyword.")
        self.assertEqual(r("<b>Hunter</b>"), "<b><<사냥꾼>></b>")
        self.assertEqual(r("Fast cars. A Hunter's mark."), "Fast cars. A Hunter's mark.")

    def test_preprocess_replaces_keywords_before_proper_nouns(self):
        from dataclasses import replace

        from src.translation.preprocess import preprocess_text

        cfg = replace(
            self._kw_config(),
            proper_nouns=[{"source_text": "Hunter", "translations": {"ko": "사냥꾼 카드"}},
                          {"source_text": "Rod of Carnamagos", "translations": {"ko": "카나마고스의 지팡이"}}],
        )  # fmt: skip
        self.assertEqual(
            preprocess_text("Hunter. Bonded (Rod of Carnamagos).", cfg, "ko").processed_text,
            "<<사냥꾼>>. <<결속>>(<<카나마고스의 지팡이>>).",
        )

    def _trait_config(self):
        from src.translation.preprocess import PreprocessConfig

        return PreprocessConfig(
            icon_pattern_str="",
            icon_placeholder_map={},
            placeholder_icon_map={},
            proper_nouns=[],
            keywords=[
                {"source_text": "Item", "translations": {"ko": "물품"}},
                {"source_text": "Tool", "translations": {"ko": "도구"}},
                {"source_text": "Cultist", "translations": {"ko": "추종자"}},
                {"source_text": "Hardship", "translations": {"ko": ["곤경", "결함"]}},
            ],
        )

    def test_trait_markers_ignore_case(self):
        from src.translation.preprocess import replace_keywords

        out = replace_keywords("the farthest [[cultist]] enemy", self._trait_config(), "ko")
        self.assertEqual(out, "the farthest [[추종자]] enemy")

    def test_traits_line_direct_translation(self):
        from src.translation.preprocess import translate_traits_line

        cfg = self._trait_config()
        self.assertEqual(translate_traits_line("Item. Tool.", cfg, "ko"), "물품. 도구.")
        self.assertIsNone(translate_traits_line("Item. Hardship.", cfg, "ko"))  # 확정 전 특성
        # 공식 번역이 이미 들어간 카드 파일: 대상 언어 확정 특성이면 그대로 둔다
        self.assertEqual(translate_traits_line("물품. 도구.", cfg, "ko"), "물품. 도구.")
        from src.translation.preprocess import UnknownTraitError

        with self.assertRaises(UnknownTraitError):
            translate_traits_line("Item. Unknown.", cfg, "ko")

    def test_proper_noun_curation_overlays_confirmed_only(self):
        from src.translation.preprocess import _overlay_confirmed

        base = [
            {"id": "a", "source_text": "Julia Stern", "translations": {"en": "Julia Stern"}},
            {"id": "b", "source_text": "Crossfire", "translations": {"en": "Crossfire"}},
        ]
        cur = [
            {
                "id": "a",
                "source_text": "Julia Stern",
                "translations": {"ko": ["줄리아 스턴", "__CURATED__"]},
            },
            {
                "id": "b",
                "source_text": "Crossfire",
                "translations": {"ko": ["십자포화", "교차 사격"]},
            },
        ]
        out = {x["id"]: x for x in _overlay_confirmed(base, cur)}
        self.assertEqual(out["a"]["translations"]["ko"], ["줄리아 스턴", "__CURATED__"])
        self.assertNotIn("ko", out["b"]["translations"])
        with self.assertRaises(ValueError):
            _overlay_confirmed(base, [{"id": "z", "source_text": "Z", "translations": {}}])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()


class TestCurationYieldsToOfficial(unittest.TestCase):
    def test_official_wins_unless_override(self):
        from src.translation.preprocess import _overlay_confirmed, superseded_curations

        base = [
            {
                "id": "a",
                "source_text": "Rookie Cop",
                "translations": {"en": "Rookie Cop", "ko": "신참 경찰"},
            },
            {
                "id": "b",
                "source_text": "Trench Coat",
                "translations": {"en": "Trench Coat", "ko": "트렌치 코트"},
            },
            {"id": "c", "source_text": "New Name", "translations": {"en": "New Name"}},
        ]
        cur = [
            {"id": "a", "source_text": "Rookie Cop", "translations": {"ko": ["신참 경관", "__CURATED__"]}},
            {"id": "b", "source_text": "Trench Coat", "translations": {"ko": ["트렌치코트", "트렌치 코트", "__CURATED__"]},
             "metadata": {"override": {"ko": {"official": "트렌치 코트"}}}},
            {"id": "c", "source_text": "New Name", "translations": {"ko": ["새 이름", "__CURATED__"]}},
        ]  # fmt: skip
        got = {x["id"]: x["translations"]["ko"] for x in _overlay_confirmed(base, cur)}
        self.assertEqual(got["a"], "신참 경찰")  # 공식이 생기면 큐레이션은 물러난다
        self.assertEqual(got["b"][0], "트렌치코트")  # override 표시 항목은 공식을 덮는다
        self.assertEqual(got["c"][0], "새 이름")
        self.assertEqual(
            superseded_curations(base, cur), [("Rookie Cop", "ko", "신참 경관", "신참 경찰")]
        )


def test_fix_number_particles_ko():
    from src.translation.preprocess import fix_number_particles_ko

    assert fix_number_particles_ko("<b>(→R1)</b>(으)로 진행합니다") == "<b>(→R1)</b>로 진행합니다"
    assert (
        fix_number_particles_ko("<b>(→R3)</b>(으)로, (→R10)(으)로")
        == "<b>(→R3)</b>으로, (→R10)으로"
    )
    assert (
        fix_number_particles_ko("[willpower] (3)을/를 테스트, 2이/가, 5와/과")
        == "[willpower] (3)을 테스트, 2가, 5와"
    )
    assert (
        fix_number_particles_ko("(인물 이름)은/는") == "(인물 이름)은/는"
    )  # 숫자 뒤가 아니면 그대로


def test_source_annotations_follow_replaced_tags():
    from src.translation.preprocess import (
        PreprocessConfig,
        annotate_sources,
        source_annotations,
        strip_source_annotations,
    )

    def item(en, ja, **meta):
        return {
            "source_text": en,
            "translations": {"en": en, "ja": [ja, "__CURATED__"]},
            "metadata": meta,
        }

    cfg = PreprocessConfig(
        icon_pattern_str="",
        icon_placeholder_map={},
        placeholder_icon_map={},
        proper_nouns=[item("Seth Bishop", "セス・ビショップ")],
        keywords=[item("Ally", "協力者")],
        ability_keywords=[
            item("Retaliate", "報復", form="plain"),
            item("Victory", "勝利ポイント", form="number"),
        ],
        keyword_forms={"uses_units": {"ja": {}}, "number_forms": {"ja": {"_default": "{kw} {n}"}}},
    )
    src = "Seth Bishop gains the retaliate keyword. Search for an [[Ally]] asset. Victory 1."
    ann = source_annotations(src, cfg, "ja")
    assert ann == {"セス・ビショップ": "Seth Bishop", "[[協力者]]": "Ally", "報復": "retaliate"}
    out = annotate_sources(
        "セス・ビショップは報復を得る。[[協力者]]属性。セス・ビショップと勝利ポイント 1。", ann
    )
    # 처음 나온 곳에만, [[ ]]면 그 뒤에, 표지가 없어도 글자로 찾는다
    assert (
        out
        == "セス・ビショップ<Seth Bishop>は報復<retaliate>を得る。[[協力者]]<Ally>属性。セス・ビショップと勝利ポイント 1。"
    )
    assert annotate_sources(out, ann) == out  # 이미 붙은 곳은 두다
    # 특성은 원문에 [[ ]]가 있을 때만, 번역문의 [[ ]]를 찾는다. 한 글자 고유명사는 찾지 않는다
    assert (
        annotate_sources("森林と[[森]]", {"[[森]]": "Woods", "森": "Mori"}) == "森林と[[森]]<Woods>"
    )
    assert "[[協力者]]" not in source_annotations("Search for an Ally.", cfg, "ja")
    assert "セス・ビショップ" not in source_annotations(
        "seth bishop", cfg, "ja"
    )  # 고유명사는 대소문자까지
    # 실제로 대치된 것만: 전처리 결과의 표지에 없는 후보는 버린다
    from src.translation.preprocess import replaced_annotations

    assert replaced_annotations("<<報復>> and [[協力者]]", ann) == {
        "報復": "retaliate",
        "[[協力者]]": "Ally",
    }
    # 키워드 줄의 키워드에는 붙이지 않는다
    assert "報復" not in source_annotations("Retaliate.\nSeth Bishop attacks.", cfg, "ja")
    assert (
        strip_source_annotations("<b>強制</b> – [[協力者]]<Ally>属性と『ロビー<Lobby>』")
        == "<b>強制</b> – [[協力者]]属性と『ロビー』"
    )


def test_bold_ability_label_is_not_a_card_name():
    from src.translation.preprocess import PreprocessConfig, tag_proper_nouns

    cfg = PreprocessConfig(
        icon_pattern_str="", icon_placeholder_map={}, placeholder_icon_map={},
        keywords=[], proper_nouns=[{"source_text": "Haunted", "translations": {"en": "Haunted", "ko": "귀신이 들리다"}, "metadata": {}}],
    )  # fmt: skip
    assert (
        tag_proper_nouns("<b>Haunted</b> - Lose 3 resources.", cfg, "ko")
        == "<b>Haunted</b> - Lose 3 resources."
    )
    assert tag_proper_nouns("Discard Haunted.", cfg, "ko") == "Discard <<귀신이 들리다>>."


def test_proper_noun_filter_rules():
    """(2026-12-07) 메타 이름은 표지가 있을 때만, 제목구 일부는 대치 안 함, 소문자 관사, 같은 길이면 카드 이름 먼저."""
    from src.translation.preprocess import PreprocessConfig, tag_proper_nouns

    def pn(en, ko, cat="card_name"):
        return {
            "source_text": en,
            "translations": {"en": en, "ko": ko},
            "metadata": {"category": cat},
        }

    cfg = PreprocessConfig(
        icon_pattern_str="", icon_placeholder_map={}, placeholder_icon_map={}, keywords=[],
        proper_nouns=[pn("Cultists", "사교", "encounters"), pn("Flying Terrors", "하늘에서 덮치는 공포", "encounters"),
                      pn("The Dunwich Legacy", "던위치의 유산", "cycles"), pn("Dunwich", "던위치", "encounters"),
                      pn("The Watcher", "감시자", "encounters"), pn("Watcher's Grasp", "감시자의 손아귀"),
                      pn("Vault", "보관소"), pn("Ghoul Priest", "구울 사제"), pn("The Crater", "크레이터"),
                      pn("The Clover Club Lounge", "클로버 클럽 라운지"), pn("Clover Club", "클로버 클럽", "encounters")],
    )  # fmt: skip
    assert (
        tag_proper_nouns('under "Cultists Who Got Away,"', cfg, "ko")
        == 'under "Cultists Who Got Away,"'
    )
    assert (
        tag_proper_nouns("the <b>Cultists</b> encounter set", cfg, "ko")
        == "the <b><<사교>></b> encounter set"
    )
    assert (
        tag_proper_nouns("the set-aside Flying Terrors encounter set", cfg, "ko").count(
            "<<하늘에서"
        )
        == 1
    )
    assert (
        tag_proper_nouns("<b>Interlude: The Vault Core</b>", cfg, "ko")
        == "<b>Interlude: The Vault Core</b>"
    )
    assert (
        tag_proper_nouns("Discard the Vault. Attack the Ghoul Priest.", cfg, "ko").count("<<") == 2
    )
    # 메타 이름은 표지 없이 두고, 세 낱말 이상 이름은 소문자 관사도 맞춘다
    assert "<<" not in tag_proper_nouns('who "survived the Dunwich Legacy"', cfg, "ko")
    assert (
        tag_proper_nouns("after the Dunwich Legacy campaign", cfg, "ko")
        == "after <<던위치의 유산>> campaign"
    )
    assert (
        tag_proper_nouns("Move to the Clover Club Lounge.", cfg, "ko")
        == "Move to <<클로버 클럽 라운지>>."
    )
    assert (
        tag_proper_nouns("resolving The Watcher's Grasp", cfg, "ko")
        == "resolving The <<감시자의 손아귀>>"
    )
    # 두 낱말 이름은 소문자 관사로 맞추지 않는다
    assert "<<" not in tag_proper_nouns("Explore the Crater of Unbinding.", cfg, "ko")


def test_icon_in_a_name_does_not_enter_the_text():
    """`Crustacean Hybrid [day]` is called Crustacean Hybrid in the text: no `[day]` after the translation."""
    cfg = PreprocessConfig(
        icon_pattern_str=r"\[[a-z_]+\]",
        icon_placeholder_map={},
        placeholder_icon_map={},
        proper_nouns=[],
        keywords=[],
    )
    out = tag_proper_nouns(
        "Crustacean Hybrid gets +X health.",
        cfg,
        "ko",
        extra={"Crustacean Hybrid [day]": "혼종 가재 [day]"},
    )
    assert out == "<<혼종 가재>> gets +X health."
