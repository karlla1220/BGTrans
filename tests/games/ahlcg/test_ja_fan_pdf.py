from games.ahlcg.adapters.ja_fan_pdf import CardFace, _fix_cmap, match_faces, parse_cards


def _hex(s: str) -> str:
    return s.encode("utf-16-be").hex().upper()


def test_fix_cmap_cuts_multi_char_values_but_keeps_ligatures():
    cmap = "\n".join(
        [
            "3 beginbfchar",
            f"<1E> <{_hex('君のターン')}>",
            f"<1F> <{_hex('fi')}>",
            f"<20> <{_hex('の')}>",
            "endbfchar",
            "1 beginbfrange",
            f"<21> <22> <{_hex('が開始')}>",
            "endbfrange",
        ]
    )
    fixed, n = _fix_cmap(cmap)
    assert n == 2
    assert f"<1E> <{_hex('君')}>" in fixed
    assert f"<1F> <{_hex('fi')}>" in fixed
    assert f"<21> <22> <{_hex('が')}>" in fixed


def test_fix_cmap_keeps_surrogate_pairs_whole():
    fixed, n = _fix_cmap(f"1 beginbfchar\n<01> <{_hex('𠮷野')}>\nendbfchar")
    assert n == 1
    assert f"<01> <{_hex('𠮷')}>" in fixed


TEXT = """目次
カード番号: 1-10.....2
カード番号: 1-10
カード番号 1
種別 探索者カード
面 表
原タイトル * Zoey Samaras
The Chef
タイトル * ゾーイ・サマラス
シェフ
本文 信仰者. ハンター.
{sym:r} 君が敵1 体と交戦中になった後で: リソーストークンを
1 個得る。
1/25
\f
カード番号22(21 と同じカード)
種別
危機カード
原タイトル
Grip of Madness
タイト
狂気の手
本文一階.
面 で始まる本文の行
カード番号(なし)
種別 プレイヤー・リファレンス・カード
原タイトル Reference
タイトル 参照
本文 x
180
種別 ロケーションカード
原タイトル Hall
タイトル ホール
カード番号
本文の代わり
"""


def test_parse_cards_number_variants_and_labels():
    faces = parse_cards(TEXT)
    assert [(f.number, f.note) for f in faces] == [
        ("1", ""),
        ("22", "(21 と同じカード)"),
        ("none", ""),
        ("180", ""),
    ]
    zoey, grip, ref, hall = faces
    assert zoey.title_en == "* Zoey Samaras / The Chef"
    assert zoey.title_ja == "* ゾーイ・サマラス / シェフ"
    assert zoey.body.startswith("信仰者. ハンター.\n{sym:r}")
    assert "1/25" not in zoey.body
    assert grip.title_ja == "狂気の手"
    assert grip.body == "一階.\n面 で始まる本文の行"  # 本文 뒤의 `面`은 칸 이름이 아니다
    assert ref.kind == "プレイヤー・リファレンス・カード"
    assert hall.body == "本文の代わり"


def test_align_units_keeps_order_and_merges():
    import numpy as np

    from games.ahlcg.adapters.ja_fan_pdf import align_units

    # 영어 2줄, 일본어 4문단: 0→0, 1·2→1(플레이버가 두 문단), 3은 버림
    sim = np.array([[0.9, 0.2, 0.1, 0.1], [0.3, 0.7, 0.6, 0.2]])
    score, al = align_units(sim, 0.4)
    assert al == {0: [0], 1: [1, 2]}
    assert abs(score - (0.5 + 0.3 + 0.2)) < 1e-9
    # 순서를 거스르는 짝은 고르지 않는다: 문단 1이 줄 0과 더 비슷해도 줄 1 뒤에 오면 줄 1로
    sim = np.array([[0.2, 0.8], [0.9, 0.5]])
    _, al = align_units(sim, 0.4)
    assert al == {1: [0, 1]}


def test_icon_tags():
    from games.ahlcg.adapters.ja_fan_pdf import icon_tags

    assert (
        icon_tags("{sym:n}: 調査する。{sym:w}+1 {sym:Z}")
        == "[action]: 調査する。[willpower]+1 {sym:Z}"
    )


def test_rules_reference_entries_and_heading_split():
    import importlib.util
    from pathlib import Path

    from games.ahlcg.adapters.ja_fan_pdf import rules_reference_entries

    text = "\n".join([
        "用語集", "能力", " ", " <Ability>", "能力とは<Ability>、ゲーム用語です。", "1 / 36",
        "持続能力<Constant Ability>", "持続能力は常に作用します。", "",
        "攻撃する側、攻撃された", "", "<Attacker, Attacked>", "攻撃の説明。",
        "付録 I: 開始手順", "付録の本文",
    ])  # fmt: skip
    assert rules_reference_entries(text) == [
        ("能力", "Ability", "能力とは、ゲーム用語です。"),
        ("持続能力", "Constant Ability", "持続能力は常に作用します。"),
        ("攻撃する側、攻撃された", "Attacker, Attacked", "攻撃の説明。"),
    ]
    path = Path(__file__).resolve().parents[3] / "games/ahlcg/scripts/build_rulebook_ja_fan.py"
    spec = importlib.util.spec_from_file_location("build_rulebook_ja_fan", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    keys = {mod.en_key(c) for c in mod.en_candidates("Automatic Failure/Success")}
    assert {"automatic failure", "automatic success"} <= keys
    assert mod.en_key("Constant Abilities") == mod.en_key("Constant Ability")
    assert "Classes" in mod.en_candidates("Class")


def _face(number, title_en, side="", body="x"):
    return CardFace(
        number=number, note="", kind="", side=side, title_en=title_en, title_ja="", body=body
    )


def _card(code, name, subname=None, back_name=None):
    return {
        "code": code,
        "position": int(code[2:5]),
        "name": name,
        "subname": subname,
        "back_name": back_name,
    }


def _codes(matched):
    return {(f.title_en, f.side): (c["code"], side) for f, c, side in matched}


def test_match_faces_uses_subname_among_same_number():
    cards = [
        _card("03084a", "Whispers in Your Head", "Dismay"),
        _card("03084b", "Whispers in Your Head", "Dread"),
    ]
    faces = [
        _face("84", "Whispers in Your Head (Dread)", body="a"),
        _face("84", "Whispers in Your Head (Dismay)", body="b"),
    ]
    matched, missed = match_faces(faces, cards)
    assert not missed
    assert [c["code"] for _, c, _ in matched] == ["03084b", "03084a"]


def test_match_faces_moves_swapped_numbers_unless_the_target_is_taken():
    cards = [
        _card("02134", "Exhibit Hall", "Nature Exhibit"),
        _card("02135", "Exhibit Hall", "Egyptian Exhibit"),
        _card("02262", "Strange Solution", "Restorative Concoction"),
        _card("02263", "Strange Solution", "Acidic Ichor"),
    ]
    faces = [
        _face("262", "Strange Solution / Acidic Ichor"),  # PDF 번호가 뒤바뀜
        _face("263", "Strange Solution / Restorative Concoction"),
        _face("134", "Exhibit Hall / Nature Exhibit", "REVEALED"),
        _face("135", "Exhibit Hall / Nature Exhibit", "REVEALED"),  # 영어 제목 오타, 일본어는 135
    ]
    matched, missed = match_faces(faces, cards)
    assert not missed
    assert [c["code"] for _, c, _ in matched] == ["02263", "02262", "02134", "02135"]


def test_match_faces_trusts_back_name_over_side_label():
    cards = [_card("04164", "Time Collapsing", back_name="Trapped in Time")]
    faces = [_face("164", "Time Collapsing", "表(3a)"), _face("164", "Trapped in Time", "表(3a)")]
    matched, _ = match_faces(faces, cards)
    assert [s for _, _, s in matched] == ["front", "back"]


def test_match_faces_drops_versions_titles_cannot_tell_apart():
    cards = [_card("05178b", "Unfinished Business"), _card("05178d", "Unfinished Business")]
    cards[0]["text"], cards[1]["text"] = "Burn", "Come"
    faces = [
        _face("178", "Unfinished Business / (Burn...)", body="燃やせ"),
        _face("178", "Unfinished Business / (Come...)", body="来い"),
    ]
    matched, missed = match_faces(faces, cards)
    assert len(missed) == 2
    assert [(c["code"], f.body) for f, c, _ in matched] == [
        ("05178b", ""),
        ("05178d", ""),
    ]  # 이름만


def test_match_faces_spreads_faces_over_versions_with_the_same_english():
    cards = [_card("04127", "At the Station"), _card("04128a", "At the Station")]
    for c in cards:
        c["text"] = "Objective"
    faces = [
        _face("127-128", "At the Station", "表(2c)", "a"),
        _face("127-128", "At the Station", "表(2c)", "b"),
    ]
    matched, missed = match_faces(faces, cards)
    assert not missed
    assert [c["code"] for _, c, _ in matched] == ["04127", "04128a"]


def test_apply_fixes_replaces_drops_and_stops_on_stale_entries():
    import pytest

    from games.ahlcg.scripts.build_ja_fan_pdf import apply_fixes

    def overlay():
        return [
            {"key": "1", "field": "traits", "text": "一階."},
            {"key": "2", "field": "text", "text": "x"},
        ]

    out = apply_fixes(
        overlay(),
        {
            "fixes": [{"key": "1", "field": "traits", "from": "一階", "to": "三階"}],
            "drops": [{"key": "2", "field": "text"}],
        },
    )
    assert [(r["key"], r["text"]) for r in out] == [("1", "三階.")]
    with pytest.raises(SystemExit):
        apply_fixes(
            overlay(),
            {"fixes": [{"key": "1", "field": "traits", "from": "二階", "to": "三階"}], "drops": []},
        )
    with pytest.raises(SystemExit):
        apply_fixes(overlay(), {"fixes": [], "drops": [{"key": "3", "field": "text"}]})
