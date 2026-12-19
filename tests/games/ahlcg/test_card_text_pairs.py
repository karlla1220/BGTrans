import re

from games.ahlcg.adapters.card_text_pairs import (
    codes_in,
    en_candidates,
    errata_snippets,
    faq_quote_snippets,
    hub_card_pairs,
    strip_card_refs,
)

HANGUL = re.compile("[가-힣]")


def test_codes_in_handles_lists_ranges_suffixes_and_campaign_offsets():
    assert codes_in("[core] 61 & 190, [tpc] 236") == ["01061", "01190", "03236"]
    assert codes_in("[tpc] 168-170") == ["03168", "03169", "03170"]
    assert codes_in("[tic] 330a(#25a)") == ["07330a"]
    assert codes_in("[eoec] 96") == ["08596"] and codes_in("[nc] 13") == ["60113"]
    assert codes_in("[tde] 144(카다스를 찾아서#26) & 224(달의 어두운 면#19)") == ["06144", "06224"]
    assert strip_card_refs("하스터의 꼭두각시([tpc] 96)") == "하스터의 꼭두각시"


def test_errata_takes_only_revised_column_with_row_or_entry_codes():
    page = (
        '<h2 id="scenario">시나리오 카드</h2>'
        '<h3 id="01109" class="e">장벽([core] 109)</h3><table><tbody>'
        "<tr><th></th><th>기존 문구</th><th>개정 문구</th></tr>"
        "<tr><th>문구</th><td>진행합니다.</td><td><b>목표</b> - 진행해도 됩니다.</td></tr>"
        "<tr><th>명칭</th><td>미치광이([tpc] 95)</td><td>표식을 목도한 자([tpc] 95)</td></tr>"
        "</tbody></table><footer>연락처</footer>"
    )
    sn = errata_snippets(page)
    assert [(x["text"], x["codes"]) for x in sn] == [
        ("목표 - 진행해도 됩니다.", ["01109"]),
        ("표식을 목도한 자", ["03095"]),
    ]


def test_faq_quotes_need_target_script_and_cards():
    faq = {
        "a": {
            "card_list": ["01001"],
            "text": '“카드를 1장 뽑습니다”라고 적혀 있습니다. "Draw 1 card"',
        },
        "b": {"card_list": [], "text": "“카드를 1장 뽑습니다”"},
    }
    assert [(x["text"], x["codes"]) for x in faq_quote_snippets(faq, HANGUL)] == [
        ("카드를 1장 뽑습니다", ["01001"])
    ]


def test_en_candidates_resolve_duplicates_and_split_lines():
    en = {
        "60113": {"code": "60113", "duplicate_of": "01023"},
        "01023": {
            "code": "01023",
            "name": "Dodge",
            "text": "Fast. Play when an enemy attacks.\nCancel that attack.",
        },
    }
    texts = [t for _, _, t, _ in en_candidates(en, ["60113"])]
    assert "Dodge" in texts and "Cancel that attack." in texts
    assert texts[1] == "Fast. Play when an enemy attacks.\nCancel that attack."


def test_en_candidates_keep_trait_markers_in_pair_text():
    en = {
        "01076": {"code": "01076", "text": "[fast] Discard Stray Cat: Evade a non-[[Elite]] enemy."}
    }
    pairs = {m: p for _, _, m, p in en_candidates(en, ["01076"])}
    # 짝짓기는 Dense 청크(표지 없음)로 하고, 짝의 원문은 표지를 남긴다
    assert pairs["Evade a non- Elite enemy."] == "Evade a non-[[Elite]] enemy."


def test_hub_card_pairs_same_code_and_field():
    en = {"01120": {"code": "01120", "text": "Easy / Standard", "back_text": "Hard / Expert"}}
    hub = [{"code": "01120", "text": "쉬움 / 보통", "back_text": "Hard / Expert"}]
    assert hub_card_pairs(hub, en, HANGUL) == [
        {"en": "Easy / Standard", "tgt": "쉬움 / 보통", "code": "01120", "field": "text"}
    ]
