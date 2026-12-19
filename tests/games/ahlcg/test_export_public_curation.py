from games.ahlcg.adapters.card_pairs import merge_trait_curation
from games.ahlcg.scripts.export_public_curation import public_items

CUR = "__CURATED__"


def test_public_items_keep_only_curated_values():
    items = [
        {
            "id": "a", "source_text": "Omen",
            "translations": {"en": "Omen", "de": "Omen", "ko": ["징조", "전조", CUR], "ja": ["前兆", "予兆"]},
            "metadata": {"category": "trait", "votes": {"de": {"Omen": 2}}, "generated": {"ko": {"best": "징조"}}},
        },
        {"id": "b", "source_text": "Item", "translations": {"en": "Item", "ko": "아이템"}, "metadata": {"category": "trait"}},
    ]  # fmt: skip
    out = public_items(items)
    assert [x["id"] for x in out] == ["a"]  # 확정 언어가 없는 항목은 빠진다
    assert out[0]["translations"] == {"en": "Omen", "ko": ["징조", "전조", CUR]}
    assert out[0]["metadata"] == {"category": "trait", "generated": {"ko": {"best": "징조"}}}


def test_seed_merge_restores_official_strings():
    seed = public_items([{"id": "a", "source_text": "Omen",
                          "translations": {"en": "Omen", "ko": ["징조", CUR], "de": "Omen"}, "metadata": {}}])  # fmt: skip
    rebuilt = [
        {
            "id": "a",
            "source_text": "Omen",
            "translations": {"en": "Omen", "de": "Omen"},
            "metadata": {},
        }
    ]
    merged, _ = merge_trait_curation(rebuilt, seed)
    assert merged[0]["translations"] == {"en": "Omen", "de": "Omen", "ko": ["징조", CUR]}
