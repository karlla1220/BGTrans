"""CardsLoader/CardsRebuilder accept arkham.build fan-made project.json ({meta, data: {cards}})."""

import json

from src.translation.loaders import CardsLoader
from src.translation.rebuilders import CardsRebuilder
from src.translation.result_store import StoredResult


def test_fan_made_project_roundtrip(tmp_path):
    project = {
        "meta": {"name": "Test Project"},
        "data": {
            "cards": [
                {
                    "code": "abc",
                    "name": "Night of Fire",
                    "text": "[skull]: -1.",
                    "image_url": "https://x/abc.jpg",
                }
            ],
            "packs": [{"code": "p1"}],
        },
    }
    source = tmp_path / "project.json"
    source.write_text(json.dumps(project), encoding="utf-8")

    items = CardsLoader.load(source)
    assert [i.id for i in items] == ["abc.name", "abc.text"]

    result = StoredResult(
        item_id="abc.text",
        en_text="[skull]: -1.",
        translated_text="[skull]: -1. (ko)",
        text_type="rules",
        source_file=str(source),
        dataset_type="cards",
        target_field="text",
        target_key="abc",
    )
    out = tmp_path / "out" / "project.json"
    CardsRebuilder.apply(source, out, [result])

    written = json.loads(out.read_text(encoding="utf-8"))
    assert written["meta"] == project["meta"]
    assert written["data"]["packs"] == project["data"]["packs"]
    assert written["data"]["cards"][0]["text"] == "[skull]: -1. (ko)"
    assert written["data"]["cards"][0]["image_url"] == "https://x/abc.jpg"
