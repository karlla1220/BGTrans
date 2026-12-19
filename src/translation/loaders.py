"""
Dataset loaders - Extract TranslationItems from various file formats.

Each loader:
- Reads source file(s)
- Extracts TranslationItems with proper context
- Returns items list for pipeline processing
"""

from __future__ import annotations

import json
from pathlib import Path

from src.core.types import TranslationItem


def card_list(doc: list | dict) -> list[dict]:
    """Return the cards list from a plain cards array or an arkham.build fan-made project.json."""
    return doc if isinstance(doc, list) else doc["data"]["cards"]


# 카드 칸: (칸, 문장 종류). 이름 칸을 먼저 둔다. 같은 파일(문서) 안은 순서대로 번역하므로, 이름이 공식 번역이 없는 카드는
# 이름이 먼저 번역되고 그 번역이 같은 카드의 다른 칸 프롬프트에 들어간다(`BatchTranslator`).
CARD_FIELDS: tuple[tuple[str, str], ...] = (
    ("name", "name"),
    ("subname", "name"),
    ("back_name", "name"),
    ("text", "rules"),
    ("flavor", "flavor"),
    ("traits", "name"),
    ("back_text", "rules"),
    ("back_flavor", "flavor"),
)
# 프롬프트 문맥으로 보이는 같은 카드의 다른 칸(영어 원문)
CARD_BODY_FIELDS = ("text", "flavor", "back_text", "back_flavor")


def card_context(card: dict) -> dict:
    """카드 메타데이터(영어 원문 기준). 번역할 칸마다 `metadata["card"]`로 붙는다.

    `real_name`이 있고 `name`과 다르면 `name`은 이미 번역된 이름이다(ArkhamDB 번역 파일 형식).
    `official`({칸: 공식 번역})이 있으면 그대로 붙인다(같은 문서의 TM 후보로 미리 넣는다, `BatchTranslator`).
    """
    name_en = card.get("real_name") or card.get("name") or ""
    ctx = {
        "code": card.get("code"),
        "name": name_en,
        "subname": card.get("real_subname") or card.get("subname"),
        "back_name": card.get("real_back_name") or card.get("back_name"),
        "type_code": card.get("type_code"),
        "traits": card.get("real_traits") or card.get("traits"),
        "encounter_code": card.get("encounter_code"),
        "pack_code": card.get("pack_code"),
        "body": {f: card[f] for f in CARD_BODY_FIELDS if card.get(f)},
        "official": card.get("official"),
        "document_official": card.get("document_official"),
    }
    if card.get("real_name") and card.get("name") and card["name"] != card["real_name"]:
        ctx["name_translation"] = card["name"]
    return {k: v for k, v in ctx.items() if v}


class CardsLoader:
    """Load translation items from cards JSON file."""

    @staticmethod
    def load(source_path: Path) -> list[TranslationItem]:
        """카드 JSON에서 번역 항목을 만든다. 카드마다 `CARD_FIELDS` 순서(이름 칸 먼저).

        이미 번역된 이름(`card_context`의 `name_translation`)은 항목을 만들지 않는다. 카드에 `translate_fields`가
        있으면 그 칸만 만든다(공식 번역이 있는 칸은 건드리지 않을 때, `games/ahlcg/scripts/prepare_card_batch.py`).
        """
        with source_path.open(encoding="utf-8") as f:
            cards = card_list(json.load(f))

        items: list[TranslationItem] = []
        for card in cards:
            card_code = card.get("code", "unknown")
            ctx = card_context(card)
            only = card.get("translate_fields")
            for field_name, text_type in CARD_FIELDS:
                text = card.get(field_name)
                if not text or (field_name == "name" and "name_translation" in ctx):
                    continue
                if only is not None and field_name not in only:
                    continue
                items.append(
                    TranslationItem(
                        id=f"{card_code}.{field_name}",
                        text=text,
                        text_type=text_type,
                        metadata={
                            "source_file": str(source_path),
                            "dataset_type": "cards",
                            "target_field": field_name,
                            "target_key": card_code,
                            "card": ctx,
                        },
                    )
                )
        return items


# 카드 하나 안의 칸 순서(면 순서): 앞면을 다 번역한 뒤 뒷면 이름을 번역한다(뒷면 이름이 앞면 번역을 보도록)
CARD_FIELDS_BY_SIDE = ("name", "subname", "text", "flavor", "traits", "back_name", "back_text", "back_flavor")


def by_side(items: list[TranslationItem]) -> list[TranslationItem]:
    """카드마다 칸을 면 순서(`CARD_FIELDS_BY_SIDE`)로. 카드 순서는 그대로. 기본(`CARD_FIELDS`)은 이름 칸들이 먼저다."""
    rank = {f: i for i, f in enumerate(CARD_FIELDS_BY_SIDE)}
    first: dict[str, int] = {}
    for n, it in enumerate(items):
        first.setdefault(it.metadata.get("target_key"), n)
    return sorted(items, key=lambda it: (first[it.metadata.get("target_key")], rank.get(it.metadata.get("target_field"), len(rank))))


def by_field(items: list[TranslationItem]) -> list[TranslationItem]:
    """카드 항목을 칸 단위 순서로: 모든 카드의 이름 → 모든 앞면 본문 → … → 모든 뒷면 플레이버(`CARD_FIELDS` 순서).
    같은 칸 안에서는 문서 순서를 지킨다. 기본(카드 단위)은 카드마다 모든 칸을 이어서 번역한다."""
    rank = {f: i for i, (f, _) in enumerate(CARD_FIELDS)}
    return sorted(items, key=lambda it: rank.get(it.metadata.get("target_field"), len(rank)))


class StoryLoader:
    """Load translation items from story/scenario JSON file."""

    @staticmethod
    def load(source_path: Path) -> list[TranslationItem]:
        """
        Load story entries from JSON file.

        Args:
            source_path: Input story JSON

        Returns:
            List of TranslationItems with metadata
        """
        with source_path.open(encoding="utf-8") as f:
            story_data = json.load(f)

        items: list[TranslationItem] = []
        for entry in story_data:
            entry_id = entry.get("id", "unknown")
            text = entry.get("text", "")

            items.append(
                TranslationItem(
                    id=entry_id,
                    text=text,
                    text_type="story",
                    metadata={
                        "source_file": str(source_path),
                        "dataset_type": "story",
                        "target_field": "text",
                        "target_key": entry_id,
                    },
                )
            )

        return items


class LocaleLoader:
    """Load translation items from locale JSON file (key-value pairs)."""

    @staticmethod
    def load(source_path: Path) -> list[TranslationItem]:
        """
        Load locale entries from JSON file.

        Args:
            source_path: Input locale JSON (flat key-value structure)

        Returns:
            List of TranslationItems with metadata
        """
        with source_path.open(encoding="utf-8") as f:
            locale_data = json.load(f)

        items: list[TranslationItem] = []
        for key, value in locale_data.items():
            if isinstance(value, str) and value.strip():
                items.append(
                    TranslationItem(
                        id=key,
                        text=value,
                        text_type="rules",  # Default, could be refined
                        metadata={
                            "source_file": str(source_path),
                            "dataset_type": "locale",
                            "target_field": key,
                            "target_key": None,  # Flat structure
                        },
                    )
                )

        return items


def load_items(source_path: Path, dataset_type: str | None = None) -> list[TranslationItem]:
    """
    Load translation items from file based on dataset type.

    Args:
        source_path: Path to source file
        dataset_type: Explicit type ('cards', 'story', 'locale'), or None to infer

    Returns:
        List of TranslationItems ready for pipeline

    Raises:
        ValueError: If dataset type cannot be determined or is unsupported
    """
    # Infer type from filename if not provided
    if dataset_type is None:
        filename = source_path.name.lower()
        if "card" in filename:
            dataset_type = "cards"
        elif "story" in filename or "scenario" in filename or "campaign" in filename:
            dataset_type = "story"
        elif "locale" in filename or "i18n" in filename:
            dataset_type = "locale"
        else:
            raise ValueError(
                f"Cannot infer dataset type from filename: {filename}. "
                "Please specify dataset_type explicitly."
            )

    # Load based on type
    if dataset_type == "cards":
        return CardsLoader.load(source_path)
    if dataset_type == "story":
        return StoryLoader.load(source_path)
    if dataset_type == "locale":
        return LocaleLoader.load(source_path)

    raise ValueError(f"Unsupported dataset type: {dataset_type}")
